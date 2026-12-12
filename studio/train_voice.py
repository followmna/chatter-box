"""Prepare reviewed recordings and manage V3 LoRA jobs through the Modal API."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
import time
import math
import wave

import httpx


API_URL = os.getenv("CHATTERBOX_TRAINING_API_URL", "").rstrip("/")
API_TOKEN = os.getenv("API_AUTH_TOKEN", "")
DATASET_COLUMNS = [
    "clip_id", "recording_id", "file_name", "transcription", "duration_seconds",
    "language_id", "review_status", "segment_start_seconds", "segment_end_seconds",
]
REQUIRED_DATASET_COLUMNS = DATASET_COLUMNS[:7]


def client() -> httpx.Client:
    if not API_URL or not API_TOKEN:
        raise RuntimeError(
            "Set CHATTERBOX_TRAINING_API_URL and API_AUTH_TOKEN before using the CLI."
        )
    return httpx.Client(
        base_url=API_URL,
        headers={"Authorization": f"Bearer {API_TOKEN}"},
        timeout=httpx.Timeout(60 * 30, connect=20),
    )


def check_response(response: httpx.Response) -> httpx.Response:
    if response.is_error:
        try:
            detail = response.json().get("detail", "")
        except ValueError:
            detail = ""
        raise RuntimeError(detail or f"Training API returned HTTP {response.status_code}.")
    return response


def wait_for_job(api: httpx.Client, job_id: str, timeout: int) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = check_response(api.get(f"/v1/training/jobs/{job_id}")).json()
        print(f"{job['status']}: {job.get('logs', [{}])[-1].get('message', '')}")
        if job["status"] in {"needs_review", "completed"}:
            return job
        if job["status"] == "failed":
            raise RuntimeError(job.get("error") or "The Modal job failed.")
        time.sleep(4)
    raise TimeoutError(f"Timed out waiting for job {job_id}; the job may still be running.")


def prepare_dataset(args) -> None:
    uploads = []
    handles = []
    try:
        for raw in args.recording:
            language, separator, value = raw.partition("=")
            path = Path(value).expanduser().resolve()
            if not separator or language.lower() not in {"en", "hi"}:
                raise ValueError("Use --recording en=path.wav and/or --recording hi=path.wav.")
            if not path.is_file():
                raise FileNotFoundError(path)
            handles.append(path.open("rb"))
            uploads.append(("recordings", (path.name, handles[-1], "application/octet-stream")))
            uploads.append(("languages", (None, language.lower())))
        with client() as api:
            response = check_response(api.post(
                "/v1/training/preparations", files=uploads
            ))
            job = response.json()
            wait_for_job(api, job["id"], args.timeout)
            dataset = check_response(api.get(f"/v1/training/datasets/{job['id']}")).json()
            target = Path(args.output).expanduser().resolve() / f"dataset-{job['id']}"
            audio_dir = target / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            rows = []
            for clip in dataset.pop("clips_data"):
                clip_path = audio_dir / f"{clip['clip_id']}.wav"
                audio = check_response(api.get(
                    f"/v1/training/datasets/{job['id']}/clips/{clip['clip_id']}/audio"
                ))
                clip_path.write_bytes(audio.content)
                row = {key: clip.get(key, "") for key in DATASET_COLUMNS}
                rows.append(row)
            with (target / "metadata.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=DATASET_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            (target / "preparation.json").write_text(
                json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"Dataset downloaded to {target}")
            print(f"Dataset ID: {job['id']}")
            print("Listen to every clip, correct metadata.csv, and approve each row before training.")
    finally:
        for handle in handles:
            handle.close()


def validate_dataset(dataset_path: Path, minimum_minutes: float = 30) -> tuple[dict, list[dict]]:
    metadata_path = dataset_path / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {metadata_path}")
    rows = []
    total_seconds = 0.0
    clip_ids = set()
    clip_files = set()
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED_DATASET_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            clip_id = row["clip_id"].strip()
            if not clip_id or clip_id in clip_ids:
                raise ValueError(f"metadata.csv line {line} has a missing or duplicate clip_id.")
            clip_ids.add(clip_id)
            if row["review_status"].strip().lower() != "approved":
                raise ValueError(f"Review and approve the transcript on metadata.csv line {line}.")
            if row["language_id"].strip().lower() not in {"en", "hi"} or not row["transcription"].strip():
                raise ValueError(f"metadata.csv line {line} needs a transcript and language en or hi.")
            if len(row["transcription"].strip()) > 2000:
                raise ValueError(f"metadata.csv line {line} transcript is over the 2,000-character limit.")
            if not row.get("recording_id", "").strip():
                raise ValueError(f"metadata.csv line {line} needs a recording_id for leakage checks.")
            relative = Path(row["file_name"])
            clip = (dataset_path / relative).resolve()
            if not clip.is_relative_to(dataset_path.resolve()) or not clip.is_file():
                raise ValueError(f"metadata.csv line {line} references a missing or unsafe clip.")
            if clip in clip_files:
                raise ValueError(f"metadata.csv line {line} reuses a clip file path.")
            clip_files.add(clip)
            try:
                duration = float(row["duration_seconds"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"metadata.csv line {line} has an invalid duration.") from exc
            if not math.isfinite(duration):
                raise ValueError(f"metadata.csv line {line} has an invalid duration.")
            if not 1 <= duration <= 30:
                raise ValueError(f"metadata.csv line {line} has a clip outside 1–30 seconds.")
            if clip.suffix.lower() != ".wav":
                raise ValueError(f"metadata.csv line {line} clip must be a prepared WAV file.")
            try:
                with wave.open(str(clip), "rb") as wav:
                    actual_duration = wav.getnframes() / wav.getframerate()
                    if wav.getnchannels() != 1 or wav.getframerate() != 16000 or wav.getsampwidth() != 2:
                        raise ValueError(f"metadata.csv line {line} clip must be mono, 16 kHz, 16-bit PCM WAV.")
            except (wave.Error, EOFError) as exc:
                raise ValueError(f"metadata.csv line {line} clip is not a valid WAV file.") from exc
            if abs(actual_duration - duration) > 0.25:
                raise ValueError(f"metadata.csv line {line} duration does not match its WAV file.")
            total_seconds += duration
            rows.append(row)
    if total_seconds < minimum_minutes * 60:
        raise ValueError(
            f"Approved clips total {total_seconds / 60:.1f} minutes; "
            f"{minimum_minutes:g} minutes are required."
        )
    return {"clips": len(rows), "minutes": round(total_seconds / 60, 2)}, rows


def train(args) -> None:
    dataset_path = Path(args.dataset).expanduser().resolve()
    reference = Path(args.reference).expanduser().resolve()
    if not reference.is_file():
        raise FileNotFoundError(reference)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.voice_id):
        raise ValueError("voice-id may contain letters, digits, underscore, and hyphen.")
    if not re.fullmatch(r"[a-f0-9]{16}", args.dataset_id):
        raise ValueError("dataset-id must be the 16-character ID printed by prepare.")
    stats, rows = validate_dataset(dataset_path)
    with client() as api:
        remote = check_response(api.get(f"/v1/training/datasets/{args.dataset_id}")).json()
        changes = [{
            "clip_id": row["clip_id"],
            "transcription": row["transcription"],
            "review_status": row["review_status"],
        } for row in rows]
        remote_rows = {
            row["clip_id"]: (row["transcription"], row["review_status"])
            for row in remote.get("clips_data", [])
        }
        local_rows = {
            row["clip_id"]: (row["transcription"], row["review_status"])
            for row in rows
        }
        if remote["status"] == "approved" and remote_rows != local_rows:
            check_response(api.patch(
                f"/v1/training/datasets/{args.dataset_id}", json={"reopen": True}
            ))
            remote["status"] = "needs_review"
        if remote["status"] != "approved":
            remote = check_response(api.patch(
                f"/v1/training/datasets/{args.dataset_id}", json={"clips": changes}
            )).json()
        if remote["status"] != "approved":
            raise ValueError("Approve every clip and confirm at least 30 minutes before training.")
        with reference.open("rb") as handle:
            response = check_response(api.post(
                "/v1/training/jobs",
                data={"dataset_id": args.dataset_id, "voice_id": args.voice_id, "epochs": str(args.epochs)},
                files={"reference": (reference.name, handle, "application/octet-stream")},
            ))
        job = response.json()
        final = wait_for_job(api, job["id"], args.timeout)
        output = Path(args.output).expanduser().resolve() / args.voice_id
        output.mkdir(parents=True, exist_ok=True)
        for name in ("adapter.safetensors", "adapter_config.json", "metrics.json", "summary.json", "evaluation.json"):
            artifact = check_response(api.get(f"/v1/training/voices/{args.voice_id}/artifacts/{name}"))
            (output / name).write_bytes(artifact.content)
        print(json.dumps({"dataset": stats, "training": final.get("result", {})}, indent=2))
        print(f"LoRA adapter saved to {output}")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Prepare reviewed clips and manage Chatterbox V3 LoRA jobs on Modal.")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Upload recordings, transcribe, and download clips for review.")
    prepare.add_argument("--recording", action="append", required=True, metavar="LANG=PATH")
    prepare.add_argument("--output", default="training_data")
    prepare.add_argument("--timeout", type=int, default=60 * 60 * 3)
    prepare.set_defaults(handler=prepare_dataset)
    fitting = commands.add_parser("train", help="Upload approved transcripts and start a GPU fine-tuning job.")
    fitting.add_argument("--dataset", required=True)
    fitting.add_argument("--dataset-id", required=True)
    fitting.add_argument("--reference", required=True)
    fitting.add_argument("--voice-id", required=True)
    fitting.add_argument("--epochs", type=int, default=5)
    fitting.add_argument("--output", default="trained_voices")
    fitting.add_argument("--timeout", type=int, default=60 * 60 * 5)
    fitting.set_defaults(handler=train)
    return root


def main() -> None:
    try:
        args = parser().parse_args()
        args.handler(args)
    except (RuntimeError, ValueError, FileNotFoundError, TimeoutError, httpx.HTTPError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
