import csv

import pytest
import torch
from torch import nn

from modal_service.app import _load_inference_lora
from modal_service.training_app import TrainingAPI, _install_lora
from studio.train_voice import validate_dataset


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Module()
        self.attention.q_proj = nn.Linear(3, 4, bias=False)
        self.attention.v_proj = nn.Linear(3, 4, bias=False)

    def forward(self, values):
        return self.attention.q_proj(values) + self.attention.v_proj(values)


class TinyT3(nn.Module):
    def __init__(self):
        super().__init__()
        self.tfmr = TinyBackbone()


def adapter_state(adapters):
    return {
        f"{path}.lora_{part}.weight": getattr(adapter, f"lora_{part}").weight.detach().cpu().clone()
        for path, adapter in adapters.items()
        for part in ("A", "B")
    }


def test_trainer_adapter_loads_inference_and_base_can_be_restored():
    torch.manual_seed(12)
    training_model = TinyT3()
    base_state = {name: value.clone() for name, value in training_model.state_dict().items()}
    training_layers = _install_lora(training_model, rank=2, alpha=4, dropout=0)
    for layer in training_layers.values():
        nn.init.normal_(layer.lora_A.weight)
        nn.init.normal_(layer.lora_B.weight)
    training_model.eval()
    samples = torch.randn(2, 3)
    expected_tuned = training_model.tfmr(samples)
    serialized_adapter = adapter_state(training_layers)

    inference_model = TinyT3()
    inference_model.load_state_dict(base_state)
    inference_layers = _load_inference_lora(inference_model, serialized_adapter, rank=2, alpha=4)
    actual_tuned = inference_model.tfmr(samples)
    torch.testing.assert_close(actual_tuned, expected_tuned)

    for layer in inference_layers.values():
        layer.enabled = False
    base_output = inference_model.tfmr(samples)
    vanilla = TinyT3()
    vanilla.load_state_dict(base_state)
    torch.testing.assert_close(base_output, vanilla.tfmr(samples))


def _write_dataset(path, status):
    (path / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(60):
        filename = f"audio/clip-{index:03}.wav"
        (path / filename).write_bytes(b"sample")
        rows.append({
            "clip_id": f"clip-{index:03}",
            "recording_id": "recording-a",
            "file_name": filename,
            "transcription": "A reviewed sample sentence.",
            "duration_seconds": "30",
            "language_id": "en",
            "review_status": status,
        })
    with (path / "metadata.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_dataset_validation_requires_manual_approval(tmp_path):
    _write_dataset(tmp_path, "needs_review")
    with pytest.raises(ValueError, match="approve"):
        validate_dataset(tmp_path)

    _write_dataset(tmp_path, "approved")
    summary, rows = validate_dataset(tmp_path)
    assert summary == {"clips": 60, "minutes": 30.0}
    assert len(rows) == 60


def test_dataset_validation_rejects_path_escape(tmp_path):
    _write_dataset(tmp_path, "approved")
    metadata = tmp_path / "metadata.csv"
    content = metadata.read_text(encoding="utf-8-sig")
    metadata.write_text(content.replace("audio/clip-000.wav", "../../outside.wav"), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="unsafe"):
        validate_dataset(tmp_path)


def test_modal_training_api_routes_build_and_require_auth(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("API_AUTH_TOKEN", "test-token")
    api = TrainingAPI().api.local()
    paths = {route.path for route in api.routes}
    assert "/v1/training/preparations" in paths
    assert "/v1/training/datasets/{dataset_id}" in paths
    assert "/v1/training/jobs" in paths
    with TestClient(api) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/training/jobs").status_code == 401


def test_preparation_upload_transcript_approval_and_protected_recording(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import modal_service.training_app as training
    from fastapi.testclient import TestClient

    calls = []

    class FakePrepareJob:
        @staticmethod
        def spawn(job_id, recordings):
            calls.append((job_id, recordings))
            return SimpleNamespace(object_id="fc-test")

    class FakeTrainingJob:
        @staticmethod
        def spawn(*args):
            calls.append(args)
            return SimpleNamespace(object_id="fc-train")

    monkeypatch.setattr(training, "TRAINING_MOUNT", str(tmp_path))
    monkeypatch.setattr(training, "JOB_MOUNT", str(tmp_path / "jobs"))
    monkeypatch.setattr(training, "prepare_job", FakePrepareJob)
    monkeypatch.setattr(training, "training_job", FakeTrainingJob)
    monkeypatch.setattr(training.training_volume, "reload", lambda: None)
    monkeypatch.setattr(training.training_volume, "commit", lambda: None)
    def write_json(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    monkeypatch.setattr(training, "_write_json", write_json)
    monkeypatch.setenv("API_AUTH_TOKEN", "test-token")
    api = TrainingAPI().api.local()
    with TestClient(api) as client:
        upload = client.post(
            "/v1/training/preparations",
            headers={"Authorization": "Bearer test-token"},
            files=[
                ("recordings", ("session.wav", b"recording-bytes", "audio/wav")),
                ("languages", (None, "en")),
            ],
        )
        assert upload.status_code == 200, upload.text
        job_id = upload.json()["id"]
        assert len(calls) == 1
        recording_id = upload.json()["recording_ids"][0]
        source_path = tmp_path / "recordings" / recording_id / "source.wav"
        assert source_path.read_bytes() == b"recording-bytes"
        assert client.get(
            "/v1/training/recordings",
            headers={"Authorization": "Bearer test-token"},
        ).json()[0]["status"] == "queued"

        dataset_dir = tmp_path / "datasets" / job_id
        (dataset_dir / "audio").mkdir(parents=True)
        columns = ["clip_id", "recording_id", "file_name", "transcription", "duration_seconds", "language_id", "review_status"]
        rows = []
        for index in range(60):
            clip_id = f"utterance_{index:05}"
            (dataset_dir / "audio" / f"{clip_id}.wav").write_bytes(b"clip")
            rows.append({
                "clip_id": clip_id,
                "recording_id": recording_id,
                "file_name": f"audio/{clip_id}.wav",
                "transcription": f"Sentence {index}.",
                "duration_seconds": "30",
                "language_id": "en",
                "review_status": "needs_review",
            })
        with (dataset_dir / "metadata.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        (dataset_dir / "dataset.json").write_text(json.dumps({"id": job_id, "status": "needs_review", "training_started": False}), encoding="utf-8")

        response = client.patch(
            f"/v1/training/datasets/{job_id}",
            headers={"Authorization": "Bearer test-token"},
            json={"clips": [
                {"clip_id": row["clip_id"], "transcription": row["transcription"], "review_status": "approved"}
                for row in rows
            ]},
        )
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "approved"
        reopened = client.patch(
            f"/v1/training/datasets/{job_id}",
            headers={"Authorization": "Bearer test-token"},
            json={"reopen": True},
        )
        assert reopened.status_code == 200
        assert reopened.json()["status"] == "needs_review"
        with (dataset_dir / "metadata.csv").open(newline="", encoding="utf-8-sig") as handle:
            assert all(row["review_status"] == "needs_review" for row in csv.DictReader(handle))
        response = client.patch(
            f"/v1/training/datasets/{job_id}",
            headers={"Authorization": "Bearer test-token"},
            json={"clips": [
                {"clip_id": row["clip_id"], "transcription": row["transcription"], "review_status": "approved"}
                for row in rows
            ]},
        )
        assert response.json()["status"] == "approved"
        start_payload = {
            "dataset_id": job_id,
            "voice_id": "my-voice",
            "epochs": "1",
        }
        start = client.post(
            "/v1/training/jobs",
            headers={"Authorization": "Bearer test-token"},
            data=start_payload,
            files={"reference": ("reference.wav", b"reference-bytes", "audio/wav")},
        )
        assert start.status_code == 200, start.text
        duplicate = client.post(
            "/v1/training/jobs",
            headers={"Authorization": "Bearer test-token"},
            data=start_payload,
            files={"reference": ("reference.wav", b"reference-bytes", "audio/wav")},
        )
        assert duplicate.status_code == 409

        job_path = tmp_path / "jobs" / f"{start.json()['id']}.json"
        job_info = json.loads(job_path.read_text(encoding="utf-8"))
        job_info["status"] = "failed"
        job_path.write_text(json.dumps(job_info), encoding="utf-8")
        partial = tmp_path / "voices" / "my-voice"
        partial.mkdir(parents=True)
        (partial / "partial.tmp").write_text("partial")
        retry = client.post(
            "/v1/training/jobs",
            headers={"Authorization": "Bearer test-token"},
            data=start_payload,
            files={"reference": ("reference.wav", b"reference-bytes", "audio/wav")},
        )
        assert retry.status_code == 200, retry.text
        assert not partial.exists()

        deletion = client.delete(
            f"/v1/training/recordings/{recording_id}",
            headers={"Authorization": "Bearer test-token"},
        )
        assert deletion.status_code == 409
        assert source_path.is_file()

        removable_id = "aaaaaaaaaaaaaaaa"
        removable_dir = tmp_path / "recordings" / removable_id
        removable_dir.mkdir(parents=True)
        removable_source = removable_dir / "source.wav"
        removable_source.write_bytes(b"raw audio")
        (removable_dir / "recording.json").write_text(json.dumps({
            "id": removable_id, "filename": "extra.wav", "status": "needs_review"
        }), encoding="utf-8")
        dataset_two = tmp_path / "datasets" / "1111111111111111"
        (dataset_two / "audio").mkdir(parents=True)
        linked_rows = [
            {"clip_id": "utterance_00001", "recording_id": removable_id, "file_name": "audio/utterance_00001.wav", "transcription": "remove this", "duration_seconds": "4", "language_id": "en", "review_status": "needs_review"},
            {"clip_id": "utterance_00002", "recording_id": "bbbbbbbbbbbbbbbb", "file_name": "audio/utterance_00002.wav", "transcription": "keep this", "duration_seconds": "5", "language_id": "en", "review_status": "needs_review"},
        ]
        for row in linked_rows:
            (dataset_two / row["file_name"]).write_bytes(b"clip")
        with (dataset_two / "metadata.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(linked_rows)
        (dataset_two / "dataset.json").write_text(json.dumps({
            "id": dataset_two.name, "status": "needs_review", "training_started": False
        }), encoding="utf-8")
        deleted = client.delete(
            f"/v1/training/recordings/{removable_id}",
            headers={"Authorization": "Bearer test-token"},
        )
        assert deleted.status_code == 200, deleted.text
        assert not removable_source.exists()
        assert not (dataset_two / "audio/utterance_00001.wav").exists()
        assert (dataset_two / "audio/utterance_00002.wav").is_file()
        with (dataset_two / "metadata.csv").open(newline="", encoding="utf-8-sig") as handle:
            remaining = list(csv.DictReader(handle))
        assert len(remaining) == 1 and remaining[0]["recording_id"] == "bbbbbbbbbbbbbbbb"
