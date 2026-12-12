"""Personalized V3 T3 LoRA preparation and training jobs on Modal."""

import modal

APP_NAME = "chatterbox-personalization"
MODEL_VOLUME_NAME = "chatterbox-mtl-weights"
TRAINING_VOLUME_NAME = "chatterbox-training-data"
MODEL_MOUNT = "/models"
TRAINING_MOUNT = "/training"
MODEL_DIR = f"{MODEL_MOUNT}/ResembleAI/chatterbox"
MODEL_REVISION = "ab55923c27757c90cfcc407baa57dc25a7d25217"
T3_FILENAME = "t3_mtl23ls_v3.safetensors"
SUPPORTED_LANGUAGES = {"en", "hi"}
TARGET_MODULES = {"q_proj", "v_proj"}
DATASET_COLUMNS = [
    "clip_id", "recording_id", "file_name", "transcription", "duration_seconds",
    "language_id", "review_status",
]
JOB_MOUNT = f"{TRAINING_MOUNT}/jobs"
MAX_RECORDING_BYTES = 256 * 1024 * 1024

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME, version=2)
training_volume = modal.Volume.from_name(
    TRAINING_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "faster-whisper==1.1.1",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12==9.*",
    )
)

training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git")
    .uv_pip_install(
        "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@"
        + MODEL_REVISION,
        "huggingface_hub>=0.26.0",
        "setuptools==81.0.0",
        "fastapi[standard]==0.124.4",
        "python-multipart==0.0.20",
    )
)

api_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("fastapi[standard]==0.124.4", "python-multipart==0.0.20")
)


def _write_json(path, value):
    import json

    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    training_volume.commit()


def _read_json(path, fallback=None):
    import json

    from pathlib import Path

    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def _update_job(job_id: str, *, status: str | None = None, message: str | None = None, **details):
    import time

    job_path = _safe_child(TRAINING_MOUNT, f"jobs/{job_id}.json")
    job = _read_json(job_path, {"id": job_id, "logs": []})
    job.update(details)
    if status is not None:
        job["status"] = status
    job["updated_at"] = time.time()
    if message:
        job.setdefault("logs", []).append({"time": job["updated_at"], "message": message})
        job["logs"] = job["logs"][-100:]
    _write_json(job_path, job)
    return job


def _set_recording_status(dataset_id: str, status: str, *, voice_id: str | None = None):
    import csv

    from pathlib import Path

    metadata = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}/metadata.csv")
    if not metadata.is_file():
        return
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for recording_id in {row.get("recording_id") for row in rows if row.get("recording_id")}:
        path = _safe_child(TRAINING_MOUNT, f"recordings/{recording_id}/recording.json")
        record = _read_json(path)
        if not record:
            continue
        record["status"] = status
        record["dataset_id"] = dataset_id
        if voice_id:
            record["voice_id"] = voice_id
        _write_json(path, record)


def _safe_child(root, relative_path):
    from pathlib import Path

    root_path = Path(root).resolve()
    result = (root_path / relative_path).resolve()
    if not result.is_relative_to(root_path):
        raise ValueError(f"Path must stay within the training volume: {relative_path}")
    return result


@app.cls(
    image=prep_image,
    gpu="A10G",
    timeout=60 * 60,
    scaledown_window=300,
    volumes={TRAINING_MOUNT: training_volume},
)
class DatasetPreparer:
    @modal.enter()
    def load_transcriber(self):
        import glob
        import os
        import site

        cuda_libraries = glob.glob(
            os.path.join(site.getsitepackages()[0], "nvidia", "*", "lib")
        )
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join([*cuda_libraries, existing])
        from faster_whisper import WhisperModel

        self.model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    @modal.method()
    def prepare(self, job_id: str, recordings: list[dict]) -> dict:
        import csv
        import json
        import logging
        import math
        import subprocess
        import tempfile
        import wave
        from pathlib import Path

        import numpy as np

        if not recordings:
            raise ValueError("Add at least one English or Hindi recording.")
        output_dir = _safe_child(TRAINING_MOUNT, f"datasets/{job_id}")
        if output_dir.exists():
            raise FileExistsError(f"Dataset already exists: {job_id}")
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True)
        rows = []
        skipped = []
        utterance_id = 0

        for recording in recordings:
            language = recording.get("language_id", "").lower()
            source_path = _safe_child(TRAINING_MOUNT, recording["path"])
            recording_id = recording.get("recording_id", source_path.name)
            if language not in SUPPORTED_LANGUAGES:
                raise ValueError(f"Unsupported language_id: {language}")
            if not source_path.is_file():
                raise FileNotFoundError(f"Uploaded recording not found: {source_path}")

            with tempfile.TemporaryDirectory() as temporary_dir:
                wav_path = Path(temporary_dir) / "recording_16k_mono.wav"
                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-v", "error", "-y",
                        "-i", str(source_path), "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

                with wave.open(str(wav_path), "rb") as wav_file:
                    sample_count = wav_file.getnframes()
                    samples = np.frombuffer(
                        wav_file.readframes(sample_count), dtype=np.int16
                    ).astype(np.float32) / 32768.0
                audio_seconds = len(samples) / 16000

                segments, info = self.model.transcribe(
                    samples,
                    language=language,
                    task="transcribe",
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={
                        "min_silence_duration_ms": 350,
                        "speech_pad_ms": 80,
                    },
                    condition_on_previous_text=False,
                    word_timestamps=False,
                )

                recognized = []
                for segment in segments:
                    text = " ".join(segment.text.split())
                    if not text or segment.no_speech_prob >= 0.65:
                        continue
                    if segment.end <= segment.start:
                        continue
                    recognized.append(
                        {
                            "start": max(0.0, float(segment.start)),
                            "end": min(audio_seconds, float(segment.end)),
                            "text": text,
                            "avg_logprob": float(segment.avg_logprob),
                            "no_speech_prob": float(segment.no_speech_prob),
                        }
                    )

                groups = []
                current = []
                for segment in recognized:
                    if current:
                        span = segment["end"] - current[0]["start"]
                        gap = segment["start"] - current[-1]["end"]
                        if gap > 0.8 or span > 15.0:
                            groups.append(current)
                            current = []
                    current.append(segment)
                    if segment["end"] - current[0]["start"] >= 12.0:
                        groups.append(current)
                        current = []
                if current:
                    groups.append(current)

                short_groups = []
                for group in groups:
                    start = group[0]["start"]
                    end = group[-1]["end"]
                    if end - start < 1.0:
                        if short_groups:
                            short_groups[-1].extend(group)
                        else:
                            short_groups.append(group)
                        continue
                    short_groups.append(group)

                for group in short_groups:
                    start = max(0.0, group[0]["start"] - 0.08)
                    end = min(audio_seconds, group[-1]["end"] + 0.08)
                    duration = end - start
                    if duration < 1.0:
                        skipped.append(
                            {"recording": source_path.name, "reason": "shorter than 1 second"}
                        )
                        continue
                    if duration > 30.0:
                        skipped.append(
                            {"recording": source_path.name, "reason": "longer than 30 seconds"}
                        )
                        continue

                    utterance_id += 1
                    clip_name = f"utterance_{utterance_id:05d}.wav"
                    first_sample = max(0, math.floor(start * 16000))
                    last_sample = min(len(samples), math.ceil(end * 16000))
                    clip = np.clip(samples[first_sample:last_sample] * 32768.0, -32768, 32767)
                    clip = clip.astype(np.int16)
                    with wave.open(str(audio_dir / clip_name), "wb") as output_wav:
                        output_wav.setnchannels(1)
                        output_wav.setsampwidth(2)
                        output_wav.setframerate(16000)
                        output_wav.writeframes(clip.tobytes())

                    transcript = " ".join(item["text"] for item in group)
                    reviewed = all(
                        item["avg_logprob"] >= -0.7 and item["no_speech_prob"] <= 0.2
                        for item in group
                    )
                    rows.append(
                        {
                            "clip_id": clip_name.removesuffix(".wav"),
                            "recording_id": recording_id,
                            "file_name": f"audio/{clip_name}",
                            "transcription": transcript,
                            "duration_seconds": f"{len(clip) / 16000:.3f}",
                            "language_id": language,
                            "review_status": "needs_review",
                        }
                    )
                    if not reviewed:
                        logging.info(
                            "Please carefully review %s, Whisper confidence is low",
                            clip_name,
                        )

                logging.info(
                    "Transcribed %s as %s, %d speech segments, %d training clips",
                    source_path.name,
                    info.language,
                    len(recognized),
                    sum(1 for row in rows if row["language_id"] == language),
                )

        if not rows:
            raise ValueError("No usable speech clips were found in the uploaded recordings.")

        with (output_dir / "metadata.csv").open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=DATASET_COLUMNS,
            )
            writer.writeheader()
            writer.writerows(rows)

        stats = {
            "job_id": job_id,
            "clips": len(rows),
            "total_minutes": round(
                sum(float(row["duration_seconds"]) for row in rows) / 60, 2
            ),
            "languages": sorted({row["language_id"] for row in rows}),
            "skipped": skipped,
            "transcripts_need_review": True,
        }
        (output_dir / "preparation.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_json(output_dir / "dataset.json", {
            "id": job_id,
            "status": "needs_review",
            "created_at": __import__("time").time(),
            "clips": len(rows),
            "total_minutes": stats["total_minutes"],
            "languages": stats["languages"],
            "training_started": False,
        })
        (output_dir / "README.txt").write_text(
            "Review every transcript in metadata.csv against its audio clip. "
            "Correct the text and set review_status to approved only after listening. "
            "The training command refuses rows that still need review. Keep clips "
            "between 3 and 15 seconds where possible. Remove music, mistakes, "
            "overlapping speech, and incorrectly transcribed clips. Training expects "
            "at least 30 minutes of approved speech.\n",
            encoding="utf-8",
        )
        training_volume.commit()
        return stats


def _install_lora(t3, rank: int, alpha: int, dropout: float):
    import torch
    from torch import nn

    class AdapterLinear(nn.Module):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer
            self.lora_dropout = nn.Dropout(dropout)
            self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
            self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)
            self.lora_A.to(device=base_layer.weight.device, dtype=base_layer.weight.dtype)
            self.lora_B.to(device=base_layer.weight.device, dtype=base_layer.weight.dtype)
            self.scaling = alpha / rank
            nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
            nn.init.zeros_(self.lora_B.weight)

        def forward(self, hidden_states):
            return self.base_layer(hidden_states) + self.lora_B(
                self.lora_A(self.lora_dropout(hidden_states))
            ) * self.scaling

    for parameter in t3.parameters():
        parameter.requires_grad_(False)

    adapters = {}
    for module_path, module in list(t3.tfmr.named_modules()):
        if module_path.rsplit(".", 1)[-1] not in TARGET_MODULES:
            continue
        parent_path, _, name = module_path.rpartition(".")
        parent = t3.tfmr.get_submodule(parent_path) if parent_path else t3.tfmr
        adapter = AdapterLinear(module)
        parent._modules[name] = adapter
        adapter.lora_A.weight.requires_grad_(True)
        adapter.lora_B.weight.requires_grad_(True)
        adapters[module_path] = adapter
    if not adapters:
        raise RuntimeError("No V3 Llama attention layers matched the LoRA targets.")
    return adapters


@app.cls(
    image=training_image,
    gpu="A10G",
    timeout=60 * 60 * 4,
    scaledown_window=300,
    volumes={MODEL_MOUNT: model_volume, TRAINING_MOUNT: training_volume},
)
class T3FineTuner:
    @modal.enter()
    def load_model(self):
        import logging
        from pathlib import Path

        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        if not (Path(MODEL_DIR) / T3_FILENAME).is_file():
            model_volume.reload()
        if not (Path(MODEL_DIR) / T3_FILENAME).is_file():
            raise FileNotFoundError(
                f"The cached V3 model was not found at {MODEL_DIR}. "
                "Run the inference smoke test first so Modal downloads it."
            )
        logging.getLogger("chatterbox-training").info(
            "Loading pinned Chatterbox Multilingual V3 checkpoint"
        )
        self.model = ChatterboxMultilingualTTS.from_local(
            MODEL_DIR, device="cuda", t3_model="v3"
        )

    @modal.method()
    def train(
        self,
        dataset_id: str,
        reference_path: str,
        voice_id: str,
        epochs: int = 5,
        learning_rate: float = 2e-5,
        rank: int = 8,
        alpha: int = 16,
        gradient_accumulation_steps: int = 4,
        seed: int = 42,
        job_id: str | None = None,
    ) -> dict:
        import csv
        import json
        import logging
        import math
        import random
        import time
        import wave
        from pathlib import Path

        import numpy as np
        import torch
        import torch.nn.functional as F
        from safetensors.torch import save_file
        from chatterbox.mtl_tts import punc_norm

        if not 1 <= epochs <= 20:
            raise ValueError("epochs must be from 1 to 20.")
        if not 1 <= rank <= 32 or not 1 <= alpha <= 64:
            raise ValueError("LoRA rank must be 1–32 and alpha 1–64.")
        if gradient_accumulation_steps < 1 or gradient_accumulation_steps > 32:
            raise ValueError("gradient_accumulation_steps must be from 1 to 32.")

        data_dir = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}")
        uploaded_reference = _safe_child(TRAINING_MOUNT, reference_path)
        reference_file = uploaded_reference.with_name("reference_normalized.wav")
        import subprocess

        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-i",
                str(uploaded_reference), "-ac", "1", "-ar", "24000",
                "-c:a", "pcm_s16le", str(reference_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with (data_dir / "metadata.csv").open(
            newline="", encoding="utf-8-sig"
        ) as csv_file:
            rows = list(csv.DictReader(csv_file))
        if not rows:
            raise ValueError("Dataset metadata.csv contains no clips.")
        required = {"file_name", "transcription", "duration_seconds", "language_id", "review_status"}
        missing = required - set(rows[0])
        if missing:
            raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")

        total_seconds = 0.0
        normalized_rows = []
        for row in rows:
            if row["review_status"].strip().lower() != "approved":
                raise ValueError(
                    "Review every transcript and set review_status=approved before training."
                )
            language = row["language_id"].strip().lower()
            text = row["transcription"].strip()
            if language not in SUPPORTED_LANGUAGES or not text:
                raise ValueError("Every clip needs text and language_id en or hi.")
            clip_path = _safe_child(data_dir, row["file_name"])
            if not clip_path.is_file():
                raise FileNotFoundError(f"Dataset clip is missing: {clip_path.name}")
            duration = float(row["duration_seconds"])
            if not 1.0 <= duration <= 30.0:
                raise ValueError(f"{clip_path.name} must be between 1 and 30 seconds.")
            total_seconds += duration
            normalized_rows.append((clip_path, text, language))
        if total_seconds < 30 * 60:
            raise ValueError(
                f"Approved speech totals {total_seconds / 60:.1f} minutes. "
                "The fine-tuning pilot requires at least 30 minutes."
            )
        if not reference_file.is_file():
            raise FileNotFoundError("Upload a separate voice reference recording.")

        with wave.open(str(reference_file), "rb") as reference_wav:
            reference_duration = reference_wav.getnframes() / reference_wav.getframerate()
        if not 5.0 <= reference_duration <= 30.0:
            raise ValueError("Use a clean 5–10 second reference, and keep it under 30 seconds.")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        log = logging.getLogger("chatterbox-training")
        t3 = self.model.t3
        self.model.prepare_conditionals(str(reference_file), exaggeration=0.5)
        condition = self.model.conds.t3
        tokenizer = self.model.tokenizer
        speech_tokenizer = self.model.s3gen.tokenizer

        prepared = []
        for clip_path, text, language in normalized_rows:
            audio_16k, _ = self._load_audio(clip_path)
            text_tokens = tokenizer.text_to_tokens(
                punc_norm(text), language_id=language
            ).long().to("cuda")
            text_tokens = F.pad(text_tokens, (1, 1), value=0)
            text_tokens[0, 0] = t3.hp.start_text_token
            text_tokens[0, -1] = t3.hp.stop_text_token
            speech_tokens, lengths = speech_tokenizer.forward([audio_16k])
            speech_tokens = speech_tokens[0, : int(lengths[0])].long().to("cuda")
            if not len(speech_tokens):
                continue
            prepared.append((text_tokens, speech_tokens))
        if len(prepared) < 2:
            raise ValueError("At least two usable approved training clips are required.")

        # Speech tokens and the reference condition are ready, so free the decoder and
        # speaker encoder before backpropagating through the 520M-parameter T3.
        self.model.s3gen = None
        self.model.ve = None
        torch.cuda.empty_cache()
        t3.train()
        adapters = _install_lora(t3, rank, alpha, 0.05)
        optimizer = torch.optim.AdamW(
            [p for p in t3.parameters() if p.requires_grad],
            lr=learning_rate,
            weight_decay=0.01,
        )

        indices = list(range(len(prepared)))
        random.shuffle(indices)
        validation_count = max(1, round(len(indices) * 0.1))
        validation_indices = set(indices[:validation_count])
        training_indices = indices[validation_count:]
        if not training_indices:
            raise ValueError("Dataset needs both training and validation clips.")

        updates_per_epoch = math.ceil(
            len(training_indices) / gradient_accumulation_steps
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs * updates_per_epoch),
            eta_min=learning_rate * 0.1,
        )
        artifact_dir = _safe_child(TRAINING_MOUNT, f"voices/{voice_id}")
        if artifact_dir.exists():
            raise FileExistsError(f"A trained voice already exists: {voice_id}")
        artifact_dir.mkdir(parents=True)
        if job_id:
            _update_job(
                job_id,
                status="running",
                message="Prepared token sequences; beginning LoRA training.",
                phase="training",
                epoch=0,
                epochs=epochs,
                progress=0,
            )
        metrics = []
        best_validation_loss = float("inf")
        global_step = 0
        started = time.time()

        def calculate_loss(text_tokens, target_tokens):
            start_token = torch.full(
                (1, 1), t3.hp.start_speech_token, device="cuda", dtype=torch.long
            )
            inputs = torch.cat([start_token, target_tokens.view(1, -1)], dim=1)
            labels = torch.cat(
                [target_tokens, torch.tensor([t3.hp.stop_speech_token], device="cuda")]
            )
            embeddings, conditioning_length = t3.prepare_input_embeds(
                t3_cond=condition,
                text_tokens=text_tokens,
                speech_tokens=inputs,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = t3.tfmr(
                    inputs_embeds=embeddings,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=False,
                )
                first_speech_position = conditioning_length + text_tokens.size(1)
                hidden = output.hidden_states[-1][
                    :, first_speech_position:first_speech_position + labels.numel()
                ]
                logits = t3.speech_head(hidden).float()
                return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels)

        optimizer.zero_grad(set_to_none=True)
        for epoch in range(epochs):
            random.shuffle(training_indices)
            t3.train()
            epoch_losses = []
            for position, index in enumerate(training_indices):
                text_tokens, speech_tokens = prepared[index]
                loss = calculate_loss(text_tokens, speech_tokens)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}.")
                epoch_losses.append(float(loss.detach().cpu()))
                (loss / gradient_accumulation_steps).backward()
                final_batch = position + 1 == len(training_indices)
                should_update = (
                    (position + 1) % gradient_accumulation_steps == 0 or final_batch
                )
                if not should_update:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    [p for p in t3.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if global_step % 10 == 0:
                    log.info(
                        "voice=%s epoch=%d/%d step=%d train_loss=%.4f",
                        voice_id,
                        epoch + 1,
                        epochs,
                        global_step,
                        sum(epoch_losses) / len(epoch_losses),
                    )

            t3.eval()
            validation_losses = []
            with torch.no_grad():
                for index in validation_indices:
                    loss = calculate_loss(*prepared[index])
                    validation_losses.append(float(loss.cpu()))
            validation_loss = sum(validation_losses) / len(validation_losses)
            epoch_train_loss = sum(epoch_losses) / len(epoch_losses)
            metrics.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": epoch_train_loss,
                    "validation_loss": validation_loss,
                    "learning_rate": scheduler.get_last_lr()[0],
                }
            )
            if job_id:
                _update_job(
                    job_id,
                    status="running",
                    message=f"Finished epoch {epoch + 1} of {epochs}.",
                    phase="training",
                    epoch=epoch + 1,
                    epochs=epochs,
                    progress=round((epoch + 1) / epochs, 4),
                    metrics=metrics,
                    current_train_loss=epoch_train_loss,
                    current_validation_loss=validation_loss,
                )
            log.info(
                "voice=%s epoch=%d train_loss=%.4f validation_loss=%.4f",
                voice_id,
                epoch + 1,
                epoch_train_loss,
                validation_loss,
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                adapter_state = {}
                for module_path, adapter in adapters.items():
                    adapter_state[f"{module_path}.lora_A.weight"] = (
                        adapter.lora_A.weight.detach().cpu().contiguous()
                    )
                    adapter_state[f"{module_path}.lora_B.weight"] = (
                        adapter.lora_B.weight.detach().cpu().contiguous()
                    )
                save_file(adapter_state, str(artifact_dir / "adapter.safetensors"))
                (artifact_dir / "adapter_config.json").write_text(
                    json.dumps(
                        {
                            "base_model": "ResembleAI/chatterbox",
                            "base_revision": MODEL_REVISION,
                            "checkpoint": T3_FILENAME,
                            "languages": sorted({row[2] for row in normalized_rows}),
                            "target_modules": sorted(TARGET_MODULES),
                            "rank": rank,
                            "alpha": alpha,
                            "dropout": 0.05,
                            "scaling": alpha / rank,
                            "best_epoch": epoch + 1,
                            "validation_loss": validation_loss,
                            "training_minutes": round(total_seconds / 60, 2),
                            "clips": len(prepared),
                            "dataset_id": dataset_id,
                            "epochs": epochs,
                            "learning_rate": learning_rate,
                            "gradient_accumulation_steps": gradient_accumulation_steps,
                            "seed": seed,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            (artifact_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            training_volume.commit()

        summary = {
            "voice_id": voice_id,
            "dataset_id": dataset_id,
            "adapter_path": f"voices/{voice_id}/adapter.safetensors",
            "config_path": f"voices/{voice_id}/adapter_config.json",
            "metrics_path": f"voices/{voice_id}/metrics.json",
            "epochs": epochs,
            "best_validation_loss": best_validation_loss,
            "training_minutes": round(total_seconds / 60, 2),
            "clips": len(prepared),
            "rank": rank,
            "alpha": alpha,
            "seed": seed,
            "elapsed_seconds": round(time.time() - started, 1),
        }
        (artifact_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        training_volume.commit()
        if job_id:
            _update_job(
                job_id,
                status="completed",
                message="Training completed and adapter artifacts were saved.",
                phase="complete",
                progress=1,
                result=summary,
            )
        return summary

    @staticmethod
    def _load_audio(path):
        import librosa

        return librosa.load(str(path), sr=16_000, mono=True)


@app.function(
    image=api_image,
    timeout=60 * 60,
    volumes={TRAINING_MOUNT: training_volume},
)
def prepare_job(job_id: str, recordings: list[dict]) -> dict:
    _update_job(job_id, status="running", message="Transcription and clip preparation started.", phase="transcription")
    try:
        for recording in recordings:
            record_path = _safe_child(TRAINING_MOUNT, f"recordings/{recording['recording_id']}/recording.json")
            record = _read_json(record_path, {})
            record.update(status="processing")
            _write_json(record_path, record)
        result = DatasetPreparer().prepare.remote(job_id, recordings)
        _update_job(
            job_id,
            status="needs_review",
            message="Clips are ready. Review every transcript before training.",
            phase="review",
            dataset_id=job_id,
            progress=1,
            result=result,
        )
        for recording in recordings:
            record_path = _safe_child(TRAINING_MOUNT, f"recordings/{recording['recording_id']}/recording.json")
            record = _read_json(record_path, {})
            record.update(status="needs_review", dataset_id=job_id)
            _write_json(record_path, record)
        return result
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        _update_job(job_id, status="failed", message=message, phase="failed", error=message)
        for recording in recordings:
            record_path = _safe_child(TRAINING_MOUNT, f"recordings/{recording['recording_id']}/recording.json")
            record = _read_json(record_path, {})
            record.update(status="failed", error=message)
            _write_json(record_path, record)
        raise


@app.function(
    image=api_image,
    timeout=60 * 60 * 5,
    volumes={TRAINING_MOUNT: training_volume},
)
def training_job(
    job_id: str,
    dataset_id: str,
    reference_path: str,
    voice_id: str,
    epochs: int,
) -> dict:
    _update_job(job_id, status="running", message="GPU trainer started.", phase="loading_model", progress=0)
    try:
        result = T3FineTuner().train.remote(
            dataset_id,
            reference_path,
            voice_id,
            epochs=epochs,
            job_id=job_id,
        )
        _set_recording_status(dataset_id, "trained", voice_id=voice_id)
        return result
    except Exception as exc:
        from pathlib import Path
        import shutil

        partial = Path(TRAINING_MOUNT) / "voices" / voice_id
        if partial.is_dir() and not (partial / "summary.json").is_file():
            shutil.rmtree(partial)
            training_volume.commit()
        message = f"{type(exc).__name__}: {exc}"
        dataset_info_path = Path(TRAINING_MOUNT) / "datasets" / dataset_id / "dataset.json"
        dataset_info = _read_json(dataset_info_path, {})
        dataset_info["training_started"] = False
        dataset_info["last_training_error"] = message
        _write_json(dataset_info_path, dataset_info)
        _set_recording_status(dataset_id, "approved")
        _update_job(job_id, status="failed", message=message, phase="failed", error=message)
        raise


@app.cls(
    image=api_image,
    scaledown_window=300,
    max_containers=1,
    volumes={TRAINING_MOUNT: training_volume},
    secrets=[modal.Secret.from_name("chatterbox-api-auth")],
)
class TrainingAPI:
    @modal.asgi_app()
    def api(self):
        import csv
        import io
        import os
        import re
        import secrets
        import shutil
        import time
        import uuid
        from pathlib import Path

        from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
        from fastapi.responses import Response
        from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

        web = FastAPI(title="Chatterbox Personalization", version="1.0")
        bearer = HTTPBearer(auto_error=False)

        def require_auth(creds: HTTPAuthorizationCredentials | None = Depends(bearer)):
            expected = os.environ.get("API_AUTH_TOKEN")
            if not expected:
                raise HTTPException(500, "API_AUTH_TOKEN is not configured.")
            if (
                creds is None
                or creds.scheme.lower() != "bearer"
                or not secrets.compare_digest(creds.credentials, expected)
            ):
                raise HTTPException(401, "Invalid bearer token.", {"WWW-Authenticate": "Bearer"})

        def refresh_job(job):
            if (
                not job
                or job.get("status") not in {"queued", "running"}
                or not job.get("modal_call_id")
                or time.time() - job.get("updated_at", 0) < 60
            ):
                return job
            from modal.exception import TimeoutError as ModalTimeoutError

            try:
                modal.FunctionCall.from_id(job["modal_call_id"]).get(timeout=0)
            except ModalTimeoutError:
                return job
            except Exception as exc:
                message = f"Modal job failed before reporting completion: {type(exc).__name__}: {exc}"
                failed = _update_job(
                    job["id"], status="failed", message=message,
                    phase="failed", error=message,
                )
                if job.get("kind") == "training":
                    dataset_id = job.get("dataset_id")
                    if dataset_id:
                        dataset_path = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}/dataset.json")
                        info = _read_json(dataset_path, {})
                        info["training_started"] = False
                        info["last_training_error"] = message
                        _write_json(dataset_path, info)
                        _set_recording_status(dataset_id, "approved")
                elif job.get("kind") == "preparation":
                    for recording_id in job.get("recording_ids", []):
                        record_path = _safe_child(TRAINING_MOUNT, f"recordings/{recording_id}/recording.json")
                        record = _read_json(record_path, {})
                        record.update(status="failed", error=message)
                        _write_json(record_path, record)
                return failed
            training_volume.reload()
            return _read_json(Path(JOB_MOUNT) / f"{job['id']}.json", job)

        def job_or_404(job_id: str):
            if not re.fullmatch(r"[a-f0-9]{16}", job_id):
                raise HTTPException(404, "Training job not found.")
            training_volume.reload()
            value = _read_json(Path(JOB_MOUNT) / f"{job_id}.json")
            if value is None:
                raise HTTPException(404, "Training job not found.")
            return refresh_job(value)

        @web.get("/health")
        def health():
            return {"status": "ok"}

        @web.post("/v1/training/preparations", dependencies=[Depends(require_auth)])
        async def prepare_recordings(
            languages: list[str] = Form(),
            recordings: list[UploadFile] = File(),
        ):
            if not recordings or len(recordings) != len(languages) or len(recordings) > 8:
                raise HTTPException(422, "Upload one to eight recordings with one language per file.")
            job_id = uuid.uuid4().hex[:16]
            prepared_recordings = []
            allowed_extensions = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
            total_bytes = 0
            for upload, language in zip(recordings, languages):
                language = language.strip().lower()
                if language not in SUPPORTED_LANGUAGES:
                    raise HTTPException(422, "Each recording must be tagged en or hi.")
                extension = Path(upload.filename or "").suffix.lower()
                if extension not in allowed_extensions:
                    raise HTTPException(422, "Use WAV, MP3, FLAC, M4A, or OGG recordings.")
                raw = await upload.read(MAX_RECORDING_BYTES + 1)
                total_bytes += len(raw)
                if not raw or len(raw) > MAX_RECORDING_BYTES or total_bytes > MAX_RECORDING_BYTES:
                    raise HTTPException(413, "The combined recording upload limit is 256 MiB.")
                recording_id = uuid.uuid4().hex[:16]
                remote_path = f"recordings/{recording_id}/source{extension}"
                destination = _safe_child(TRAINING_MOUNT, remote_path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
                _write_json(destination.parent / "recording.json", {
                    "id": recording_id,
                    "filename": Path(upload.filename or "recording").name,
                    "language_id": language,
                    "status": "queued",
                    "created_at": time.time(),
                    "job_id": job_id,
                    "path": remote_path,
                })
                prepared_recordings.append({
                    "recording_id": recording_id,
                    "path": remote_path,
                    "language_id": language,
                })
            _update_job(
                job_id,
                status="queued",
                message="Recording upload complete; waiting for transcription.",
                kind="preparation",
                phase="queued",
                progress=0,
                recording_ids=[item["recording_id"] for item in prepared_recordings],
            )
            try:
                call = prepare_job.spawn(job_id, prepared_recordings)
            except Exception as exc:
                message = f"Could not queue transcription: {type(exc).__name__}: {exc}"
                _update_job(job_id, status="failed", message=message, phase="failed", error=message)
                for recording in prepared_recordings:
                    path = _safe_child(TRAINING_MOUNT, f"recordings/{recording['recording_id']}/recording.json")
                    item = _read_json(path, {})
                    item.update(status="failed", error=message)
                    _write_json(path, item)
                raise HTTPException(503, message) from exc
            _update_job(job_id, modal_call_id=call.object_id)
            return {"id": job_id, "status": "queued", "recording_ids": [r["recording_id"] for r in prepared_recordings]}

        @web.get("/v1/training/jobs", dependencies=[Depends(require_auth)])
        def list_jobs():
            training_volume.reload()
            root = Path(JOB_MOUNT)
            if not root.is_dir():
                return []
            jobs = [refresh_job(_read_json(path)) for path in root.glob("*.json")]
            return sorted((job for job in jobs if job), key=lambda job: job.get("updated_at", 0), reverse=True)

        @web.get("/v1/training/jobs/{job_id}", dependencies=[Depends(require_auth)])
        def get_job(job_id: str):
            return job_or_404(job_id)

        @web.get("/v1/training/recordings", dependencies=[Depends(require_auth)])
        def list_recordings():
            training_volume.reload()
            root = Path(TRAINING_MOUNT) / "recordings"
            if not root.is_dir():
                return []
            records = [_read_json(path / "recording.json") for path in root.iterdir()]
            return sorted((item for item in records if item), key=lambda item: item.get("created_at", 0), reverse=True)

        @web.get("/v1/training/voices/{voice_id}", dependencies=[Depends(require_auth)])
        def get_trained_voice(voice_id: str):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", voice_id):
                raise HTTPException(404, "Trained voice not found.")
            training_volume.reload()
            root = _safe_child(TRAINING_MOUNT, f"voices/{voice_id}")
            result = {}
            for name in ("summary.json", "adapter_config.json", "metrics.json"):
                value = _read_json(root / name)
                if value is not None:
                    result[name.removesuffix(".json")] = value
            if "summary" not in result:
                raise HTTPException(404, "Trained voice artifacts are not complete.")
            return result

        @web.get("/v1/training/voices/{voice_id}/artifacts/{name}", dependencies=[Depends(require_auth)])
        def download_voice_artifact(voice_id: str, name: str):
            if (
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", voice_id)
                or name not in {"adapter.safetensors", "adapter_config.json", "metrics.json", "summary.json"}
            ):
                raise HTTPException(404, "Artifact not found.")
            path = _safe_child(TRAINING_MOUNT, f"voices/{voice_id}/{name}")
            if not path.is_file():
                raise HTTPException(404, "Artifact not found.")
            media_type = "application/json" if name.endswith(".json") else "application/octet-stream"
            return Response(path.read_bytes(), media_type=media_type, headers={"Cache-Control": "no-store"})

        @web.get("/v1/training/datasets/{dataset_id}", dependencies=[Depends(require_auth)])
        def get_dataset(dataset_id: str):
            if not re.fullmatch(r"[a-f0-9]{16}", dataset_id):
                raise HTTPException(404, "Dataset not found.")
            training_volume.reload()
            root = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}")
            metadata = root / "metadata.csv"
            info = _read_json(root / "dataset.json")
            if not metadata.is_file() or not info:
                raise HTTPException(404, "Dataset not found.")
            with metadata.open(newline="", encoding="utf-8-sig") as handle:
                clips = list(csv.DictReader(handle))
            for clip in clips:
                clip["audio_url"] = f"/api/training/datasets/{dataset_id}/clips/{clip['clip_id']}/audio"
            return {**info, "clips_data": clips}

        @web.get("/v1/training/datasets/{dataset_id}/clips/{clip_id}/audio", dependencies=[Depends(require_auth)])
        def get_clip(dataset_id: str, clip_id: str):
            if not re.fullmatch(r"[a-f0-9]{16}", dataset_id) or not re.fullmatch(r"utterance_\d{5}", clip_id):
                raise HTTPException(404, "Clip not found.")
            path = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}/audio/{clip_id}.wav")
            if not path.is_file():
                raise HTTPException(404, "Clip not found.")
            return Response(path.read_bytes(), media_type="audio/wav", headers={"Cache-Control": "no-store"})

        @web.patch("/v1/training/datasets/{dataset_id}", dependencies=[Depends(require_auth)])
        def update_dataset(dataset_id: str, payload: dict):
            if not re.fullmatch(r"[a-f0-9]{16}", dataset_id):
                raise HTTPException(404, "Dataset not found.")
            training_volume.reload()
            root = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}")
            info = _read_json(root / "dataset.json")
            metadata = root / "metadata.csv"
            if not info or not metadata.is_file():
                raise HTTPException(404, "Dataset not found.")
            if info.get("training_started"):
                raise HTTPException(409, "Approved or used datasets are locked.")
            if info.get("status") == "approved":
                if payload.get("reopen") is not True:
                    raise HTTPException(409, "Approved datasets are locked. Reopen it explicitly to revise transcripts.")
                with metadata.open(newline="", encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
                for row in rows:
                    row["review_status"] = "needs_review"
                with metadata.open("w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else DATASET_COLUMNS)
                    writer.writeheader()
                    writer.writerows(rows)
                info.update(status="needs_review", approved_at=None)
                _write_json(root / "dataset.json", info)
                _set_recording_status(dataset_id, "needs_review")
                return {"id": dataset_id, "status": info["status"], "total_minutes": info["total_minutes"], "clips": info["clips"]}
            updates = payload.get("clips")
            if not isinstance(updates, list):
                raise HTTPException(422, "Provide a clips array.")
            with metadata.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            by_id = {row["clip_id"]: row for row in rows}
            for change in updates:
                row = by_id.get(change.get("clip_id"))
                if row is None:
                    raise HTTPException(422, "Unknown clip id in review changes.")
                transcript = str(change.get("transcription", "")).strip()
                if not transcript or len(transcript) > 2000:
                    raise HTTPException(422, "Each clip needs a transcript of 1–2000 characters.")
                status_value = change.get("review_status", "needs_review")
                if status_value not in {"approved", "needs_review"}:
                    raise HTTPException(422, "Transcript status must be approved or needs_review.")
                row["transcription"] = transcript
                row["review_status"] = status_value
            with metadata.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else DATASET_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            total_minutes = sum(float(row["duration_seconds"]) for row in rows) / 60
            all_approved = bool(rows) and all(row["review_status"] == "approved" for row in rows)
            if all_approved and total_minutes < 30:
                raise HTTPException(422, "The approved clips must total at least 30 minutes before approval.")
            info.update(
                status="approved" if all_approved else "needs_review",
                total_minutes=round(total_minutes, 2),
                clips=len(rows),
                approved_at=time.time() if all_approved else None,
            )
            _write_json(root / "dataset.json", info)
            _set_recording_status(dataset_id, info["status"])
            return {"id": dataset_id, "status": info["status"], "total_minutes": info["total_minutes"], "clips": info["clips"]}

        @web.delete("/v1/training/recordings/{recording_id}", dependencies=[Depends(require_auth)])
        def delete_recording(recording_id: str):
            if not re.fullmatch(r"[a-f0-9]{16}", recording_id):
                raise HTTPException(404, "Recording not found.")
            training_volume.reload()
            record_dir = _safe_child(TRAINING_MOUNT, f"recordings/{recording_id}")
            record = _read_json(record_dir / "recording.json")
            if not record:
                raise HTTPException(404, "Recording not found.")
            linked = []
            for meta_path in (Path(TRAINING_MOUNT) / "datasets").glob("*/metadata.csv"):
                dataset_dir = meta_path.parent
                info = _read_json(dataset_dir / "dataset.json", {})
                with meta_path.open(newline="", encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
                matching = [row for row in rows if row.get("recording_id") == recording_id]
                if not matching:
                    continue
                if info.get("status") == "approved" or info.get("training_started"):
                    raise HTTPException(409, "This recording is referenced by a protected approved or used dataset.")
                linked.append((dataset_dir, meta_path, info, rows, matching))
            if record.get("status") in {"queued", "processing"}:
                raise HTTPException(409, "Wait for recording processing to finish before deleting it.")
            for dataset_dir, meta_path, info, rows, matching in linked:
                removed_ids = {row["clip_id"] for row in matching}
                for clip_id in removed_ids:
                    clip_path = _safe_child(dataset_dir, f"audio/{clip_id}.wav")
                    clip_path.unlink(missing_ok=True)
                rows = [row for row in rows if row.get("recording_id") != recording_id]
                with meta_path.open("w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else DATASET_COLUMNS)
                    writer.writeheader()
                    writer.writerows(rows)
                info.update(
                    status="needs_review",
                    clips=len(rows),
                    total_minutes=round(sum(float(row["duration_seconds"]) for row in rows) / 60, 2),
                    languages=sorted({row["language_id"] for row in rows}),
                    approved_at=None,
                )
                _write_json(dataset_dir / "dataset.json", info)
                prep_stats = _read_json(dataset_dir / "preparation.json", {})
                prep_stats.update(
                    clips=len(rows),
                    total_minutes=info["total_minutes"],
                    languages=info["languages"],
                )
                _write_json(dataset_dir / "preparation.json", prep_stats)
            shutil.rmtree(record_dir)
            training_volume.commit()
            return {"deleted": recording_id, "datasets_updated": len(linked)}

        @web.post("/v1/training/jobs", dependencies=[Depends(require_auth)])
        async def start_training(
            dataset_id: str = Form(),
            voice_id: str = Form(),
            epochs: int = Form(5, ge=1, le=20),
            reference: UploadFile = File(),
        ):
            if not re.fullmatch(r"[a-f0-9]{16}", dataset_id):
                raise HTTPException(404, "Dataset not found.")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", voice_id):
                raise HTTPException(422, "Voice id may contain letters, digits, underscore, and hyphen.")
            extension = Path(reference.filename or "").suffix.lower()
            if extension not in {".wav", ".mp3", ".flac", ".m4a"}:
                raise HTTPException(422, "Use a WAV, MP3, FLAC, or M4A reference clip.")
            raw = await reference.read(15 * 1024 * 1024 + 1)
            if not raw or len(raw) > 15 * 1024 * 1024:
                raise HTTPException(413, "Reference clip must be smaller than 15 MiB.")
            training_volume.reload()
            dataset_dir = _safe_child(TRAINING_MOUNT, f"datasets/{dataset_id}")
            dataset_info = _read_json(dataset_dir / "dataset.json")
            if not dataset_info or dataset_info.get("status") != "approved":
                raise HTTPException(409, "Approve every transcript in a 30-minute dataset before training.")
            jobs_root = Path(JOB_MOUNT)
            for job_path in jobs_root.glob("*.json"):
                existing = _read_json(job_path, {})
                if existing.get("kind") == "training" and existing.get("status") in {"queued", "running"}:
                    raise HTTPException(409, "A training job is already active. Wait for it to finish before starting another.")
            artifact_dir = _safe_child(TRAINING_MOUNT, f"voices/{voice_id}")
            if (artifact_dir / "summary.json").is_file():
                raise HTTPException(409, "That personalized voice already has a completed adapter.")
            if artifact_dir.exists():
                shutil.rmtree(artifact_dir)
                training_volume.commit()
            job_id = uuid.uuid4().hex[:16]
            reference_path = f"references/{job_id}/reference{extension}"
            destination = _safe_child(TRAINING_MOUNT, reference_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            dataset_info["training_started"] = True
            dataset_info.pop("last_training_error", None)
            _write_json(dataset_dir / "dataset.json", dataset_info)
            _set_recording_status(dataset_id, "training", voice_id=voice_id)
            _update_job(
                job_id,
                status="queued",
                message="Training job queued; waiting for an A10G worker.",
                kind="training",
                phase="queued",
                progress=0,
                dataset_id=dataset_id,
                voice_id=voice_id,
                epochs=epochs,
            )
            try:
                call = training_job.spawn(job_id, dataset_id, reference_path, voice_id, epochs)
            except Exception as exc:
                dataset_info["training_started"] = False
                _write_json(dataset_dir / "dataset.json", dataset_info)
                _set_recording_status(dataset_id, "approved")
                message = f"Could not queue GPU training: {type(exc).__name__}: {exc}"
                _update_job(job_id, status="failed", message=message, phase="failed", error=message)
                raise HTTPException(503, message) from exc
            _update_job(job_id, modal_call_id=call.object_id)
            return {"id": job_id, "status": "queued", "voice_id": voice_id}

        return web
