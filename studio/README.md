# Chatter Box Studio

The private studio saves short reference recordings in SQLite and sends English or Hindi scripts to the Chatterbox Multilingual V3 service on Modal. It also provides an explicit long-recording preparation, transcript approval, training-job, adapter selection, and base-versus-adapter preview workflow. The Modal bearer token stays on the server.

## Local development

Set `CHATTERBOX_API_URL` to the inference API URL, `CHATTERBOX_TRAINING_API_URL` to the personalization API URL, and `API_AUTH_TOKEN` to the shared Modal bearer token in the server process environment. Run from `studio/`:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. For a short reference, choose a clear WAV, MP3, or FLAC recording. `STUDIO_PASSWORD` enables browser sign-in as `studio` even in local development. SQLite defaults to `data/voices.sqlite3`.

## Railway

Deploy `studio/` as the service root with its Dockerfile. If using a repository containing this directory, set the Railway config file path to `/studio/railway.toml`. Mount a persistent volume at `/data` and set `STUDIO_DB_PATH=/data/voices.sqlite3`. Set `CHATTERBOX_API_URL`, `CHATTERBOX_TRAINING_API_URL`, `API_AUTH_TOKEN`, and `STUDIO_PASSWORD` as service variables, then use the service's HTTPS URL. Sign in as `studio` with the configured password. [Railway config as code](https://docs.railway.com/config-as-code)

This pilot has one shared private voice library behind the studio sign-in. Reference clips persist on the server volume. The browser keeps the latest rendered audio for playback or download until the page is closed or reloaded.

## Personalized training pilot

The training path fine-tunes **Chatterbox Multilingual V3 T3 with LoRA** on Modal A10G. It freezes the speaker encoder, speech tokenizer, and S3Gen decoder. It uses the pinned upstream commit recorded in `modal_service/training_app.py`; the original `chatterbox/` checkout remains untouched. Training artifacts are adapters, not standalone models. The updated inference service loads compatible adapters from the shared Modal Volume and can switch back to the base model for each request.

Before a GPU job is queued, the API validates the approved CSV, unique clip IDs and paths, transcript lengths, prepared WAV headers and measured durations, language tags, and the 30-minute minimum. It creates a deterministic leakage-aware 80/10/10 train/validation/golden split: three or more source recordings are held out by recording; smaller recording sets use chronological clip splits with a one-clip purge at each boundary and require segment timestamps. Exact repeated transcripts are excluded across splits. Oversized text or speech token sequences fail with a clip-specific message instead of being silently truncated. The trainer measures base V3 validation and golden loss/accuracy, checks that a five-step single-clip probe can reduce loss (then restores the initial adapter weights), tracks validation and golden metrics per epoch, and saves the best-validation adapter plus `evaluation.json`.

Studio's comparison generates the same prompt/reference with base and adapter, randomizes Voice A/B, asks for speaker-similarity, clarity, and naturalness ratings before revealing model labels, and stores the review history in that browser for JSON download. This human review is the quality gate. The automatic golden scores are held-out speech-token cross-entropy/accuracy; they do **not** measure speaker similarity, naturalness, or intelligibility, and the automatically selected golden split is not a manually curated benchmark.

Plan on at least **30 minutes of clean, transcribed speech** for a pilot; 30–60 minutes is a better starting range. For an English/Hindi voice, record separate sessions and tag each correctly. The prepare job uploads recordings to the persistent Modal Volume `chatterbox-training-data`, normalizes and segments them, then drafts transcripts with Whisper. It downloads a dataset folder so you can listen to every clip and correct `metadata.csv` locally.

From the workspace root in PowerShell, after the Modal training API is deployed and the environment variables above are set:

```powershell
python -m pip install -r studio/requirements.txt
$env:CHATTERBOX_TRAINING_API_URL = "https://<workspace>--chatterbox-personalization-trainingapi-api.modal.run"
$env:API_AUTH_TOKEN = "<same token stored in chatterbox-api-auth>"

python studio/train_voice.py prepare `
  --recording en=path\to\english-session.wav `
  --recording hi=path\to\hindi-session.wav `
  --output training_data
```

Use only the language recordings you have. The command waits for transcription and downloads a dataset folder. Listen to every clip, correct its transcript and language in `metadata.csv`, and change each `review_status` to `approved`. Training checks approvals, clip paths and durations, language tags, and the 30-minute minimum before requesting a job.

Then start training with the `job_id` printed by `prepare` (without the `dataset-` prefix) and a separate clean 5–10 second reference WAV:

```powershell
python studio/train_voice.py train `
  --dataset training_data\dataset-JOB_ID `
  --dataset-id JOB_ID `
  --reference path\to\reference.wav `
  --voice-id my-voice
```

The command waits for completion and downloads `adapter.safetensors`, its base-model configuration, training metrics, and summary into `trained_voices\my-voice`. The Studio shows job progress and logs, offers recording deletion, and protects approved or used datasets from deletion. An approved dataset can be explicitly reopened before training; clips must be approved again. Start with the defaults (5 epochs, rank 8), then use **Compare base and trained voice** to listen before treating the adapter as useful.

## Modal service setup (deployment is a separate, explicit step)

The Studio training UI and CLI require the `TrainingAPI` endpoint from `modal_service/training_app.py`. The inference endpoint must also be updated to include adapter loading and the shared training Volume. Deploying these services is not part of code implementation:

```powershell
modal deploy modal_service/training_app.py
modal deploy modal_service/app.py
```

Use the `TrainingAPI` URL printed by Modal as `CHATTERBOX_TRAINING_API_URL`, the `MultilingualTTS` URL as `CHATTERBOX_API_URL`, and the same `chatterbox-api-auth` secret as `API_AUTH_TOKEN`. Both deployed apps must be able to mount `chatterbox-training-data` (Volume version 2). No GPU job starts on deploy; transcription starts only when a recording is submitted, and fine-tuning starts only when Train is explicitly submitted.

The shared private pilot assumes one trusted Studio account; it does not yet provide per-user tenant isolation or object-store signed URLs. Source audio, prepared clips, reference clips, job files, and adapters remain in the Modal Volume until removed. Approved or used datasets are deliberately protected from recording deletion; retention automation and an owner-controlled delete-approved-dataset workflow remain deployment-readiness work.
