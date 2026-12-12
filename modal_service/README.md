# Chatterbox Multilingual Inference (Modal)

Zero-shot English / Hindi TTS on Modal **A10G**, using official **Chatterbox Multilingual V3** (`ChatterboxMultilingualTTS`, `t3_model="v3"`).

Model weights and GPU execution stay on Modal. Your laptop only needs the Modal CLI (+ optional `requests` for HTTP tests).

The Modal image installs Chatterbox from upstream commit `ab55923`. That source includes the V3 checkpoint selector used by this service. The PyPI `0.1.7` build lacks that selector.

## Endpoints

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| `GET` | `/health` | No | Readiness / model metadata |
| `POST` | `/v1/tts` | Bearer | Multipart TTS → 24 kHz, 16-bit PCM WAV |
| `GET` | `/v1/adapters` | Bearer | List compatible trained T3 LoRA adapters |

### `POST /v1/tts` form fields

| Field | Required | Notes |
|-------|----------|--------|
| `text` | yes | Text to speak |
| `language_id` | yes | `en` or `hi` |
| `reference_audio` | yes | Voice reference file (WAV recommended, ~5–10 s) |
| `exaggeration` | no | Default `0.5` (official expressiveness control) |
| `cfg_weight` | no | Default `0.5` |
| `temperature` | no | Default `0.8` |
| `repetition_penalty` | no | Default `1.2` |
| `min_p` | no | Default `0.05` |
| `top_p` | no | Default `1.0` |
| `adapter_id` | no | Trained voice ID; omit or leave empty for base V3 |

Turbo-style tags like `[laugh]` are **not** supported on the multilingual path.

## One-time setup

```powershell
# From the workspace root: D:\chatter-box studio

# 1) Modal client (if not already installed)
py -m pip install modal requests

# 2) Authenticate (opens browser)
py -m modal setup

# 3) Confirm profile
py -m modal profile current

# 4) Create API bearer secret (pick a long random token)
py -m modal secret create chatterbox-api-auth API_AUTH_TOKEN="replace-with-a-long-random-token"
```

GPU usage requires a payment method on your Modal account.

## Deploy

```powershell
cd "D:\chatter-box studio"
$env:PYTHONUTF8 = "1"
modal deploy modal_service/app.py
```

Copy the printed **ASGI URL** for `MultilingualTTS.api` (ends with `.modal.run`). First cold start downloads Multilingual V3 weights onto Volume `chatterbox-mtl-weights` (~3 GB) and caches them for later starts.

## Test without HTTP (Modal RPC)

```powershell
cd "D:\chatter-box studio"

# English
py -m modal run modal_service/app.py --language-id en --text "Hello from Chatterbox on Modal." --output-path modal_service/outputs/smoke_en.wav

# Hindi
py -m modal run modal_service/app.py --language-id hi --text "नमस्ते, यह परीक्षण है।" --output-path modal_service/outputs/smoke_hi.wav
```

## Test the deployed HTTP API

```powershell
cd "D:\chatter-box studio"

$env:CHATTERBOX_API_URL = "https://YOUR_WORKSPACE--chatterbox-mtl-inference-multilingualtts-api.modal.run"
$env:API_AUTH_TOKEN = "replace-with-a-long-random-token"

# Health
Invoke-RestMethod -Uri "$env:CHATTERBOX_API_URL/health"

# English + Hindi via test client
py modal_service/test_client.py --language en --output modal_service/outputs/api_en.wav
py modal_service/test_client.py --language hi --output modal_service/outputs/api_hi.wav
```

The client checks that `/health` reports a ready V3 model for the requested language and validates the WAV frames and sample rate before saving the file. Use `--reference path\to\voice.wav` to test with your own clip. Without `--reference`, the client uses Modal's public example clip.

Or with curl (Git Bash / WSL):

```bash
curl -sS "$CHATTERBOX_API_URL/health"

curl -X POST "$CHATTERBOX_API_URL/v1/tts" \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -F "text=Hello from Chatterbox on Modal." \
  -F "language_id=en" \
  -F "reference_audio=@/path/to/reference.wav" \
  -F "exaggeration=0.5" \
  -F "cfg_weight=0.5" \
  --output speech_en.wav
```

## Cost controls

- GPU: `A10G`
- `scaledown_window=300` → container exits after **5 minutes idle**
- Concurrent inputs capped at **1** (safe: model mutates voice conditionals per request)
- Weights persist on Volume `chatterbox-mtl-weights` so cold starts skip re-download after the first fetch

## Personalized adapters

The inference class mounts both `chatterbox-mtl-weights` and `chatterbox-training-data`, each using Volume version 2. It checks the adapter base revision, V3 checkpoint, target projection names, rank, and exact safetensors key set before loading weights. The frozen base T3 stays wrapped in memory; requests without `adapter_id` disable all LoRA layers and use base V3. Requests with a completed adapter enable that adapter. The class processes one request at a time because both T3 conditionals and adapter selection are mutable state.

The updated Modal app must be deployed before the Studio can list or use adapters:

```powershell
modal deploy modal_service/app.py
```

Long recordings and training jobs use the separate [personalization service](../studio/README.md#modal-service-setup-deployment-is-a-separate-explicit-step). Deploy it explicitly when ready:

```powershell
modal deploy modal_service/training_app.py
```

That app exposes authenticated `/v1/training/preparations`, `/v1/training/recordings`, `/v1/training/datasets`, and `/v1/training/jobs` endpoints through `TrainingAPI`. It uses the same bearer secret. No training runs just because the service is deployed; upload/prepare and train are separate user actions. The code changes here have not been deployed from this turn.

Before it dispatches training, the API checks the approved CSV and every mono 16 kHz 16-bit PCM WAV against its metadata, rejects duplicate IDs/paths and overlong transcripts, checks the 30-minute minimum, and proves that a leakage-aware train/validation/golden split is possible. The trainer checks text and speech token ceilings without truncation, records base and best-adapter held-out token loss/accuracy, runs a five-step single-example optimizer sanity check with parameter restoration, and saves `evaluation.json` alongside `metrics.json`, `summary.json`, and the adapter. The automatic scores measure speech-token prediction only; the Studio blind A/B flow is required for human voice-quality assessment.

## Layout

```text
modal_service/
  app.py           # Modal image, Volume cache, GPU class, FastAPI ASGI
  training_app.py  # Transcript review API, Modal prep and T3 LoRA jobs
  test_client.py   # Lightweight HTTP verifier
  README.md
  outputs/         # Local smoke-test WAVs (gitignored if you add one)
```

The original `chatterbox/` clone is not modified.
