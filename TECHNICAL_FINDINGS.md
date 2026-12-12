# Chatterbox Personalized Voice Platform — Technical Findings

**Date:** 2026-12-10  
**Scope:** Initial setup and technical investigation only (no app build, no weight downloads, no local GPU installs).  
**Source of truth:** Cloned repo `chatterbox/` (`resemble-ai/chatterbox` @ `ab55923`, 2026-11-04), official README/HF model cards, Modal docs, and community training repos (inspected, not installed).

---

## Executive verdict

Chatterbox **already provides zero-shot voice cloning** for English and Hindi via **Chatterbox Multilingual V3**. It does **not** ship official fine-tuning scripts. This project now includes its own pinned V3 T3 LoRA pilot workflow on Modal; community trainers remain reference material and are not installed or called.

---

## 1. What Chatterbox already provides

### 1.1 Repository status

- **License:** MIT
- **Package:** `chatterbox-tts` v0.1.7 (`pyproject.toml`)
- **Maintenance:** Official README states Chatterbox is **retired research as of August 2026** — public archive, no support/updates.
- **Local clone:** `D:\chatter-box studio\chatterbox` (source left unmodified)

### 1.2 High-level architecture (from source)

End-to-end generation is a cascaded pipeline:

1. **Text tokenizer** → grapheme / BPE tokens (+ optional `[language_id]` prefix for multilingual)
2. **Voice Encoder (VE)** → speaker embedding from reference audio
3. **T3 (Token-To-Token)** → autoregressive text→speech-token model (Llama or GPT-2 backbone)
4. **S3Tokenizer** → discrete speech tokens at **25 Hz** from **16 kHz** audio
5. **S3Gen** → speech tokens → mel → waveform at **24 kHz** (CosyVoice-derived CFM + HiFi-GAN style decoder)
6. **PerTh watermark** → every output is watermarked

Key source entrypoints:

| Module | Role |
|--------|------|
| `src/chatterbox/mtl_tts.py` | Multilingual TTS API |
| `src/chatterbox/tts.py` | English Chatterbox TTS |
| `src/chatterbox/tts_turbo.py` | Turbo / Nano (English, tags) |
| `src/chatterbox/vc.py` | Voice conversion (S3Gen only) |
| `src/chatterbox/models/t3/` | T3 transformer + `loss()` training hook |
| `src/chatterbox/models/s3gen/` | Speech decoder |
| `src/chatterbox/models/voice_encoder/` | Speaker embedding |
| `src/chatterbox/models/tokenizers/` | EN + multilingual tokenizers |

### 1.3 Model zoo (relevant to this project)

| Model | Size | Languages | Notes |
|-------|------|-----------|-------|
| **Chatterbox Multilingual V3** | ~500M | **23+ incl. `en`, `hi`** | **Recommended base for EN+Hindi** |
| Multilingual V2 | ~500M | 23+ | Legacy; `t3_model="v2"` |
| Single Language Pack — Hindi | ~500M | Hindi-specialized | `ResembleAI/Chatterbox-Multilingual-hi` |
| Chatterbox (English) | ~500M | English | CFG + exaggeration |
| Chatterbox-Turbo | ~350M | English | Paralinguistic tags; lower VRAM |
| Chatterbox-Nano | ~110M | English | CPU-friendly; tags |

**HF assets under `ResembleAI/chatterbox` (selected):**

- Multilingual T3: `t3_mtl23ls_v3.safetensors` (~2.1 GB), `t3_mtl23ls_v2.safetensors`
- English T3: `t3_cfg.safetensors`
- Decoders: `s3gen.pt` / `s3gen.safetensors`, `s3gen_v3.pt` / `s3gen_v3.safetensors` (~1.0 GB each)
- Voice encoder: `ve.pt` / `ve.safetensors` (~5.7 MB)
- Tokenizer: `grapheme_mtl_merged_expanded_v1.json`, `tokenizer.json`
- Builtin conditionals: `conds.pt`

### 1.4 Multilingual model that supports English + Hindi

**Use `ChatterboxMultilingualTTS` with V3:**

```python
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

model = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")
wav_en = model.generate(text_en, language_id="en", audio_prompt_path=ref_wav)
wav_hi = model.generate(text_hi, language_id="hi", audio_prompt_path=ref_wav)
```

Verified in `mtl_tts.py`:

- `SUPPORTED_LANGUAGES` includes `"en": "English"` and `"hi": "Hindi"`
- V3 checkpoint file: `t3_mtl23ls_v3.safetensors`
- Multilingual text vocab size: **2454** (`T3Config.multilingual()`)
- Speech vocab size: **8194** embedding table (S3 discrete vocab is 6561 + specials)

**Hindi Single Language Pack** (`ResembleAI/Chatterbox-Multilingual-hi`) is a **Hindi-specialized T3 finetune** (`t3_hi.safetensors`) for tighter Hindi quality. It is **not** a dual EN+HI product model. Official `from_pretrained()` does **not** load this pack by name; it would need a custom `from_local`-style loader and companion assets (`ve`, tokenizer, S3Gen). For a platform that must do **both English and Hindi well in one voice**, Multilingual V3 is the correct default base.

### 1.5 Zero-shot voice cloning (built-in)

This is **inference-time conditioning**, not training:

- Pass `audio_prompt_path` into `generate(...)`
- `prepare_conditionals()` loads ~**6 s** (16 kHz) for T3 speech-cond tokens and ~**10 s** (24 kHz) for S3Gen reference features
- Builds VE speaker embedding + S3Gen ref dict + optional exaggeration (`emotion_adv`)
- Cross-language cloning is supported but accent leakage is documented; README tip: match ref language to `language_id`, or lower `cfg_weight` (even to `0`)

**Speaking style controls available today:**

- Multilingual / English: `exaggeration`, `cfg_weight`, `temperature`, `repetition_penalty`
- Turbo/Nano only: inline paralinguistic tags (`[laugh]`, `[chuckle]`, `[cough]`, …) — **English-centric**, not the multilingual path

### 1.6 Dependencies (pinned / notable)

From `pyproject.toml`: Python ≥3.10; `torch`/`torchaudio` 2.6 (or ≥2.9 on 3.14+); `transformers==5.2.0`; `diffusers==0.29.0`; `librosa`, `s3tokenizer`, `safetensors`, `resemble-perth` (git), `gradio`, Japanese/Chinese helpers (`pykakasi`, `spacy-pkuseg`), etc.

Developed/tested by Resemble on **Python 3.11**.

### 1.7 What exists for “training” inside official code

- `T3.forward(..., training=True)` and `T3.loss(...)` implement CE losses for text and speech tokens
- **No** `train.py`, dataset loaders, configs, or fine-tune docs in the official repo
- Resemble AI previously stated they would **not** release training code (GitHub issues #32, #45); paid API was the official fine-tune path — now moot given retirement/archive notice

---

## 2. Zero-shot cloning vs actual model fine-tuning

| | Zero-shot voice cloning | Actual model fine-tuning |
|--|-------------------------|---------------------------|
| **What changes** | Runtime conditionals only | Model weights (usually T3; optionally S3Gen) |
| **User audio needed** | ~5–10 seconds reference | Prefer **30–60+ minutes** segmented + transcribed |
| **Persisted artifact** | Reference WAV / cached `conds` | Checkpoint / LoRA adapter |
| **Official support** | **Yes** | **No** (hooks only) |
| **EN + HI** | Yes via Multilingual V3 + `language_id` | Via community scripts + same base |
| **Best for** | Quick demos, MVP inference | Stronger speaker identity, style, accent stability |

**Implication for product goals:** uploading 30–60 minutes and “saving a personalized model checkpoint” is a **fine-tuning product**, not what `audio_prompt_path` alone does. Zero-shot can still power an early MVP (upload short refs → generate).

---

## 3. Dataset requirements, preprocessing, trainable parts, GPU

### 3.1 Dataset requirements (practical, from community tooling + our recording script)

For **zero-shot**:

- Clean mono speech, quiet room
- One good **≥5–10 s** reference (official conditioning uses up to ~10 s for decoder)

For **fine-tuning a personal voice** (community consensus):

- **~30+ minutes** minimum for a basic speaker adapt; more hours if language quality is weak
- Clips typically **3–15 s**; community trainers warn against clips longer than ~**34 s** (speech-token length limits; truncation can drop EOS)
- Accurate **transcripts** aligned to audio (Whisper / manual)
- Prefer separate English and Hindi (and style) sittings — matches existing `chatterbox-recording-script.md`
- Format targets used by community kits: LJSpeech CSV, JSON `{id, text}`, or `wav`+`txt` pairs; HF datasets with audio + text columns for Trainer-based scripts

### 3.2 Preprocessing pipeline (what we must build / adopt)

Typical community pipeline (not in official repo):

1. Upload long recordings → silence trim / VAD segment
2. Transcribe + language tag (`en` / `hi`)
3. Resample as needed (VE/S3 path uses 16 kHz; output SR is 24 kHz)
4. Extract **S3 speech tokens** and **VE speaker embeddings**
5. Tokenize text with multilingual tokenizer + `language_id`
6. Persist per-clip tensors for training
7. Optional: hold out a clean reference clip for inference callbacks

### 3.3 Trainable model components

| Component | Train? | Notes |
|-----------|--------|-------|
| **T3** | **Primary target** | Contains `loss()`; community fine-tunes this |
| **S3Gen / flow** | Optional / secondary | Some community scripts exist; reports of incomplete/broken S3 training paths; many users freeze it |
| **Voice Encoder** | Usually frozen | Used as conditioner |
| **S3Tokenizer** | Frozen | Shared discrete codec |
| **LoRA on T3** | Recommended for ≤~10 h data | Lower VRAM, less forgetting |

### 3.4 GPU requirements (guidance)

| Workload | Suggested GPU | Notes |
|----------|---------------|-------|
| Multilingual / Turbo **inference** | **A10G** (or similar 16–24 GB) | Modal’s official example uses A10G for Turbo |
| Nano inference | CPU possible | Slower; Railway CPU templates exist |
| **LoRA fine-tune** (T3) | **16 GB min**, 24 GB better | Batch 1 + grad accum on smaller cards |
| **Full T3 fine-tune** (Standard/Multilingual) | **24 GB+** | Sequence length dominates VRAM |

Local machine: **do not** download multi-GB weights or install CUDA stacks; run GPU work on Modal.

---

## 4. Compatible open-source training implementations (not installed)

Official training is unavailable. Compatible community options:

| Repository | Focus | Fit for us |
|------------|-------|------------|
| [99eren99/chatterbox-multilingual-finetuning](https://github.com/99eren99/chatterbox-multilingual-finetuning) | Monolingual FT of **multilingual** T3 (+ S3 script) | **Best conceptual match** for EN/HI via `language_id` |
| [stlohrey/chatterbox-finetuning](https://github.com/stlohrey/chatterbox-finetuning) | Original T3 (+ S3/flow) Trainer scripts | Proven lineage; more English/original-checkpoint oriented |
| [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning) | LoRA/full FT for Nano/Turbo/**Standard**; dataset formats; preprocess | Strong engineering polish; Standard path closest to multilingual grapheme vocab |
| [Ahmed-Ezzat20/chatterbox-finetuning-multilingual](https://github.com/Ahmed-Ezzat20/chatterbox-finetuning-multilingual) | LoRA multilingual; metadata.csv workflow | Useful LoRA reference |
| [gokhaneraslan/tts-dataset-generator](https://github.com/gokhaneraslan/tts-dataset-generator) | Audio → Whisper → LJSpeech-like dataset | Useful for 30–60 min prep |

**Caveats:**

- Most are WIP; pin commits; expect fork/vendoring
- Official repo retirement means upstream API drift will not be fixed
- Multilingual V3 vs older checkpoints: verify T3 filename (`t3_mtl23ls_v3.safetensors`) and S3Gen variant (`s3gen.pt` vs `s3gen_v3.*`) before training
- Hindi pack weights use different filenames (`t3_hi.safetensors`) and are outside the stock loader

These repositories remain uninstalled; the current pilot uses the project's own pinned trainer because the community scripts were WIP or had base-model/language mismatches.

---

## 5. Modal GPU + Railway hosting approach

### 5.1 Recommended split

```
[Browser / Client]
        │
        ▼
[Railway]  App + API (Node/Python), auth, DB, job queue, signed URLs
        │
        ├── object storage (Cloudflare R2 / S3 / Modal Volume)
        │       • raw uploads, prepared dataset, checkpoints, refs
        │
        └── [Modal] GPU workers
                • inference.generate(text, lang, voice_id)
                • training.finetune(dataset_uri) → checkpoint_uri
```

**Why this split**

- **Railway** is strong for always-on web apps; GPU/training is a poor fit (CPU templates for Chatterbox exist but are slow for multilingual and unsuitable for fine-tuning).
- **Modal** already documents a Chatterbox TTS GPU example (A10G, FastAPI endpoint, `chatterbox-tts` image). Extend that pattern for Multilingual V3 and for long-running training jobs.
- Keep **weights and checkpoints off Railway** disk; store on R2/S3/Modal Volume and load into Modal containers at job start.

### 5.2 Inference on Modal

1. Build image: install pinned `chatterbox-tts` and compatible LoRA loading code
2. On container enter: `ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")`
3. Endpoint accepts: text, `language_id` (`en`/`hi`), reference audio path or voice_id → stored ref
4. Load per-voice T3 LoRA adapter while preserving the base V3 path
5. Return WAV bytes; persist outputs to object storage if needed

Cold starts: keep `scaledown_window` tuned; optionally pin a warm pool for paid tiers.

### 5.3 Training on Modal

1. Railway receives 30–60 min uploads → writes to object storage → enqueues job
2. Modal training function (A10G/A100, hours-scale timeout):
   - download base weights once (Modal image bake or Volume cache)
   - transcribe and segment recordings, then run the pinned V3 T3 LoRA trainer
   - save adapter, config, metrics, and summary in the shared Modal Volume
3. Railway marks voice `ready` and points inference at checkpoint URI

### 5.4 Compatibility issues to plan for

- **Retired upstream** — treat `chatterbox/` as a vendored dependency; pin commit `ab55923` (or later known-good)
- **Git dependency** `resemble-perth` in `pyproject.toml` — Modal image builds must allow git installs
- **Heavy downloads** (~2 GB T3 + ~1 GB S3Gen) — bake or cache on Modal, never on local/Railway request path
- **Watermarking** — all official inference paths apply PerTh; product/legal policy should acknowledge this
- **Single-language Hindi pack** vs Multilingual V3 loaders — different file names; stick to V3 unless Hindi-only specialization is required
- **Speaking styles** — true multi-style personalization is not a first-class multilingual API; plan for (a) style-specific reference clips, (b) exaggeration/CFG, and/or (c) fine-tune data tagged by style

---

## 6. Implementation inventory

| Layer | Current implementation | Remaining |
|-------|------------------------|-----------|
| Product UI/API | Local Studio UI and API support references, training upload, review, jobs, generation | Configure and deploy |
| Storage + DB | SQLite reference library; Modal Volume v2 stores raw recordings, datasets, jobs, and adapters | Per-user ownership, retention automation, delete-approved-dataset workflow |
| Dataset preparation | Whisper transcription, VAD, segmentation, metadata, clip playback, transcript edits/approval | Run and inspect with real recordings |
| Training | Custom V3 T3 LoRA trainer on Modal A10G; schema/audio validation before GPU scheduling, leakage-aware held-out splits, token-limit checks, baseline scores, single-batch sanity check, best-checkpoint saving | Run a real pilot and assess results |
| Personalized inference | Revision/key-validated LoRA loader, base fallback, Studio selection and comparison | Deploy updated service and run with real trained adapter |
| Monitoring | Per-epoch validation and golden loss/token accuracy, persistent job status/logs, evaluation artifact, randomized blind A/B ratings | Real listening, WER/speaker-similarity scoring, alerts |

---

## 7. Technical limitations (summary)

1. Official repo = **inference + architecture**, not a training product.
2. Project is **unmaintained/retired** — long-term risk; pin and vendor.
3. Zero-shot ≠ saved personalized checkpoint.
4. Multilingual style tags (Turbo-style) are **not** on the V3 multilingual path.
5. 30–60 min helps fine-tuning but is still small vs original pretraining (0.5M hours claimed); expect LoRA + careful regularization.
6. Community S3Gen training is less mature than T3; start T3-only.
7. Local machine cannot practically train or comfortably run Multilingual V3 without cloud GPU.

---

## 8. Recommended implementation approach

**Phase A — Personalized training pilot (implementation ready; real run pending)**  
Prepare reviewed English/Hindi clips, then fine-tune only the V3 T3 transformer with LoRA on Modal A10G. Keep S3Gen, S3Tokenizer, and the speaker encoder frozen. Compare listening samples with the zero-shot voice before productizing the adapter.

**Phase B — Adapter evaluation (automatic checks and blind comparison implemented; real listening pending)**  
Training makes deterministic train/validation/golden splits, evaluates base V3 and the selected best-validation adapter on held-out token loss and accuracy, and records a single-batch optimizer sanity check. Studio generates identical prompts with the same reference, randomizes Voice A/B, and records human ratings before revealing the labels. Token metrics are not acoustic or perceptual quality scores; a real speaker must listen for similarity, intelligibility, language/accent stability, and overfitting. A curated golden set, ASR WER, and speaker-similarity metric remain future work.

**Phase C — Personalized inference (code implemented; deployment pending)**  
The Modal inference loader validates and loads a per-voice LoRA adapter. Studio can select base V3 or an adapter and request a same-reference comparison. Keep zero-shot generation available while an adapter is being evaluated.

**Phase D — Product deployment (remaining)**  
Deploy the updated Modal inference and personalization apps, configure the Studio URLs/secrets, then deploy the Studio. Add per-user tenant isolation, retention automation, and a user-controlled deletion path for approved datasets. Keep S3Gen frozen unless listening audits show a clear reason to train it.

**Base model choice:** `ChatterboxMultilingualTTS` + `t3_model="v3"` for EN+Hindi. Consider Hindi Single Language Pack only for Hindi-heavy SKUs after custom loader work.

---

## 9. Implementation status and next steps

**2026-12-13 update.** The [Modal inference service](modal_service/README.md) was previously deployed and its base V3 API produced valid 24 kHz WAV outputs in both languages. The project includes adapter loading/switching, a separately authenticated preparation/training API, persistent job status/progress, transcript review/approval, duplicate prevention, retry recovery, and protected recording deletion. New training gates validate the CSV manifest and WAV properties before dispatching to GPU; splits are recording-grouped or chronological with purge gaps and duplicate-transcript filtering; token overflows now fail explicitly. Training records base validation/golden loss and speech-token accuracy, runs and restores a single-clip overfit sanity probe, tracks per-epoch held-out metrics, and saves an evaluation artifact with the best-validation adapter. Studio blind A/B review randomizes base/adapter labels, collects human ratings before reveal, and supports local JSON export.

Local checks use synthetic data and mocked Modal requests. They cover trainer/inference adapter key and output compatibility, base restoration, approval and upload/job lifecycles, schema/audio-header validation, path safety, recording/time split leakage controls, token-length failures, and rejecting a malformed dataset before GPU dispatch. These checks do **not** validate Whisper, A10G optimization behavior, checkpoint quality, or personal-voice inference.

Still open: provide real recordings and a separate reference; explicitly run transcription and training; inspect evaluation metrics and complete blind listening for English/Hindi; optionally curate a fixed golden benchmark and add ASR WER/speaker-similarity scoring; deploy the updated Modal files; configure API URLs on Studio; then deploy Studio. The pilot has not been trained and no personal audio was available. Per-user tenant isolation, automated retention, and deletion of protected approved datasets remain product-hardening items.

---

## 10. Evidence index

| Claim | Evidence |
|-------|----------|
| EN+HI supported | `mtl_tts.py` `SUPPORTED_LANGUAGES`; README language list |
| V3 checkpoint | `MULTILINGUAL_T3_MODELS["v3"]` → `t3_mtl23ls_v3.safetensors` |
| Zero-shot via ref audio | `prepare_conditionals` / `generate(..., audio_prompt_path=...)` |
| Training hook, no trainer | `T3.loss()` present; no `train.py` in repo |
| Official FT refused | GitHub issues #32, #45 (Resemble response) |
| Hindi dedicated pack | HF `ResembleAI/Chatterbox-Multilingual-hi` |
| Modal inference pattern | https://modal.com/docs/examples/chatterbox_tts |
| Community FT | 99eren99, stlohrey, gokhaneraslan repos (READMEs) |
| Repo retired | Official README banner (Aug 2026) |
| Clone pin | `ab55923c27757c90cfcc407baa57dc25a7d25217` |

---

*Investigation complete. Original Chatterbox source was not modified. No model weights were downloaded locally.*
