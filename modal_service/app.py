"""
Chatterbox Multilingual V3 inference on Modal GPU.

All model downloads and inference run remotely. Local machine only needs
the `modal` client (and optionally `requests` for HTTP tests).
"""

import modal

APP_NAME = "chatterbox-mtl-inference"
MODEL_VOLUME_NAME = "chatterbox-mtl-weights"
TRAINING_VOLUME_NAME = "chatterbox-training-data"
AUTH_SECRET_NAME = "chatterbox-api-auth"

# Paths inside the GPU container
MODEL_MOUNT = "/models"
MODEL_DIR = f"{MODEL_MOUNT}/ResembleAI/chatterbox"
HF_CACHE = f"{MODEL_MOUNT}/hf-cache"

REPO_ID = "ResembleAI/chatterbox"
T3_MODEL = "v3"
T3_FILENAME = "t3_mtl23ls_v3.safetensors"
MODEL_REVISION = "ab55923c27757c90cfcc407baa57dc25a7d25217"
TARGET_MODULES = {"q_proj", "v_proj"}
TRAINING_MOUNT = "/training"

# Files required by ChatterboxMultilingualTTS.from_local (see mtl_tts.py)
WEIGHT_FILES = (
    "ve.pt",
    T3_FILENAME,
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json",
)

# Product API languages (model supports more; we expose EN + HI only)
API_LANGUAGES = {"en": "English", "hi": "Hindi"}


def _install_inference_lora(t3, rank: int, alpha: int):
    """Wrap V3 attention projections using the same names and scaling as training."""
    from torch import nn

    class AdapterLinear(nn.Module):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer
            self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
            self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)
            self.lora_A.to(device=base_layer.weight.device, dtype=base_layer.weight.dtype)
            self.lora_B.to(device=base_layer.weight.device, dtype=base_layer.weight.dtype)
            self.scaling = alpha / rank
            self.enabled = False

        def forward(self, hidden_states):
            base = self.base_layer(hidden_states)
            if not self.enabled:
                return base
            return base + self.lora_B(self.lora_A(hidden_states)) * self.scaling

    wrappers = {}
    for path, module in list(t3.tfmr.named_modules()):
        if path.rsplit(".", 1)[-1] not in TARGET_MODULES:
            continue
        if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
            wrappers[path] = module
            module.scaling = alpha / rank
            continue
        parent_path, _, name = path.rpartition(".")
        parent = t3.tfmr.get_submodule(parent_path) if parent_path else t3.tfmr
        wrapper = AdapterLinear(module)
        parent._modules[name] = wrapper
        wrappers[path] = wrapper
    if not wrappers:
        raise ValueError("No V3 attention projection layers matched this adapter.")
    return wrappers


def _load_inference_lora(t3, state: dict, rank: int, alpha: int):
    import torch

    wrappers = _install_inference_lora(t3, rank, alpha)
    expected = {
        f"{path}.lora_{part}.weight"
        for path in wrappers
        for part in ("A", "B")
    }
    if set(state) != expected:
        raise ValueError("Adapter weights do not match the V3 T3 attention layers.")
    for path, layer in wrappers.items():
        if (
            state[f"{path}.lora_A.weight"].shape != layer.lora_A.weight.shape
            or state[f"{path}.lora_B.weight"].shape != layer.lora_B.weight.shape
        ):
            raise ValueError("Adapter tensor shapes do not match this V3 base model.")
    with torch.no_grad():
        for path, layer in wrappers.items():
            layer.lora_A.weight.copy_(state[f"{path}.lora_A.weight"])
            layer.lora_B.weight.copy_(state[f"{path}.lora_B.weight"])
            layer.scaling = alpha / rank
            layer.enabled = True
    return wrappers

model_volume = modal.Volume.from_name(
    MODEL_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)
training_volume = modal.Volume.from_name(
    TRAINING_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .uv_pip_install(
        # The PyPI 0.1.7 build lacks the V3 checkpoint selector.
        "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@ab55923c27757c90cfcc407baa57dc25a7d25217",
        "fastapi[standard]==0.124.4",
        "python-multipart==0.0.20",
        "huggingface_hub>=0.26.0",
        "setuptools==81.0.0",
    )
    .env(
        {
            # Persist Hugging Face hub cache on the Volume across cold starts
            "HF_HOME": HF_CACHE,
            "HUGGINGFACE_HUB_CACHE": f"{HF_CACHE}/hub",
            "TRANSFORMERS_CACHE": f"{HF_CACHE}/transformers",
        }
    )
)

app = modal.App(APP_NAME, image=image)


def _weights_ready(model_dir: str) -> bool:
    from pathlib import Path

    root = Path(model_dir)
    return all((root / name).exists() for name in WEIGHT_FILES)


def _download_weights(model_dir: str) -> None:
    """Download multilingual assets onto the Modal Volume (runs on Modal only)."""
    import logging
    from pathlib import Path

    from huggingface_hub import snapshot_download

    logger = logging.getLogger("chatterbox-mtl")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s weights into %s", REPO_ID, model_dir)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        revision="main",
        local_dir=model_dir,
        allow_patterns=list(WEIGHT_FILES),
    )
    if not _weights_ready(model_dir):
        missing = [n for n in WEIGHT_FILES if not (Path(model_dir) / n).exists()]
        raise FileNotFoundError(f"Weight download incomplete; missing: {missing}")
    logger.info("Weight download complete")


@app.cls(
    gpu="A10G",
    timeout=600,
    scaledown_window=60 * 5,  # idle containers exit after 5 minutes
    volumes={MODEL_MOUNT: model_volume, TRAINING_MOUNT: training_volume},
    secrets=[modal.Secret.from_name(AUTH_SECRET_NAME)],
)
@modal.concurrent(max_inputs=1)  # generate() mutates model.conds; keep serial
class MultilingualTTS:
    @modal.enter()
    def load_model(self) -> None:
        import logging
        import threading
        import time

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
        self.log = logging.getLogger("chatterbox-mtl")
        self.lock = threading.Lock()
        self.ready = False
        self.sample_rate = 24_000
        self.loaded_at: float | None = None
        self.adapter_wrappers = {}
        self.active_adapter_id = None

        t0 = time.perf_counter()
        if not _weights_ready(MODEL_DIR):
            self.log.info("Cache miss — fetching pretrained weights onto Volume")
            _download_weights(MODEL_DIR)
            model_volume.commit()
            self.log.info("Committed weights to Volume %s", MODEL_VOLUME_NAME)
        else:
            self.log.info("Cache hit — loading weights from %s", MODEL_DIR)

        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        self.model = ChatterboxMultilingualTTS.from_local(
            MODEL_DIR,
            device="cuda",
            t3_model=T3_MODEL,
        )
        self.sample_rate = int(self.model.sr)
        self.ready = True
        self.loaded_at = time.time()
        self.log.info(
            "Multilingual V3 ready in %.1fs (sr=%s)",
            time.perf_counter() - t0,
            self.sample_rate,
        )

    def _synthesize(
        self,
        *,
        text: str,
        language_id: str,
        reference_path: str,
        exaggeration: float,
        cfg_weight: float,
        temperature: float,
        repetition_penalty: float,
        min_p: float,
        top_p: float,
        adapter_id: str | None = None,
    ) -> bytes:
        import io
        import time

        import torchaudio as ta

        lang = language_id.lower().strip()
        if lang not in API_LANGUAGES:
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"This API accepts: {', '.join(sorted(API_LANGUAGES))}"
            )
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")

        self.log.info(
            "generate lang=%s chars=%d exaggeration=%.2f cfg=%.2f temp=%.2f",
            lang,
            len(text),
            exaggeration,
            cfg_weight,
            temperature,
        )
        t0 = time.perf_counter()
        with self.lock:
            self._select_adapter(adapter_id)
            wav = self.model.generate(
                text.strip(),
                language_id=lang,
                audio_prompt_path=reference_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )
        buf = io.BytesIO()
        ta.save(
            buf, wav.cpu(), self.sample_rate, format="wav", encoding="PCM_S", bits_per_sample=16
        )
        audio = buf.getvalue()
        self.log.info(
            "generate done in %.2fs bytes=%d",
            time.perf_counter() - t0,
            len(audio),
        )
        return audio

    def _select_adapter(self, adapter_id: str | None) -> None:
        """Switch the frozen base T3 between the base path and one saved LoRA."""
        import json
        import re
        from pathlib import Path

        from safetensors.torch import load_file

        if not adapter_id:
            for layer in self.adapter_wrappers.values():
                layer.enabled = False
            self.active_adapter_id = None
            return
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", adapter_id):
            raise ValueError("Invalid personalized voice id.")
        if adapter_id == self.active_adapter_id:
            for layer in self.adapter_wrappers.values():
                layer.enabled = True
            return

        training_volume.reload()
        voice_dir = Path(TRAINING_MOUNT) / "voices" / adapter_id
        config_path = voice_dir / "adapter_config.json"
        adapter_path = voice_dir / "adapter.safetensors"
        summary_path = voice_dir / "summary.json"
        if not (config_path.is_file() and adapter_path.is_file() and summary_path.is_file()):
            raise ValueError(f"Personalized voice '{adapter_id}' is not available.")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            config.get("base_revision") != MODEL_REVISION
            or config.get("checkpoint") != T3_FILENAME
            or sorted(config.get("target_modules", [])) != sorted(TARGET_MODULES)
        ):
            raise ValueError("This adapter was trained against an incompatible Chatterbox base model.")
        rank, alpha = int(config.get("rank", 0)), int(config.get("alpha", 0))
        if not 1 <= rank <= 32 or not 1 <= alpha <= 64:
            raise ValueError("The adapter has an invalid LoRA configuration.")

        state = load_file(str(adapter_path), device="cuda")
        self.adapter_wrappers = _load_inference_lora(self.model.t3, state, rank, alpha)
        self.active_adapter_id = adapter_id

    def _available_adapters(self) -> list[dict]:
        import json
        from pathlib import Path

        training_volume.reload()
        root = Path(TRAINING_MOUNT) / "voices"
        if not root.is_dir():
            return []
        result = []
        for voice_dir in root.iterdir():
            files = [voice_dir / name for name in (
                "adapter.safetensors", "adapter_config.json", "summary.json"
            )]
            if not all(path.is_file() for path in files):
                continue
            try:
                config = json.loads(files[1].read_text(encoding="utf-8"))
                summary = json.loads(files[2].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (
                config.get("base_revision") != MODEL_REVISION
                or config.get("checkpoint") != T3_FILENAME
                or sorted(config.get("target_modules", [])) != sorted(TARGET_MODULES)
            ):
                continue
            result.append({
                "id": voice_dir.name,
                "languages": config.get("languages", []),
                "training_minutes": summary.get("training_minutes"),
                "clips": summary.get("clips"),
                "best_validation_loss": summary.get("best_validation_loss"),
                "baseline_golden_loss": summary.get("baseline_golden_loss"),
                "final_golden_loss": summary.get("final_golden_loss"),
                "final_golden_speech_token_accuracy": summary.get("final_golden_speech_token_accuracy"),
            })
        return sorted(result, key=lambda voice: voice["id"].casefold())

    @modal.method()
    def generate(
        self,
        text: str,
        language_id: str,
        reference_audio: bytes,
        reference_filename: str = "reference.wav",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 1.0,
        adapter_id: str | None = None,
    ) -> bytes:
        import tempfile
        from pathlib import Path

        suffix = Path(reference_filename).suffix or ".wav"
        with tempfile.TemporaryDirectory() as tmp:
            reference_path = Path(tmp) / f"reference{suffix}"
            reference_path.write_bytes(reference_audio)
            return self._synthesize(
                text=text,
                language_id=language_id,
                reference_path=str(reference_path),
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                adapter_id=adapter_id,
            )

    @modal.asgi_app()
    def api(self):
        import os
        import secrets
        import tempfile
        from pathlib import Path

        from fastapi import (
            Depends,
            FastAPI,
            File,
            Form,
            HTTPException,
            UploadFile,
            status,
        )
        from fastapi.responses import JSONResponse, Response
        from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

        web = FastAPI(
            title="Chatterbox Multilingual TTS",
            version="0.1.0",
            description="Zero-shot EN/HI TTS with reference-audio voice cloning (Multilingual V3).",
        )
        bearer = HTTPBearer(auto_error=False)

        def require_auth(
            creds: HTTPAuthorizationCredentials | None = Depends(bearer),
        ) -> None:
            expected = os.environ.get("API_AUTH_TOKEN")
            if not expected:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="API_AUTH_TOKEN is not configured on the server",
                )
            if creds is None or creds.scheme.lower() != "bearer":
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Missing bearer token",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            if not secrets.compare_digest(creds.credentials, expected):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid bearer token",
                    headers={"WWW-Authenticate": "Bearer"},
                )

        @web.get("/health")
        def health():
            return {
                "status": "ok" if self.ready else "starting",
                "model": "ChatterboxMultilingualTTS",
                "t3_model": T3_MODEL,
                "t3_file": T3_FILENAME,
                "languages": API_LANGUAGES,
                "sample_rate": self.sample_rate,
                "gpu": "A10G",
                "ready": self.ready,
                "loaded_at": self.loaded_at,
            }

        @web.get("/v1/adapters", dependencies=[Depends(require_auth)])
        def adapters():
            return self._available_adapters()

        @web.post(
            "/v1/tts",
            responses={200: {"content": {"audio/wav": {}}}},
            dependencies=[Depends(require_auth)],
        )
        async def tts(
            text: str = Form(..., description="Text to synthesize"),
            language_id: str = Form(..., description="en or hi"),
            reference_audio: UploadFile = File(
                ..., description="Reference voice clip (~5–10s WAV recommended)"
            ),
            exaggeration: float = Form(0.5, ge=0.0, le=2.0),
            cfg_weight: float = Form(0.5, ge=0.0, le=1.0),
            temperature: float = Form(0.8, ge=0.05, le=2.0),
            repetition_penalty: float = Form(1.2, ge=1.0, le=2.0),
            min_p: float = Form(0.05, ge=0.0, le=1.0),
            top_p: float = Form(1.0, ge=0.0, le=1.0),
            adapter_id: str | None = Form(None, description="Optional trained voice adapter id"),
        ):
            try:
                max_reference_bytes = 15 * 1024 * 1024
                raw = await reference_audio.read(max_reference_bytes + 1)
                if not raw:
                    raise HTTPException(
                        status_code=400,
                        detail="reference_audio file is empty",
                    )
                if len(raw) > max_reference_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="reference_audio exceeds 15 MiB limit",
                    )

                suffix = Path(reference_audio.filename or "reference.wav").suffix or ".wav"
                with tempfile.TemporaryDirectory() as tmp:
                    reference_path = Path(tmp) / f"reference{suffix}"
                    reference_path.write_bytes(raw)
                    audio = self._synthesize(
                        text=text,
                        language_id=language_id,
                        reference_path=str(reference_path),
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        min_p=min_p,
                        top_p=top_p,
                        adapter_id=adapter_id,
                    )
                return Response(
                    content=audio,
                    media_type="audio/wav",
                    headers={
                        "Content-Disposition": 'attachment; filename="speech.wav"',
                        "X-Chatterbox-Language": language_id.lower(),
                        "X-Chatterbox-Model": T3_MODEL,
                    },
                )
            except HTTPException:
                raise
            except ValueError as exc:
                self.log.warning("client error: %s", exc)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                self.log.exception("TTS failed")
                raise HTTPException(
                    status_code=500,
                    detail=f"TTS generation failed: {exc}",
                ) from exc

        @web.exception_handler(Exception)
        async def unhandled(_request, exc: Exception):
            self.log.exception("Unhandled error: %s", exc)
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error"},
            )

        return web


@app.local_entrypoint()
def main(
    text: str = "Hello from Chatterbox multilingual running on Modal.",
    language_id: str = "en",
    reference_url: str = (
        "https://modal-cdn.com/blog/audio/chatterbox-tts-voices.zip"
    ),
    output_path: str = "modal_service/outputs/smoke_en.wav",
):
    """
    Remote smoke test (no local GPU / weights).

    Downloads a small public reference clip inside this local process (audio only),
    then runs generation on Modal GPU.
    """
    import io
    import pathlib
    import urllib.request
    import zipfile

    print("Fetching small public reference WAV (not model weights)...")
    with urllib.request.urlopen(reference_url, timeout=120) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    candidates = [
        n for n in archive.namelist() if n.lower().endswith(".wav")
    ]
    if not candidates:
        raise RuntimeError("No WAV found in reference archive")
    # Prefer Lucy.wav when present (same sample as Modal's official example)
    chosen = next((n for n in candidates if n.endswith("Lucy.wav")), candidates[0])
    ref_bytes = archive.read(chosen)
    print(f"Using reference: {chosen} ({len(ref_bytes)} bytes)")

    service = MultilingualTTS()
    print(f"Calling Modal GPU generate language_id={language_id!r}...")
    audio = service.generate.remote(
        text=text,
        language_id=language_id,
        reference_audio=ref_bytes,
        reference_filename=pathlib.Path(chosen).name,
    )

    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(audio)
    print(f"Wrote {out.resolve()} ({len(audio)} bytes)")
