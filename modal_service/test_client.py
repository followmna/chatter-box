"""
HTTP smoke test for the deployed Chatterbox Multilingual Modal API.

The only local dependency is requests. This client does not install PyTorch
or download Chatterbox model weights.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import wave
import zipfile
from pathlib import Path


DEFAULT_REF_ZIP = "https://modal-cdn.com/blog/audio/chatterbox-tts-voices.zip"


def fetch_reference_wav(url: str = DEFAULT_REF_ZIP) -> tuple[bytes, str]:
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    archive = zipfile.ZipFile(io.BytesIO(data))
    wavs = [n for n in archive.namelist() if n.lower().endswith(".wav")]
    if not wavs:
        raise RuntimeError("No WAV files in reference archive")
    name = next((n for n in wavs if n.endswith("Lucy.wav")), wavs[0])
    return archive.read(name), Path(name).name


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Chatterbox Modal TTS API")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("CHATTERBOX_API_URL", ""),
        help="ASGI base URL from `modal deploy` (…-api.modal.run)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("API_AUTH_TOKEN", ""),
        help="Bearer token (same value as Modal secret API_AUTH_TOKEN)",
    )
    parser.add_argument("--language", default="en", choices=["en", "hi"])
    parser.add_argument(
        "--text",
        default="",
        help="Override synthesis text",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional local reference WAV (otherwise downloads a small public sample)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("modal_service/outputs/api_test.wav"),
    )
    parser.add_argument("--exaggeration", type=float, default=0.5)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if not args.base_url:
        print(
            "ERROR: pass --base-url or set CHATTERBOX_API_URL "
            "(from `modal deploy modal_service/app.py` output).",
            file=sys.stderr,
        )
        return 2
    if not args.token:
        print(
            "ERROR: pass --token or set API_AUTH_TOKEN.",
            file=sys.stderr,
        )
        return 2

    try:
        import requests
    except ImportError:
        print(
            "Install the lightweight HTTP client: py -m pip install requests",
            file=sys.stderr,
        )
        return 2

    base = args.base_url.rstrip("/")

    print(f"GET {base}/health")
    health = requests.get(f"{base}/health", timeout=600)
    print(f"  status={health.status_code} body={health.text[:500]}")
    health.raise_for_status()
    metadata = health.json()
    if (
        metadata.get("ready") is not True
        or metadata.get("t3_model") != "v3"
        or args.language not in metadata.get("languages", {})
    ):
        print("ERROR: health check did not report a ready V3 model for this language.", file=sys.stderr)
        return 1

    if args.reference:
        ref_bytes = args.reference.read_bytes()
        ref_name = args.reference.name
        print(f"Using local reference {args.reference} ({len(ref_bytes)} bytes)")
    else:
        print("Downloading small public reference WAV (not model weights)...")
        ref_bytes, ref_name = fetch_reference_wav()
        print(f"Using {ref_name} ({len(ref_bytes)} bytes)")

    defaults = {
        "en": "Hello from Chatterbox multilingual running on Modal.",
        "hi": "नमस्ते, यह चैटरबॉक्स बहुभाषी मॉडल से उत्पन्न आवाज़ है।",
    }
    text = args.text or defaults[args.language]

    print(f"POST {base}/v1/tts language={args.language}")
    files = {
        "reference_audio": (ref_name, ref_bytes, "audio/wav"),
    }
    data = {
        "text": text,
        "language_id": args.language,
        "exaggeration": str(args.exaggeration),
        "cfg_weight": str(args.cfg_weight),
        "temperature": str(args.temperature),
        "repetition_penalty": "1.2",
        "min_p": "0.05",
        "top_p": "1.0",
    }
    headers = {"Authorization": f"Bearer {args.token}"}

    resp = requests.post(
        f"{base}/v1/tts",
        headers=headers,
        data=data,
        files=files,
        timeout=600,
    )
    print(f"  status={resp.status_code} content-type={resp.headers.get('content-type')}")
    if resp.status_code != 200:
        print(resp.text[:1000], file=sys.stderr)
        return 1

    try:
        with wave.open(io.BytesIO(resp.content), "rb") as wav:
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
            expected_bytes = frames * wav.getnchannels() * wav.getsampwidth()
            if not frames or len(wav.readframes(frames)) != expected_bytes:
                raise ValueError("WAV has missing or incomplete audio frames")
            if sample_rate != metadata.get("sample_rate"):
                raise ValueError(f"Unexpected WAV sample rate: {sample_rate} Hz")
    except (EOFError, ValueError, wave.Error) as exc:
        print(f"ERROR: invalid WAV response: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(resp.content)
    print(f"Wrote {args.output.resolve()} ({frames / sample_rate:.2f} s, {sample_rate} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
