from contextlib import asynccontextmanager, closing
from pathlib import Path
import os
import secrets
import sqlite3
import uuid

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles


PUBLIC = Path(__file__).with_name("public")
DB = Path(os.getenv("STUDIO_DB_PATH", Path(__file__).with_name("data") / "voices.sqlite3"))
MAX_CLIP_BYTES = 15 * 1024 * 1024
MAX_TRAINING_UPLOAD_BYTES = 256 * 1024 * 1024
MODAL_URL = os.getenv("CHATTERBOX_API_URL", "").rstrip("/")
TRAINING_URL = os.getenv("CHATTERBOX_TRAINING_API_URL", "").rstrip("/")
MODAL_TOKEN = os.getenv("API_AUTH_TOKEN", "")
PASSWORD = os.getenv("STUDIO_PASSWORD", "")
AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
}
basic = HTTPBasic(auto_error=False)


def database():
    connection = sqlite3.connect(DB)
    connection.row_factory = sqlite3.Row
    return connection


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("RAILWAY_ENVIRONMENT") and not PASSWORD:
        raise RuntimeError("Set STUDIO_PASSWORD before hosting the studio.")
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(database()) as connection, connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS voices (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, filename TEXT NOT NULL,
            audio BLOB NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
    async with httpx.AsyncClient(timeout=httpx.Timeout(200, connect=10)) as client:
        app.state.modal = client
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/assets", StaticFiles(directory=PUBLIC), name="assets")


def require_access(credentials: HTTPBasicCredentials | None = Depends(basic)):
    if not PASSWORD:
        return
    if credentials and credentials.username == "studio" and secrets.compare_digest(
        credentials.password.encode(), PASSWORD.encode()
    ):
        return
    raise HTTPException(401, "Studio sign-in required.", {"WWW-Authenticate": 'Basic realm="Chatter Box Studio"'})


def require_studio_request(request: Request, _access=Depends(require_access)):
    if request.headers.get("x-studio-request") != "1":
        raise HTTPException(403, "Send this request from the studio.")


def voice_audio(voice_id: str):
    with closing(database()) as connection:
        voice = connection.execute("SELECT filename, audio FROM voices WHERE id = ?", (voice_id,)).fetchone()
    if voice is None:
        raise HTTPException(404, "This voice no longer exists.")
    return voice


async def training_request(request: Request, method: str, path: str, **kwargs):
    if not TRAINING_URL or not MODAL_TOKEN:
        raise HTTPException(503, "Personalized training requires CHATTERBOX_TRAINING_API_URL and API_AUTH_TOKEN.")
    try:
        url = f"{TRAINING_URL}{path}"
        headers = {"Authorization": f"Bearer {MODAL_TOKEN}"}
        if "files" in kwargs:
            with httpx.Client() as encoder:
                encoded = encoder.build_request(
                    method,
                    url,
                    headers=headers,
                    data=kwargs.pop("data", None),
                    files=kwargs.pop("files"),
                )
                multipart_body = encoded.read()
            headers["Content-Type"] = encoded.headers["Content-Type"]
            kwargs["content"] = multipart_body
        result = await request.app.state.modal.request(
            method,
            url,
            headers=headers,
            timeout=60 * 30,
            **kwargs,
        )
    except httpx.TimeoutException as error:
        raise HTTPException(504, "The training service took too long to respond. Check job status and try again.") from error
    except httpx.RequestError as error:
        raise HTTPException(502, "Could not reach the training service. Try again shortly.") from error
    if result.is_error:
        try:
            detail = result.json().get("detail", "")
        except ValueError:
            detail = ""
        raise HTTPException(result.status_code, detail or "The training service rejected the request.")
    return result


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", dependencies=[Depends(require_access)])
def studio():
    return FileResponse(PUBLIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/voices", dependencies=[Depends(require_access)])
def list_voices(response: Response):
    response.headers["Cache-Control"] = "no-store"
    with closing(database()) as connection:
        rows = connection.execute("SELECT id, name, filename FROM voices ORDER BY created_at DESC, rowid DESC")
        return [dict(row) for row in rows]


@app.post("/api/voices", status_code=201, dependencies=[Depends(require_studio_request)])
def add_voice(name: str = Form(max_length=80), clip: UploadFile = File()):
    name = name.strip()
    if not name:
        raise HTTPException(422, "Give the voice a name.")
    filename = Path((clip.filename or "").replace("\\", "/")).name
    extension = Path(filename).suffix.lower()
    audio = clip.file.read(MAX_CLIP_BYTES + 1)
    if len(audio) > MAX_CLIP_BYTES:
        raise HTTPException(413, "Choose a clip under 15 MB.")
    valid_audio = (
        extension == ".wav" and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
        or extension == ".flac" and audio.startswith(b"fLaC")
        or extension == ".mp3" and (audio.startswith(b"ID3") or len(audio) > 2 and audio[0] == 255 and audio[1] & 224 == 224)
        or extension == ".m4a" and len(audio) >= 8 and audio[4:8] == b"ftyp"
        or extension == ".ogg" and audio.startswith(b"OggS")
    )
    if not valid_audio:
        raise HTTPException(422, "Choose a valid WAV, MP3, FLAC, M4A, or OGG recording.")
    voice_id = uuid.uuid4().hex
    with closing(database()) as connection, connection:
        connection.execute("INSERT INTO voices (id, name, filename, audio) VALUES (?, ?, ?, ?)", (voice_id, name, filename, audio))
    return {"id": voice_id, "name": name, "filename": filename}


@app.get("/api/voices/{voice_id}/audio", dependencies=[Depends(require_access)])
def preview_voice(voice_id: str):
    voice = voice_audio(voice_id)
    return Response(voice["audio"], media_type=AUDIO_TYPES[Path(voice['filename']).suffix.lower()], headers={"Cache-Control": "no-store"})


@app.delete("/api/voices/{voice_id}", status_code=204, dependencies=[Depends(require_studio_request)])
def delete_voice(voice_id: str):
    with closing(database()) as connection, connection:
        if not connection.execute("DELETE FROM voices WHERE id = ?", (voice_id,)).rowcount:
            raise HTTPException(404, "This voice no longer exists.")


@app.post("/api/generate", dependencies=[Depends(require_studio_request)])
async def generate(
    request: Request, voice_id: str = Form(), text: str = Form(max_length=500),
    language_id: str = Form(pattern="^(en|hi)$"), exaggeration: float = Form(0.5, ge=0, le=2),
    adapter_id: str | None = Form(None),
):
    if not text.strip():
        raise HTTPException(422, "Enter some text to generate speech.")
    if not MODAL_URL or not MODAL_TOKEN:
        raise HTTPException(503, "The studio is missing its Modal connection settings.")
    voice = voice_audio(voice_id)
    filename = voice["filename"]
    url = f"{MODAL_URL}/v1/tts"
    with httpx.Client() as encoder:
        encoded = encoder.build_request(
            "POST",
            url,
            headers={"Authorization": f"Bearer {MODAL_TOKEN}"},
            files={"reference_audio": (filename, voice["audio"], AUDIO_TYPES[Path(filename).suffix.lower()])},
            data={
                "text": text.strip(), "language_id": language_id,
                "exaggeration": str(exaggeration), "adapter_id": adapter_id or "",
            },
        )
        multipart_body = encoded.read()
    try:
        result = await request.app.state.modal.post(
            url,
            headers={
                "Authorization": f"Bearer {MODAL_TOKEN}",
                "Content-Type": encoded.headers["Content-Type"],
            },
            content=multipart_body,
        )
    except httpx.TimeoutException as error:
        raise HTTPException(504, "Generation timed out. Try again or use shorter text.") from error
    except httpx.RequestError as error:
        raise HTTPException(502, "Could not reach the voice service. Try again shortly.") from error
    if result.status_code != 200 or result.content[:4] != b"RIFF" or result.content[8:12] != b"WAVE":
        raise HTTPException(502, "The voice service couldn't generate audio. Try a clear WAV reference clip.")
    return Response(result.content, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.get("/api/adapters", dependencies=[Depends(require_access)])
async def list_adapters(request: Request):
    if not MODAL_URL or not MODAL_TOKEN:
        return []
    try:
        result = await request.app.state.modal.get(
            f"{MODAL_URL}/v1/adapters",
            headers={"Authorization": f"Bearer {MODAL_TOKEN}"},
            timeout=60,
        )
    except httpx.RequestError as error:
        raise HTTPException(502, "Could not load trained voices from the voice service.") from error
    if result.status_code != 200:
        raise HTTPException(502, "Could not load trained voices from the voice service.")
    return result.json()


@app.post("/api/training/preparations", dependencies=[Depends(require_studio_request)])
async def prepare_recordings(
    request: Request,
    languages: list[str] = Form(),
    recordings: list[UploadFile] = File(),
):
    if not recordings or len(recordings) != len(languages):
        raise HTTPException(422, "Choose a language for each recording.")
    total = 0
    files = []
    for upload, language_id in zip(recordings, languages):
        extension = Path(upload.filename or "").suffix.lower()
        if language_id not in {"en", "hi"} or extension not in {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}:
            raise HTTPException(422, "Use WAV, MP3, FLAC, M4A, or OGG files tagged en or hi.")
        content = await upload.read(MAX_TRAINING_UPLOAD_BYTES + 1)
        total += len(content)
        if not content or len(content) > MAX_TRAINING_UPLOAD_BYTES or total > MAX_TRAINING_UPLOAD_BYTES:
            raise HTTPException(413, "The combined recording upload limit is 256 MiB.")
        files.append(("recordings", (Path(upload.filename or "recording").name, content, upload.content_type or "application/octet-stream")))
    files.extend(("languages", (None, language_id)) for language_id in languages)
    result = await training_request(request, "POST", "/v1/training/preparations", files=files)
    return result.json()


@app.get("/api/training/recordings", dependencies=[Depends(require_access)])
async def get_training_recordings(request: Request):
    result = await training_request(request, "GET", "/v1/training/recordings")
    return result.json()


@app.delete("/api/training/recordings/{recording_id}", dependencies=[Depends(require_studio_request)])
async def remove_training_recording(recording_id: str, request: Request):
    result = await training_request(request, "DELETE", f"/v1/training/recordings/{recording_id}")
    return result.json()


@app.get("/api/training/jobs", dependencies=[Depends(require_access)])
async def get_training_jobs(request: Request):
    result = await training_request(request, "GET", "/v1/training/jobs")
    return result.json()


@app.get("/api/training/jobs/{job_id}", dependencies=[Depends(require_access)])
async def get_training_job(job_id: str, request: Request):
    result = await training_request(request, "GET", f"/v1/training/jobs/{job_id}")
    return result.json()


@app.get("/api/training/voices/{voice_id}/artifacts/{name}", dependencies=[Depends(require_access)])
async def get_training_artifact(voice_id: str, name: str, request: Request):
    result = await training_request(request, "GET", f"/v1/training/voices/{voice_id}/artifacts/{name}")
    media_type = "application/json" if name.endswith(".json") else "application/octet-stream"
    return Response(result.content, media_type=media_type, headers={"Cache-Control": "no-store"})


@app.get("/api/training/datasets/{dataset_id}", dependencies=[Depends(require_access)])
async def get_training_dataset(dataset_id: str, request: Request):
    result = await training_request(request, "GET", f"/v1/training/datasets/{dataset_id}")
    return result.json()


@app.get("/api/training/datasets/{dataset_id}/clips/{clip_id}/audio", dependencies=[Depends(require_access)])
async def get_training_clip(dataset_id: str, clip_id: str, request: Request):
    result = await training_request(
        request, "GET", f"/v1/training/datasets/{dataset_id}/clips/{clip_id}/audio"
    )
    return Response(result.content, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.patch("/api/training/datasets/{dataset_id}", dependencies=[Depends(require_studio_request)])
async def update_training_dataset(dataset_id: str, request: Request):
    payload = await request.json()
    result = await training_request(request, "PATCH", f"/v1/training/datasets/{dataset_id}", json=payload)
    return result.json()


@app.post("/api/training/jobs", dependencies=[Depends(require_studio_request)])
async def start_training(
    request: Request,
    dataset_id: str = Form(),
    voice_id: str = Form(),
    epochs: int = Form(5, ge=1, le=20),
    reference: UploadFile = File(),
):
    extension = Path(reference.filename or "").suffix.lower()
    if extension not in {".wav", ".mp3", ".flac", ".m4a"}:
        raise HTTPException(422, "Choose a WAV, MP3, FLAC, or M4A reference clip.")
    content = await reference.read(15 * 1024 * 1024 + 1)
    if not content or len(content) > 15 * 1024 * 1024:
        raise HTTPException(413, "Reference clip must be smaller than 15 MiB.")
    files = {"reference": (Path(reference.filename or "reference.wav").name, content, reference.content_type or "application/octet-stream")}
    data = {"dataset_id": dataset_id, "voice_id": voice_id, "epochs": str(epochs)}
    result = await training_request(request, "POST", "/v1/training/jobs", files=files, data=data)
    return result.json()
