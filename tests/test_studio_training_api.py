import httpx
from fastapi.testclient import TestClient

from studio import app as studio_module


def test_studio_serves_recording_guide_and_blind_review_assets():
    with TestClient(studio_module.app) as client:
        page = client.get("/")
        script = client.get("/assets/studio.js")
        css = client.get("/assets/studio.css")
    assert page.status_code == script.status_code == css.status_code == 200
    assert "Open Muhammad’s recording plan" in page.text
    assert "blind-review-form" in page.text
    assert "randomizes" in script.text or "baseFirst" in script.text
    assert ".blind-review" in css.text


def test_studio_upload_proxy_and_adapter_generation(tmp_path, monkeypatch):
    forwarded = []

    def handler(request):
        forwarded.append(request)
        assert request.headers["authorization"] == "Bearer test-token"
        if request.url.path == "/v1/training/preparations":
            return httpx.Response(200, json={"id": "0123456789abcdef", "status": "queued"})
        if request.url.path == "/v1/tts":
            return httpx.Response(200, content=b"RIFF\x04\x00\x00\x00WAVE")
        return httpx.Response(200, json=[])

    monkeypatch.setattr(studio_module, "DB", tmp_path / "studio.sqlite3")
    monkeypatch.setattr(studio_module, "MODAL_URL", "https://inference.example")
    monkeypatch.setattr(studio_module, "TRAINING_URL", "https://training.example")
    monkeypatch.setattr(studio_module, "MODAL_TOKEN", "test-token")
    with TestClient(studio_module.app) as client:
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        studio_module.app.state.modal = mock_client
        prepared = client.post(
            "/api/training/preparations",
            headers={"X-Studio-Request": "1"},
            data={"languages": "en"},
            files={"recordings": ("session.wav", b"recording-bytes", "audio/wav")},
        )
        assert prepared.status_code == 200
        assert prepared.json()["status"] == "queued"
        assert forwarded[-1].url.path == "/v1/training/preparations"
        assert b"recording-bytes" in forwarded[-1].content

        saved = client.post(
            "/api/voices",
            headers={"X-Studio-Request": "1"},
            data={"name": "Test voice"},
            files={"clip": ("reference.wav", b"RIFF\x04\x00\x00\x00WAVE", "audio/wav")},
        )
        assert saved.status_code == 201
        generated = client.post(
            "/api/generate",
            headers={"X-Studio-Request": "1"},
            data={
                "voice_id": saved.json()["id"],
                "text": "Test this voice.",
                "language_id": "en",
                "exaggeration": "0.5",
                "adapter_id": "trained-voice",
            },
        )
        assert generated.status_code == 200
        assert generated.content.startswith(b"RIFF")
        assert forwarded[-1].url.path == "/v1/tts"
        assert b"trained-voice" in forwarded[-1].content
        assert b"reference.wav" in forwarded[-1].content
        client.close()
