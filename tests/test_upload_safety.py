"""Upload safety, failure handling, review guard and duplicate tests for the API."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.exc import IntegrityError

from indicdocai.api import main as api_main
from indicdocai.api.main import app, sanitize_filename
from indicdocai.config import get_settings
from indicdocai.db import session as db_session
from indicdocai.db.models import DocumentRecord
from indicdocai.db.session import DatabaseDuplicateChecker, configure_database


def _png() -> bytes:
    buf = BytesIO()
    Image.fromarray(np.full((200, 200, 3), 255, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    configure_database(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")
    get_settings().upload_dir = tmp_path / "uploads"
    return TestClient(app)


def _upload(client: TestClient, name: str, data: bytes, **form: str):  # type: ignore[no-untyped-def]
    return client.post(
        "/api/v1/documents",
        files={"file": (name, data, "application/octet-stream")},
        data={"engine_key": "mock", "async_mode": "false", **form},
    )


def test_sanitize_filename() -> None:
    assert sanitize_filename("../../etc/passwd.png") == "passwd.png"
    assert sanitize_filename("..\\..\\win.png") == "win.png"
    assert sanitize_filename("in v@ice#1.png") == "invice1.png"
    assert sanitize_filename("") == "upload"
    assert sanitize_filename("..") == "upload"


def test_path_traversal_filename_stays_in_doc_dir(client: TestClient, tmp_path: Path) -> None:
    res = _upload(client, "../../evil.png", _png())
    assert res.status_code == 200
    doc_id = res.json()["document_id"]
    assert (tmp_path / "uploads" / doc_id / "evil.png").exists()
    assert not (tmp_path / "evil.png").exists()


def test_oversize_upload_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INDICDOCAI_MAX_UPLOAD_MB", "1")
    data = _png() + b"\x00" * (1024 * 1024 + 10)
    assert _upload(client, "big.png", data).status_code == 413


def test_wrong_magic_bytes_rejected(client: TestClient) -> None:
    assert _upload(client, "fake.png", b"%PDF-1.4 not a png").status_code == 415
    assert _upload(client, "script.exe", b"MZ\x90\x00").status_code == 415


def test_bad_engine_key_rejected(client: TestClient) -> None:
    assert _upload(client, "a.png", _png(), engine_key="nope").status_code == 422


def test_sync_failure_marks_failed(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("pipeline exploded")

    monkeypatch.setattr(api_main, "_run_sync_pipeline", boom)
    res = _upload(client, "a.png", _png())
    assert res.status_code == 500
    assert "pipeline exploded" in res.json()["detail"]
    listing = client.get("/api/v1/documents", params={"status": "failed"}).json()
    assert len(listing) == 1
    assert listing[0]["error_message"] == "pipeline exploded"
    assert listing[0]["created_at"]
    detail = client.get(f"/api/v1/documents/{listing[0]['document_id']}").json()
    assert detail["status"] == "failed"
    assert detail["error_message"] == "pipeline exploded"


def test_review_non_completed_conflict(client: TestClient) -> None:
    with db_session.SessionLocal() as s:
        s.add(DocumentRecord(id="q1", source_filename="a.png", status="queued"))
        s.commit()
    res = client.patch("/api/v1/documents/q1/review", json={"decision": "approved"})
    assert res.status_code == 409


def test_malformed_result_json_returns_500(client: TestClient) -> None:
    with db_session.SessionLocal() as s:
        s.add(DocumentRecord(id="m1", source_filename="a.png", result_json="{bad"))
        s.commit()
    res = client.get("/api/v1/documents/m1")
    assert res.status_code == 500
    assert "malformed" in res.json()["detail"]


def test_list_limit_bounds(client: TestClient) -> None:
    assert client.get("/api/v1/documents", params={"limit": 0}).status_code == 422
    assert client.get("/api/v1/documents", params={"limit": 201}).status_code == 422
    assert client.get("/api/v1/documents", params={"limit": 5, "offset": 2}).status_code == 200


def test_batch_per_file_results(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    res = client.post(
        "/api/v1/documents/batch",
        files=[
            ("files", ("ok.png", _png(), "image/png")),
            ("files", ("bad.png", b"not an image", "image/png")),
        ],
        data={"engine_key": "mock", "async_mode": "false"},
    )
    assert res.status_code == 200
    items = res.json()
    assert [i["ok"] for i in items] == [True, False]
    assert items[1]["status_code"] == 415
    monkeypatch.setenv("INDICDOCAI_MAX_BATCH_FILES", "1")
    res = client.post(
        "/api/v1/documents/batch",
        files=[
            ("files", ("a.png", _png(), "image/png")),
            ("files", ("b.png", _png(), "image/png")),
        ],
        data={"engine_key": "mock"},
    )
    assert res.status_code == 413


def test_duplicate_detection(client: TestClient) -> None:
    del client
    with db_session.SessionLocal() as s:
        s.add(
            DocumentRecord(
                id="d1",
                source_filename="a.png",
                supplier_gstin="27AAPFU0939F1ZV",
                invoice_number="INV-1",
            )
        )
        s.commit()
        checker = DatabaseDuplicateChecker(s)
        assert checker.is_duplicate(" 27aapfu0939f1zv ", " INV-1 ")
        assert not checker.is_duplicate("27AAPFU0939F1ZV", "INV-1", document_id="d1")
        s.add(
            DocumentRecord(
                id="d2",
                source_filename="b.png",
                supplier_gstin="27AAPFU0939F1ZV",
                invoice_number="INV-1",
            )
        )
        with pytest.raises(IntegrityError):
            s.commit()
