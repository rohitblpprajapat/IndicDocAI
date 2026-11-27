"""Integration tests for FastAPI endpoints, SQLite persistence, and human review."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from indicdocai.api.main import app
from indicdocai.config import get_settings
from indicdocai.db.session import configure_database


def _make_png_bytes() -> bytes:
    img = np.full((800, 600, 3), 255, dtype=np.uint8)
    cv2.putText(img, "TAX INVOICE", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 2)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def test_api_upload_get_page_and_review_flow(tmp_path: Path, monkeypatch: object) -> None:
    db_path = tmp_path / "test_indicdocai.db"
    configure_database(f"sqlite:///{db_path.as_posix()}")

    settings = get_settings()
    monkeypatch_upload = tmp_path / "uploads"
    settings.upload_dir = monkeypatch_upload
    del monkeypatch

    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    upload = client.post(
        "/api/v1/documents",
        files={"file": ("invoice.png", _make_png_bytes(), "image/png")},
        data={"engine_key": "mock", "async_mode": "false"},
    )
    assert upload.status_code == 200
    created = upload.json()
    doc_id = created["document_id"]
    assert created["status"] == "completed"
    assert created["result"]["extracted"]["invoice_number"] is None

    listing = client.get("/api/v1/documents")
    assert listing.status_code == 200
    assert any(item["document_id"] == doc_id for item in listing.json())

    page_res = client.get(f"/api/v1/documents/{doc_id}/page/0")
    assert page_res.status_code == 200
    assert page_res.headers["content-type"] == "image/png"

    extracted = created["result"]["extracted"]
    extracted["invoice_number"] = "INV-REVIEWED-001"
    review = client.patch(
        f"/api/v1/documents/{doc_id}/review",
        json={
            "decision": "approved",
            "extracted": extracted,
            "review_notes": "Verified manually",
            "reviewer": "qa-user",
        },
    )
    assert review.status_code == 200
    reviewed = review.json()
    assert reviewed["status"] == "approved"
    assert reviewed["result"]["needs_review"] is False
    assert reviewed["result"]["extracted"]["invoice_number"] == "INV-REVIEWED-001"

    batch = client.post(
        "/api/v1/documents/batch",
        files=[
            ("files", ("doc1.png", _make_png_bytes(), "image/png")),
            ("files", ("doc2.png", _make_png_bytes(), "image/png")),
        ],
        data={"engine_key": "mock", "async_mode": "false"},
    )
    assert batch.status_code == 200
    assert len(batch.json()) == 2
