"""Smoke tests for the FastAPI service."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bonafide.service import app as service_app
from bonafide.service.app import app
from textkit import word_calibration, word_profile

client = TestClient(app)

LONG_TEXT = (
    "The quick brown fox jumps over the lazy dog while the old stone bridge "
    "quietly watches the river drift past the mossy banks below."
)


def test_healthz() -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_signals_lists_the_text_detectors_of_the_active_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The suite runs with no text profile: no text detector is listed.
    assert not any(s["id"] == "binoculars" for s in client.get("/signals").json())
    path = tmp_path / "profile.json"
    word_profile().save(path)
    monkeypatch.setenv("BONAFIDE_TEXT_PROFILE", str(path))
    listed = {s["id"]: s for s in client.get("/signals").json()}
    for detector in ("binoculars", "fast-detectgpt"):
        assert listed[detector]["tier"] == "weak"
        assert listed[detector]["modalities"] == ["text"]
        assert listed[detector]["version"].startswith(f"{detector}-v1+words@")


def test_calibration_reports_what_each_kind_of_input_is_judged_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = client.get("/calibration").json()
    assert body["text"]["fitted"] is False and body["text"]["coverage"] is None
    assert body["image"]["fitted"] is False
    profile = tmp_path / "profile.json"
    word_profile().save(profile)
    calibration = tmp_path / "calibration.json"
    word_calibration().save(calibration)
    monkeypatch.setenv("BONAFIDE_TEXT_PROFILE", str(profile))
    monkeypatch.setenv("BONAFIDE_CALIBRATION", str(calibration))
    body = client.get("/calibration").json()
    assert body["text"]["fitted"] is True
    assert body["text"]["coverage"] == pytest.approx(0.9)
    assert body["text"]["prior_ai"] == 0.5
    assert body["text"]["engine"].endswith(f"+cal-{word_calibration().version}")
    assert body["image"]["fitted"] is False  # a text calibration is never offered to images


def test_a_calibration_that_does_not_fit_is_a_server_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Fitted on the word profile's detectors, named while none are running.
    calibration = tmp_path / "calibration.json"
    word_calibration().save(calibration)
    monkeypatch.setenv("BONAFIDE_CALIBRATION", str(calibration))
    assert client.get("/calibration").status_code == 500
    r = client.post("/detect", data={"text": LONG_TEXT})
    assert r.status_code == 500
    assert "does not fit" in r.json()["detail"]


def test_detect_text_form_returns_a_verdict() -> None:
    r = client.post("/detect", data={"text": LONG_TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"ai", "human", "abstain"}
    assert 0.0 <= body["p_ai"] <= 1.0
    assert isinstance(body["evidence"], list)


def test_detect_without_input_is_rejected() -> None:
    r = client.post("/detect", data={})
    assert r.status_code == 422


def test_oversized_upload_is_rejected_with_413(monkeypatch: pytest.MonkeyPatch) -> None:
    # An unbounded read() of an attacker-sized upload would exhaust memory.
    monkeypatch.setattr(service_app, "MAX_UPLOAD_BYTES", 32)
    r = client.post("/detect", files={"file": ("big.png", b"x" * 64, "image/png")})
    assert r.status_code == 413
    assert "upload limit" in r.json()["detail"]


def test_upload_within_the_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_app, "MAX_UPLOAD_BYTES", 1024)
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    r = client.post("/detect", files={"file": ("small.png", png, "image/png")})
    assert r.status_code == 200
    assert r.json()["modality"] == "image"
