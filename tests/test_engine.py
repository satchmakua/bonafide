"""End-to-end engine tests: ingest -> route -> signals -> fuse, and choosing the calibration."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from bonafide import CalibrationArtifact, detect, detect_bytes, detect_text
from bonafide.calibration import PlattCalibrator, SplitConformalGate, default_artifact
from bonafide.engine import (
    CalibrationMismatchError,
    calibration_for,
    calibration_mismatch,
    engine_version,
)
from bonafide.signals.base import SignalRegistry
from bonafide.types import Modality
from textkit import essay, word_calibration, word_registry

PLAIN_TEXT = (
    "The quick brown fox jumps over the lazy dog while the old stone bridge "
    "quietly watches the river drift past the mossy banks below."
)


def test_text_is_judged_by_the_text_detectors() -> None:
    v = detect_text(essay(random.Random(1), 1, 100), registry=word_registry())
    assert v.modality == Modality.TEXT
    assert {e.signal_id for e in v.evidence} == {"binoculars", "fast-detectgpt"}
    assert all(e.applicable for e in v.evidence)
    assert v.decision in {"ai", "human", "abstain"}
    assert v.ci[0] <= v.p_ai <= v.ci[1]


def test_with_no_text_detector_text_abstains_at_the_prior() -> None:
    # The suite runs with no text profile, so no signal can read plain text.
    v = detect_text(PLAIN_TEXT, prior_ai=0.3)
    assert v.decision == "abstain"
    assert v.p_ai == 0.3
    assert v.conflicts == ("no applicable signals",)


def test_text_the_detectors_decline_abstains_and_says_why() -> None:
    v = detect_text(essay(random.Random(5), 1, 20), registry=word_registry())
    assert v.decision == "abstain"
    assert all(not e.applicable and "too short" in e.detail["note"] for e in v.evidence)


def test_image_bytes_route_to_image_with_no_applicable_text_signals() -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    v = detect_bytes(png, path="sample.png", registry=word_registry())
    assert v.modality == Modality.IMAGE
    assert v.decision == "abstain"
    assert v.evidence == ()


def test_detect_reads_a_file_when_the_source_is_one(tmp_path: Path) -> None:
    text = essay(random.Random(2), 0, 100)
    path = tmp_path / "essay.txt"
    path.write_text(text, encoding="utf-8")
    from_file = detect(path, registry=word_registry())
    from_text = detect(text, registry=word_registry())
    assert from_file.p_ai == from_text.p_ai


def test_verdict_carries_a_reproducible_engine_version() -> None:
    v = detect_text(PLAIN_TEXT)
    assert v.engine_version.startswith("bonafide/")
    assert "+fuse-logodds-v1+" in v.engine_version
    assert v.engine_version == engine_version(default_artifact())
    fitted = word_calibration()
    v = detect_text(PLAIN_TEXT, registry=word_registry(), calibration=fitted)
    assert v.engine_version.endswith(f"+cal-{fitted.version}")


def test_a_fitted_calibration_gives_calibrated_verdicts() -> None:
    fitted = word_calibration()
    rng = random.Random(3)
    ai = [detect_text(essay(rng, 1, 100), registry=word_registry(), calibration=fitted)]
    human = [detect_text(essay(rng, 0, 100), registry=word_registry(), calibration=fitted)]
    for _ in range(20):
        ai.append(detect_text(essay(rng, 1, 100), registry=word_registry(), calibration=fitted))
        human.append(detect_text(essay(rng, 0, 100), registry=word_registry(), calibration=fitted))
    assert sum(v.p_ai for v in ai) / len(ai) > 0.7
    assert sum(v.p_ai for v in human) / len(human) < 0.3
    # The coverage reported is what the fitted gate guarantees: 90% at its 10% error rate.
    assert all(v.coverage == pytest.approx(0.9) for v in ai + human)


def test_the_calibration_is_chosen_explicit_then_environment_then_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    registry = word_registry()
    fitted = word_calibration()
    # Nothing chosen and nothing bundled that fits these detectors: the uncalibrated fallback.
    assert calibration_for(Modality.TEXT, registry).version == default_artifact().version
    path = tmp_path / "calibration.json"
    fitted.save(path)
    monkeypatch.setenv("BONAFIDE_CALIBRATION", str(path))
    assert calibration_for(Modality.TEXT, registry).version == fitted.version
    # An artifact fitted on text is not offered to an image.
    assert calibration_for(Modality.IMAGE, registry).version == default_artifact().version
    explicit = CalibrationArtifact(
        calibrator=PlattCalibrator(a=1.0, b=0.0),
        gate=SplitConformalGate(q_ai=0.0, q_human=0.0, alpha=0.2),
    )
    assert calibration_for(Modality.TEXT, registry, explicit=explicit) is explicit


def test_a_calibration_fitted_on_other_signals_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fitted = word_calibration()
    bare = SignalRegistry()
    problem = calibration_mismatch(fitted, Modality.TEXT, bare)
    assert problem is not None and "fitted on [binoculars" in problem and "[no signals]" in problem
    with pytest.raises(CalibrationMismatchError, match="does not fit"):
        detect_text(PLAIN_TEXT, registry=bare, calibration=fitted)
    path = tmp_path / "calibration.json"
    fitted.save(path)
    monkeypatch.setenv("BONAFIDE_CALIBRATION", str(path))
    with pytest.raises(CalibrationMismatchError, match="BONAFIDE_CALIBRATION"):
        detect_text(PLAIN_TEXT, registry=bare)
    with pytest.raises(CalibrationMismatchError, match="fitted on text input"):
        detect_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8, registry=bare, calibration=fitted)


def test_a_verdict_is_a_pure_function_of_its_inputs() -> None:
    text = essay(random.Random(4), 1, 100)
    fitted = word_calibration()
    first = detect_text(text, registry=word_registry(), calibration=fitted)
    again = detect_text(text, registry=word_registry(), calibration=fitted)
    assert first == again
