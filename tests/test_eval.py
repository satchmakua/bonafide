"""Evaluation metrics, checked against hand computation, plus the end-to-end fit/eval flow."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from bonafide import CalibrationArtifact, detect_text
from bonafide.calibration import PlattCalibrator, SplitConformalGate, sigmoid
from bonafide.engine import fitted_signals
from bonafide.eval import (
    Example,
    Scored,
    auroc,
    brier,
    ece,
    evaluate,
    format_report,
    load_corpus,
    run_eval,
    score_corpus,
)
from bonafide.fusion import judge
from bonafide.training import fit_artifact, fit_conformal_gate
from bonafide.types import Modality
from textkit import corpus, essay, word_registry, write_corpus


def test_ece_hand_value() -> None:
    # conf/acc per singleton bin: 0.6/0, 0.7/1, 0.8/1, 0.9/1 -> (0.6+0.3+0.2+0.1)/4 = 0.3
    probs = [0.9, 0.8, 0.3, 0.6]
    labels = [1, 1, 0, 0]
    assert math.isclose(ece(probs, labels), 0.3, abs_tol=1e-9)


def test_brier_hand_value() -> None:
    # ((0.9-1)^2 + (0.2-0)^2) / 2 = (0.01 + 0.04)/2 = 0.025
    assert math.isclose(brier([0.9, 0.2], [1, 0]), 0.025, abs_tol=1e-12)


def test_auroc_separation_and_ties() -> None:
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0  # perfect
    assert auroc([0.4, 0.6], [1, 0]) == 0.0  # perfectly wrong
    assert math.isclose(auroc([0.5, 0.5], [1, 0]), 0.5, abs_tol=1e-9)  # tie -> 0.5
    assert math.isnan(auroc([0.5, 0.6], [1, 1]))  # one class -> undefined


def test_decision_rates_and_coverage() -> None:
    # A gate that decides ai for L>0, human for L<0, abstains at exactly 0.
    art = CalibrationArtifact(
        calibrator=PlattCalibrator(a=1.0, b=0.0),
        gate=SplitConformalGate(q_ai=0.0, q_human=0.0, alpha=0.1),
    )
    scored = [
        Scored(2.0, 1, "en"),  # ai, decided ai   -> correct
        Scored(-2.0, 1, "es"),  # ai, decided human -> a false-negative + miscovered
        Scored(-2.0, 0, "en"),  # human, decided human
        Scored(3.0, 0, "es"),  # human, decided ai  -> a false-positive (the harm we track)
        Scored(None, 0, "en"),  # no signal -> abstain
    ]
    rep = evaluate(scored, art)
    assert rep.n == 5 and rep.n_scored == 4
    assert math.isclose(rep.fpr, 1 / 3)  # 1 of 3 humans decided "ai"
    assert math.isclose(rep.fnr, 1 / 2)  # 1 of 2 ais decided "human"
    assert math.isclose(rep.abstention_rate, 1 / 5)  # the no-signal example
    assert rep.fpr_by_group["es"] == 1.0 and rep.fpr_by_group["en"] == 0.0
    # Each misclassified point is also a coverage miss for its true class: 1 of 2 per class.
    assert math.isclose(rep.coverage_ai, 0.5) and math.isclose(rep.coverage_human, 0.5)
    assert "ECE" in format_report(rep)


def test_end_to_end_fit_eval_and_detect(tmp_path: Path) -> None:
    # Fit on one corpus, evaluate on a fresh one: the word-level detectors separate the
    # classes, and the calibration fitted on their fused log-odds holds up on new text.
    registry = word_registry()
    scored = score_corpus(corpus(200, seed=21), registry=registry)
    labeled = [(s.log_odds, s.label) for s in scored if s.log_odds is not None]
    log_odds, labels = zip(*labeled, strict=True)
    artifact = fit_artifact(
        list(log_odds),
        list(labels),
        method="isotonic",
        alpha=0.1,
        meta={"modality": "text", "signals": fitted_signals(registry, Modality.TEXT)},
    )
    path = tmp_path / "cal.json"
    artifact.save(path)
    loaded = CalibrationArtifact.load(path)
    assert loaded.version == artifact.version

    # The fitted artifact flows into detection and is stamped into the verdict.
    verdict = detect_text(essay(random.Random(22), 1, 100), registry=registry, calibration=loaded)
    assert loaded.version in verdict.engine_version

    held_out = tmp_path / "corpus.jsonl"
    write_corpus(held_out, {"test": corpus(200, seed=23)})
    report = run_eval(held_out, artifact_path=path, registry=registry, group_by="length")
    assert report.n == 400 and report.n_scored == 400
    assert report.auroc > 0.9
    assert report.ece < 0.08
    # The gate promises 90% coverage of each class; 400 fresh texts land near it.
    assert report.target_coverage == pytest.approx(0.9)
    assert report.coverage_ai >= 0.8 and report.coverage_human >= 0.8
    assert set(report.groups) == {"short", "long"}
    assert "by group:" in format_report(report)


def test_a_missing_or_empty_field_groups_as_unknown() -> None:
    # Human rows of RAID leave the generator's fields, such as `decoding`, empty.
    human = Example(text="t", label=0, split="test", meta={"decoding": "", "domain": "news"})
    assert human.key("decoding") == "unknown"
    assert human.key("attack") == "unknown"
    assert human.key("domain") == "news"
    assert Example(text="t", label=1).key("split") == "unknown"


def test_bom_prefixed_corpus_loads(tmp_path: Path) -> None:
    # Windows Notepad / Excel / PowerShell write a UTF-8 BOM by default.
    corpus = tmp_path / "bom.jsonl"
    body = '{"text": "hello world", "label": "ai"}\n{"text": "goodbye", "label": "human"}'
    corpus.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    examples = load_corpus(corpus)
    assert len(examples) == 2 and examples[0].label == 1


def test_fitted_prior_is_locked_at_inference() -> None:
    # A calibrator fit at prior 0.5 must not be silently re-scaled by a caller's --prior; the
    # artifact's recorded prior wins, so the verdict stays on the calibrated scale.
    xs = [float(i - 20) for i in range(40)]
    ys = [1 if x > 0 else 0 for x in xs]
    art = CalibrationArtifact(
        calibrator=PlattCalibrator(a=1.0, b=0.0),
        gate=fit_conformal_gate(xs, ys, alpha=0.1),
        meta={"prior_ai": 0.5},
    )
    text = essay(random.Random(24), 1, 100)
    v_default = detect_text(text, registry=word_registry(), calibration=art)
    v_biased = detect_text(text, registry=word_registry(), calibration=art, prior_ai=0.99)
    assert any(e.applicable for e in v_default.evidence)
    assert v_default.p_ai == v_biased.p_ai  # the caller's prior was ignored (locked to 0.5)
    assert v_biased.prior_ai == 0.5
    # And the coverage reported is the gate's guarantee (1 - 0.1), not 1 - the detect alpha.
    assert v_default.coverage == 0.9


def test_conclusive_evidence_is_judged_after_calibration() -> None:
    # A text only a watermark spoke to is read at face value; one the detectors also read
    # gets the watermark's evidence on top of the calibrated probability. Evaluation goes
    # through the same judgment as detection.
    art = CalibrationArtifact(
        calibrator=PlattCalibrator(a=0.5, b=0.0),
        gate=SplitConformalGate(q_ai=-1.0, q_human=-1.0, alpha=0.1),
        meta={"prior_ai": 0.5},
    )
    scored = [
        Scored(None, 1, "watermark only", conclusive=8.0),
        Scored(-2.0, 1, "both", conclusive=8.0),
        Scored(-2.0, 0, "detectors only"),
    ]
    rep = evaluate(scored, art)
    assert rep.n_scored == 3
    assert rep.groups["watermark only"].tpr == 1.0  # 0 + 8 clears the gate's threshold of 1
    assert rep.groups["both"].tpr == 1.0  # -2 + 8 = 6 does too
    assert rep.groups["detectors only"].fpr == 0.0
    # The probabilities behind them: sigmoid(8) and sigmoid(logit(sigmoid(-1)) + 8).
    def p_ai(scored: float | None) -> float:
        p, _, _ = judge(
            scored, 8.0, prior_ai=0.5, alpha=0.1, calibrator=art.calibrator, gate=art.gate
        )
        return p

    assert p_ai(None) == pytest.approx(sigmoid(8.0))
    assert p_ai(-2.0) == pytest.approx(sigmoid(-1.0 + 8.0))
