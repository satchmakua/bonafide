"""The command line, end to end: fit a profile, fit a calibration, evaluate, detect."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bonafide.cli import app
from bonafide.signals import zeroshot
from bonafide.signals.profile import PAIRS
from bonafide.signals.textstats import StatsStore
from bonafide.signals.zeroshot import score_into
from textkit import WordScorer, corpus, write_corpus

# Wide enough that an error panel never wraps the message a test looks for.
runner = CliRunner(env={"COLUMNS": "240"})


def _run(*args: str | Path) -> str:
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    assert result.output.isascii()
    return result.output


def test_the_fit_runs_from_saved_statistics(tmp_path: Path) -> None:
    # Statistics saved under a real pair's id stand in for running its models: every
    # command below reads them, and none loads a model.
    splits = {
        "train": corpus(320, seed=31, lengths=(100, 140)),
        "calibration": corpus(150, seed=32),
        "test": corpus(150, seed=33),
    }
    data = tmp_path / "corpus.jsonl"
    write_corpus(data, splits)
    stats = tmp_path / "stats.jsonl"
    texts = [ex.text for examples in splits.values() for ex in examples]
    score_into(StatsStore(stats), WordScorer(PAIRS["qwen2.5-0.5b"]), texts)

    profile = tmp_path / "profile.json"
    out = _run(
        "fit-profile", data, "--stats", stats, "--pair", "qwen2.5-0.5b", "--split", "train",
        "--out", profile,
    )  # fmt: skip
    assert "Fitted text profile" in out and "held-out AUROC by length" in out
    fitted = json.loads(profile.read_text(encoding="utf-8"))
    assert fitted["fit"]["split"] == "train" and fitted["fit"]["rows"] == 640

    calibration = tmp_path / "calibration.json"
    out = _run(
        "fit", data, "--split", "calibration", "--stats", stats, "--profile", profile,
        "--alpha", "0.05", "--out", calibration,
    )  # fmt: skip
    assert "300/300 examples scored" in out
    meta = json.loads(calibration.read_text(encoding="utf-8"))["meta"]
    assert meta["split"] == "calibration" and meta["alpha"] == 0.05
    assert set(meta["signals"]) == {"binoculars", "fast-detectgpt"}

    out = _run(
        "eval", data, "--split", "test", "--calibration", calibration, "--stats", stats,
        "--profile", profile, "--by", "length",
    )  # fmt: skip
    assert "corpus: 300 examples (150 AI, 150 human); 300 scored" in out
    assert "(target 95.0%)" in out and "by group:" in out


def test_detect_prints_a_verdict_or_its_json() -> None:
    out = _run("detect", "--text", "Plain words that no detector here can read.")
    assert "decision: ABSTAIN" in out
    result = runner.invoke(app, ["detect", "--text", "--json", "--prior", "0.3", "More words."])
    assert result.exit_code == 0
    verdict = json.loads(result.stdout)
    assert verdict["decision"] == "abstain" and verdict["p_ai"] == 0.3


def test_detect_refuses_a_calibration_fitted_on_other_signals(tmp_path: Path) -> None:
    from textkit import word_calibration

    path = tmp_path / "calibration.json"
    word_calibration().save(path)
    result = runner.invoke(app, ["detect", "--text", "Some words.", "--calibration", str(path)])
    assert result.exit_code == 2
    assert "does not fit" in result.output


def test_score_names_what_stops_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data = tmp_path / "corpus.jsonl"
    write_corpus(data, {"train": corpus(2, seed=34)})
    stats = tmp_path / "stats.jsonl"
    result = runner.invoke(app, ["score", str(data), "--stats", str(stats), "--pair", "gpt-9"])
    assert result.exit_code == 2 and "unknown model pair" in result.output
    result = runner.invoke(app, ["score", str(data), "--stats", str(stats)])
    assert result.exit_code == 2 and "no text profile is active" in result.output
    monkeypatch.setattr(zeroshot, "_LOAD_FAILURES", {})
    monkeypatch.setattr(zeroshot, "runtime_available", lambda: False)
    args = ["score", str(data), "--stats", str(stats), "--pair", "smollm2-360m"]
    result = runner.invoke(app, args)
    assert result.exit_code == 2 and "extra is not installed" in result.output


def test_fit_profile_says_which_texts_lack_statistics(tmp_path: Path) -> None:
    data = tmp_path / "corpus.jsonl"
    write_corpus(data, {"train": corpus(3, seed=35)})
    stats = tmp_path / "stats.jsonl"
    result = runner.invoke(
        app, ["fit-profile", str(data), "--stats", str(stats), "--pair", "qwen2.5-0.5b"]
    )
    assert result.exit_code == 2
    assert "6 texts have no statistics" in result.output
