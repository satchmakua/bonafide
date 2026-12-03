"""The zero-shot text detectors behind the Signal port: reading, declining, linking."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from bonafide import detect_text
from bonafide.engine import default_registry
from bonafide.ingest import context_from_text
from bonafide.signals import zeroshot
from bonafide.signals.textstats import StatsStore, binoculars_score
from bonafide.signals.zeroshot import (
    BinocularsSignal,
    FastDetectGptSignal,
    TextEnsemble,
    load_scorer,
    score_into,
)
from bonafide.types import Evidence
from textkit import PAIR, WordScorer, corpus, essay, word_profile, word_registry


def _evidence(text: str, scorer: WordScorer | None = None) -> dict[str, Evidence]:
    registry = word_registry(scorer=scorer)
    ctx = context_from_text(text)
    return {signal.id: signal.analyze(ctx) for signal in registry.signals}


def test_both_detectors_share_one_scoring_pass() -> None:
    scorer = WordScorer()
    evidence = _evidence(essay(random.Random(1), 1, 70), scorer)
    assert set(evidence) == {"binoculars", "fast-detectgpt"}
    assert scorer.texts_scored == 1
    for found in evidence.values():
        assert found.applicable
        assert found.detail["tokens"] == 69
        assert found.detail["pair"] == PAIR.name
        assert found.detail["compute"] == "test/words"


def test_the_evidence_is_the_fitted_link_read_at_the_score() -> None:
    profile = word_profile()
    text = essay(random.Random(2), 0, 70)
    scorer = WordScorer()
    stats = scorer.token_stats([text])[0]
    found = _evidence(text)["binoculars"]
    score = round(binoculars_score(stats.full), 4)
    assert found.detail["score"] == score
    assert found.llr == profile.links["binoculars"].llr(score, stats.n_tokens)
    assert found.reliability == profile.links["binoculars"].reliability


def test_machine_text_leans_ai_and_human_text_leans_human() -> None:
    # Single texts overlap, as real ones do; on average each class points its own way.
    mean = {1: 0.0, 0: 0.0}
    for example in corpus(40, seed=3):
        evidence = _evidence(example.text)
        mean[example.label] += sum(e.contribution for e in evidence.values()) / 40
    assert mean[1] > 1.0
    assert mean[0] < -1.0


def test_text_outside_the_fitted_limits_is_declined_without_scoring() -> None:
    scorer = WordScorer()
    french = "Le chat dormait sur le tapis pendant que la pluie tombait doucement sur la ville."
    for found in _evidence(french * 3, scorer).values():
        assert not found.applicable
        assert "common English words" in found.detail["note"]
    # A Cyrillic "o" inside Latin words reads the same to a person and is noise to a model.
    disguised = essay(random.Random(4), 1, 70).replace("o", "\N{CYRILLIC SMALL LETTER O}")
    for found in _evidence(disguised, scorer).values():
        assert not found.applicable
        assert "mix alphabets" in found.detail["note"]
    assert scorer.texts_scored == 0


def test_zero_width_characters_are_removed_and_counted() -> None:
    text = essay(random.Random(5), 1, 70)
    hidden = text.replace(" ", " \N{ZERO WIDTH SPACE}", 3)
    plain = _evidence(text)["binoculars"]
    found = _evidence(hidden)["binoculars"]
    assert found.detail["zero_width_removed"] == 3
    assert found.llr == plain.llr


def test_too_short_text_is_declined_with_its_length() -> None:
    found = _evidence(essay(random.Random(6), 1, 20))["fast-detectgpt"]
    assert not found.applicable
    assert found.detail["tokens"] == 19
    assert "too short" in found.detail["note"]


def test_long_text_is_read_at_the_top_of_the_grid() -> None:
    # 150 words fit the pair's limit; 128 is the longest length the link was fitted at.
    found = _evidence(essay(random.Random(7), 0, 150))["binoculars"]
    assert found.applicable
    assert found.detail["tokens"] == 128
    assert found.detail["truncated"] == "first 128 tokens scored"
    # Past the pair's limit of 160 scored tokens the rest of the text is never read.
    longer = _evidence(essay(random.Random(7), 0, 400))["binoculars"]
    assert longer.detail["tokens"] == 128


def test_saved_statistics_are_read_before_the_models(tmp_path: Path) -> None:
    text = essay(random.Random(8), 1, 70)
    store = StatsStore(tmp_path / "stats.jsonl")
    assert score_into(store, WordScorer(), [text, text]) == 1
    assert score_into(store, WordScorer(), [text]) == 0  # already saved
    reloaded = StatsStore(tmp_path / "stats.jsonl")
    assert len(reloaded) == 1 and list(reloaded.pairs()) == [PAIR.id]

    unused = WordScorer()
    registry = word_registry(scorer=unused, store=reloaded)
    ctx = context_from_text(text)
    evidence = [signal.analyze(ctx) for signal in registry.signals]
    assert unused.texts_scored == 0
    assert all(e.applicable and e.detail["compute"] == "stored" for e in evidence)
    assert evidence[0].llr == _evidence(text)["binoculars"].llr


def test_score_into_saves_text_as_the_detectors_read_it(tmp_path: Path) -> None:
    text = essay(random.Random(9), 0, 50)
    store = StatsStore(tmp_path / "stats.jsonl")
    seen: list[tuple[int, int]] = []
    hidden = text.replace(" ", "\N{ZERO WIDTH SPACE} ", 2)
    score_into(store, WordScorer(), [hidden], progress=lambda done, n: seen.append((done, n)))
    assert store.get(PAIR.id, text) is not None
    assert seen == [(1, 1)]


def test_a_reading_is_kept_for_the_next_detector_and_the_next_call() -> None:
    scorer = WordScorer()
    ensemble = TextEnsemble(word_profile(), scorer=scorer)
    text = essay(random.Random(10), 1, 70)
    first = ensemble.read(text)
    assert ensemble.read(text) is first
    assert scorer.texts_scored == 1


def test_models_that_cannot_load_are_reported_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(zeroshot, "_LOAD_FAILURES", {})
    monkeypatch.setattr(zeroshot, "runtime_available", lambda: False)
    ensemble = TextEnsemble(word_profile())  # no scorer: it loads the profile's pair
    found = BinocularsSignal(ensemble).analyze(context_from_text(essay(random.Random(11), 1, 70)))
    assert not found.applicable
    assert found.detail["note"] == (
        "scoring models unavailable: the [text] extra is not installed: "
        "pip install 'bonafide[text]'"
    )

    def must_not_run() -> bool:
        raise AssertionError("a failed load is remembered, not retried")

    monkeypatch.setattr(zeroshot, "runtime_available", must_not_run)
    with pytest.raises(RuntimeError, match="extra is not installed"):
        load_scorer(PAIR)


def test_a_signal_version_pins_the_pair_and_the_fit() -> None:
    profile = word_profile()
    ensemble = TextEnsemble(profile, scorer=WordScorer())
    expected = f"binoculars-v1+{PAIR.id}+fit/{profile.fingerprint}"
    assert BinocularsSignal(ensemble).version == expected
    assert FastDetectGptSignal(ensemble).version.startswith("fast-detectgpt-v1+words@aaaaaaaa+")


def test_blank_text_does_not_apply() -> None:
    signal = BinocularsSignal(TextEnsemble(word_profile(), scorer=WordScorer()))
    assert not signal.applies_to(context_from_text("   \n "))


def test_the_default_registry_follows_the_profile_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The test suite runs with the setting at "none": no profile, no text detectors.
    assert not any(s.id == "binoculars" for s in default_registry().signals)
    path = tmp_path / "profile.json"
    word_profile().save(path)
    monkeypatch.setenv("BONAFIDE_TEXT_PROFILE", str(path))
    ids = {s.id for s in default_registry().signals}
    assert {"binoculars", "fast-detectgpt"} <= ids


def test_detection_with_the_word_profile_is_repeatable() -> None:
    text = essay(random.Random(12), 1, 100)
    first = detect_text(text, registry=word_registry())
    again = detect_text(text, registry=word_registry())
    assert first == again
