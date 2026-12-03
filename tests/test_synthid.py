"""The SynthID-Text reader: the exact test, the evidence it gives, and a real watermark."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from bonafide.engine import default_registry
from bonafide.ingest import context_from_text
from bonafide.signals import synthid
from bonafide.signals.synthid import (
    P_FLOOR,
    SynthIdTextSignal,
    WatermarkConfig,
    active_watermarks,
    load_watermarks,
    log_binomial_tail,
    watermark_evidence,
)
from bonafide.types import SignalTier
from tinymodels import tiny_model, word_text, word_tokenizer

KEYS = (654, 400, 836, 123, 340, 443, 597, 160, 57, 29, 590, 639, 13, 715, 468, 990)


def test_binomial_tail_hand_values() -> None:
    # P(X >= 2) for X ~ Bin(3, 1/2) is (3 + 1) / 8.
    assert math.exp(log_binomial_tail(2, 3, 0.5)) == pytest.approx(0.5)
    # P(X >= 1) for X ~ Bin(4, 1/4) is 1 - (3/4)^4.
    assert math.exp(log_binomial_tail(1, 4, 0.25)) == pytest.approx(1.0 - 0.75**4)
    assert log_binomial_tail(10, 10, 0.5) == pytest.approx(-10.0 * math.log(2.0))
    assert log_binomial_tail(0, 10, 0.3) == 0.0
    with pytest.raises(ValueError, match="exceed"):
        log_binomial_tail(5, 4, 0.5)
    with pytest.raises(ValueError, match="strictly between"):
        log_binomial_tail(1, 4, 1.0)


def test_a_tail_far_below_a_float_is_still_exact_in_logs() -> None:
    # 2**-3000 underflows a float; its logarithm does not.
    assert log_binomial_tail(3000, 3000, 0.5) == pytest.approx(-3000.0 * math.log(2.0))


def test_watermark_evidence_hand_values() -> None:
    # e(p) = (1 - p + p log p) / (p log^2 p); evidence = log(1 + share * (e - 1)).
    for p, expected in ((1e-2, 0.0339), (1e-4, 0.7736), (1e-6, 3.9775), (1e-9, 10.0556)):
        assert watermark_evidence(math.log(p), 0.01) == pytest.approx(expected, abs=1e-4)
    # No p-value below the floor is used, so no watermark claims more than it.
    floor = watermark_evidence(math.log(P_FLOOR), 0.01)
    assert watermark_evidence(-500.0, 0.01) == floor == pytest.approx(16.388, abs=1e-3)
    # At p = 1 the calibrator gives one half: a little evidence the other way.
    assert watermark_evidence(0.0, 0.01) == pytest.approx(math.log1p(-0.005))


def test_the_evidence_is_certified_for_text_without_the_watermark() -> None:
    # Without the watermark p is uniform, and the e-value behind the evidence must average
    # at most 1 (that is what bounds its false alarms). In t = -log p the average is the
    # integral of e(exp(-t)) * exp(-t) over t > 0; without the floor it is exactly 1.
    steps, top = 100_000, 40.0
    width = top / steps
    total = 0.0
    for i in range(steps):
        t = (i + 0.5) * width
        total += math.exp(watermark_evidence(-t, 1.0)) * math.exp(-t) * width
    assert 0.95 < total <= 1.0


def test_a_configuration_is_checked() -> None:
    with pytest.raises(ValueError, match="at least one key"):
        WatermarkConfig(name="w", tokenizer="org/tok", keys=())
    with pytest.raises(ValueError, match="ngram_len"):
        WatermarkConfig(name="w", tokenizer="org/tok", keys=(1,), ngram_len=1)
    with pytest.raises(ValueError, match="share"):
        WatermarkConfig(name="w", tokenizer="org/tok", keys=(1,), share=0.0)


def test_watermarks_are_configured_by_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert active_watermarks() == []
    path = tmp_path / "watermarks.json"
    path.write_text(
        json.dumps({"name": "ours", "tokenizer": "org/tok", "keys": [11, 22], "share": 0.2}),
        encoding="utf-8",
    )
    monkeypatch.setenv("BONAFIDE_SYNTHID", str(path))
    (config,) = active_watermarks()
    assert config.keys == (11, 22) and config.share == 0.2 and config.ngram_len == 5
    signal = SynthIdTextSignal(config)
    assert signal.id == "synthid-text/ours"
    assert signal.tier is SignalTier.CONCLUSIVE
    assert signal.version == f"synthid-text-v1+cfg/{config.fingerprint}"
    assert "synthid-text/ours" in {s.id for s in default_registry().signals}
    # Changing a key changes the fingerprint, without the version showing the keys.
    other = WatermarkConfig(name="ours", tokenizer="org/tok", keys=(11, 23), share=0.2)
    assert other.fingerprint != config.fingerprint
    path.write_text(json.dumps([{"name": "a", "tokenizer": "t", "keys": [1]}] * 2), "utf-8")
    with pytest.raises(ValueError, match="distinct names"):
        load_watermarks(path)


def test_without_the_text_extra_the_reader_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synthid, "runtime_available", lambda: False)
    signal = SynthIdTextSignal(WatermarkConfig(name="w", tokenizer="org/tok", keys=(1,)))
    found = signal.analyze(context_from_text("Some text to read."))
    assert not found.applicable
    assert "extra is not installed" in found.detail["note"]


def _reader(share: float = 0.01) -> SynthIdTextSignal:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    config = WatermarkConfig(name="test", tokenizer="in-memory", keys=KEYS, share=share)
    return SynthIdTextSignal(config, tokenizer=word_tokenizer())


def test_a_real_watermark_is_found_and_capped_at_the_floor() -> None:
    reader = _reader()
    torch = pytest.importorskip("torch")
    from transformers import SynthIDTextWatermarkingConfig

    model = tiny_model(seed=0)
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    torch.manual_seed(1)
    out = model.generate(
        prompt,
        attention_mask=torch.ones_like(prompt),
        do_sample=True,
        max_new_tokens=200,
        min_new_tokens=200,
        pad_token_id=0,
        watermarking_config=SynthIDTextWatermarkingConfig(keys=list(KEYS), ngram_len=5),
    )
    found = reader.analyze(context_from_text(word_text(out[0, 5:].tolist())))
    assert found.applicable
    assert found.detail["p_value"] < 1e-12
    assert found.detail["ones"] > found.detail["expected"]
    assert found.llr == pytest.approx(watermark_evidence(math.log(P_FLOOR), 0.01))


def test_text_without_the_watermark_is_not_evidence_either_way() -> None:
    reader = _reader()
    rng = random.Random(3)
    text = word_text(rng.randrange(300) for _ in range(200))
    found = reader.analyze(context_from_text(text))
    assert not found.applicable
    assert "no watermark found" in found.detail["note"]
    short = reader.analyze(context_from_text("w1 w2 w3"))
    assert not short.applicable and "too short" in short.detail["note"]


def test_p_values_of_text_without_the_watermark_are_uniform() -> None:
    # The null distribution is claimed to be exact: among unwatermarked texts, a share of
    # about q has a p-value of q or less. The count is discrete, which only makes it fewer.
    reader = _reader()
    rng = random.Random(4)
    p_values = []
    for _ in range(200):
        found = reader.analyze(context_from_text(word_text(rng.randrange(300) for _ in range(120))))
        p_values.append(float(found.detail["p_value"]))
    below = sum(1 for p in p_values if p <= 0.2) / len(p_values)
    assert 0.1 <= below <= 0.3
    assert min(p_values) > 1e-4
