"""The model-pair scorer, run on tiny in-memory models against a dense reference."""

from __future__ import annotations

import random
from typing import Any

import pytest

from bonafide.signals.profile import ModelPair
from bonafide.signals.textstats import LENGTH_GRID, TokenStats, prefix_sums
from tinymodels import tiny_model, word_text, word_tokenizer

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from bonafide.signals.scoring import PairScorer, pick_device  # noqa: E402  (needs torch)

PAIR = ModelPair(
    name="tiny",
    observer="test/observer",
    observer_revision="c" * 40,
    performer="test/performer",
    performer_revision="d" * 40,
    max_tokens=600,
)


def _scorer(max_tokens: int = 600) -> tuple[PairScorer, Any, Any, Any]:
    pair = ModelPair(**{**PAIR.to_dict(), "max_tokens": max_tokens})
    tokenizer, observer, performer = word_tokenizer(), tiny_model(seed=0), tiny_model(seed=1)
    scorer = PairScorer(pair, tokenizer, observer, performer, device="cpu")
    return scorer, tokenizer, observer, performer


def _reference(observer: Any, performer: Any, ids: list[int]) -> TokenStats:
    """Each per-token number computed the plain way: full logits, double precision."""
    with torch.inference_mode():
        batch = torch.tensor([ids])
        seen = observer(batch).logits[0, :-1].double()
        read = performer(batch).logits[0, :-1].double()
    expected = torch.softmax(seen, dim=-1)
    log_prob = torch.log_softmax(read, dim=-1)
    nll = -log_prob.gather(-1, batch[0, 1:].unsqueeze(-1)).squeeze(-1)
    mean = (expected * log_prob).sum(dim=-1)
    var = (expected * (log_prob - mean.unsqueeze(-1)) ** 2).sum(dim=-1)
    return TokenStats(
        pair=PAIR.id,
        n_tokens=len(ids) - 1,
        truncated=False,
        prefixes=prefix_sums(nll.tolist(), (-mean).tolist(), var.tolist(), grid=LENGTH_GRID),
    )


def test_statistics_match_a_dense_reference_across_slices() -> None:
    # 600 words: 599 scored positions, projected to the vocabulary in three slices.
    scorer, tokenizer, observer, performer = _scorer()
    rng = random.Random(0)
    text = word_text(rng.randrange(300) for _ in range(600))
    (stats,) = scorer.token_stats([text])
    want = _reference(observer, performer, tokenizer(text)["input_ids"])
    assert stats.pair == PAIR.id and scorer.compute == "cpu/float32"
    assert stats.n_tokens == 599 and not stats.truncated
    assert [p.n for p in stats.prefixes] == [*LENGTH_GRID, 599]
    for got, ref in zip(stats.prefixes, want.prefixes, strict=True):
        assert got.n == ref.n
        assert got.nll == pytest.approx(ref.nll, rel=1e-5)
        assert got.xent == pytest.approx(ref.xent, rel=1e-5)
        assert got.var == pytest.approx(ref.var, rel=1e-4)


def test_a_text_past_the_limit_is_cut_to_its_start() -> None:
    scorer, *_ = _scorer(max_tokens=100)
    rng = random.Random(1)
    ids = [rng.randrange(300) for _ in range(300)]
    (stats,) = scorer.token_stats([word_text(ids)])
    assert stats.truncated and stats.n_tokens == 100
    (start,) = scorer.token_stats([word_text(ids[:101])])
    assert not start.truncated
    assert stats.prefixes == start.prefixes


def test_a_text_is_scored_the_same_alone_or_among_others() -> None:
    scorer, *_ = _scorer()
    rng = random.Random(2)
    texts = [word_text(rng.randrange(300) for _ in range(n)) for n in (40, 90, 300)]
    together = scorer.token_stats(texts)
    alone = [scorer.token_stats([text])[0] for text in texts]
    assert together == alone


def test_a_text_with_nothing_to_predict_has_empty_statistics() -> None:
    scorer, *_ = _scorer()
    for text in ("", "w7"):
        (stats,) = scorer.token_stats([text])
        assert stats.n_tokens == 0 and stats.prefixes == ()


def test_the_device_setting_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BONAFIDE_DEVICE", "cpu")
    assert pick_device() == "cpu"
    monkeypatch.setenv("BONAFIDE_DEVICE", "gpu")
    with pytest.raises(ValueError, match="BONAFIDE_DEVICE"):
        pick_device()
