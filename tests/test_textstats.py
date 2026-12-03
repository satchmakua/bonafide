"""Token statistics: the two detector scores, prefix sums and the statistics store."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from bonafide.signals.textstats import (
    LENGTH_GRID,
    PrefixStats,
    StatsStore,
    TokenStats,
    binoculars_score,
    fast_detectgpt_score,
    prefix_sums,
    text_key,
)


def test_binoculars_is_perplexity_over_cross_perplexity() -> None:
    # 100 tokens: the performer's surprise at the text is 250 nats, and 300 nats on
    # average at what the observer expected -> 250 / 300.
    stats = PrefixStats(n=100, nll=250.0, xent=300.0, var=180.0)
    assert binoculars_score(stats) == pytest.approx(250.0 / 300.0)


def test_fast_detectgpt_is_the_standardized_gap() -> None:
    # (expected surprise - actual surprise) / sqrt(variance) = (300 - 250) / sqrt(400) = 2.5
    stats = PrefixStats(n=100, nll=250.0, xent=300.0, var=400.0)
    assert fast_detectgpt_score(stats) == pytest.approx(2.5)


def test_the_two_scores_move_opposite_ways_for_more_predictable_text() -> None:
    surprising = PrefixStats(n=100, nll=320.0, xent=300.0, var=400.0)
    predictable = PrefixStats(n=100, nll=220.0, xent=300.0, var=400.0)
    assert binoculars_score(predictable) < binoculars_score(surprising)  # lower leans AI
    assert fast_detectgpt_score(predictable) > fast_detectgpt_score(surprising)  # higher leans AI


def test_degenerate_sums_are_rejected_not_divided_by() -> None:
    with pytest.raises(ValueError, match="cross-entropy"):
        binoculars_score(PrefixStats(n=1, nll=1.0, xent=0.0, var=1.0))
    with pytest.raises(ValueError, match="variance"):
        fast_detectgpt_score(PrefixStats(n=1, nll=1.0, xent=1.0, var=0.0))


def test_prefix_sums_keep_each_grid_length_and_the_whole() -> None:
    n = 70
    nll = [1.0] * n
    xent = [2.0] * n
    var = [0.5] * n
    prefixes = prefix_sums(nll, xent, var)
    assert [p.n for p in prefixes] == [32, 48, 64, 70]
    assert prefixes[0] == PrefixStats(n=32, nll=32.0, xent=64.0, var=16.0)
    assert prefixes[-1] == PrefixStats(n=70, nll=70.0, xent=140.0, var=35.0)


def test_prefix_sums_do_not_repeat_a_length_on_the_grid() -> None:
    n = LENGTH_GRID[1]  # exactly a grid length
    prefixes = prefix_sums([1.0] * n, [1.0] * n, [1.0] * n)
    assert [p.n for p in prefixes] == [LENGTH_GRID[0], LENGTH_GRID[1]]


def test_prefix_sums_of_a_short_or_empty_text() -> None:
    assert [p.n for p in prefix_sums([1.0] * 5, [1.0] * 5, [1.0] * 5)] == [5]
    assert prefix_sums([], [], []) == ()
    with pytest.raises(ValueError, match="one entry per scored token"):
        prefix_sums([1.0, 2.0], [1.0], [1.0, 2.0])


def test_a_prefix_sum_equals_the_sum_of_the_truncated_text() -> None:
    values = [math.sin(i) + 2.0 for i in range(200)]
    whole = prefix_sums(values, values, values)
    cut = prefix_sums(values[:96], values[:96], values[:96])
    assert next(p for p in whole if p.n == 96) == cut[-1]


def _stats(pair: str = "pair@1+2") -> TokenStats:
    return TokenStats(
        pair=pair,
        n_tokens=40,
        truncated=False,
        prefixes=(
            PrefixStats(n=32, nll=80.5, xent=96.25, var=60.0),
            PrefixStats(n=40, nll=101.0, xent=120.0, var=75.5),
        ),
    )


def test_token_stats_lookup_and_round_trip() -> None:
    stats = _stats()
    assert stats.full.n == 40
    assert stats.at(32) is not None and stats.at(33) is None
    assert TokenStats.from_dict(stats.to_dict()) == stats


def test_the_store_persists_and_is_keyed_by_pair_and_text(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "stats.jsonl"
    store = StatsStore(path)
    assert len(store) == 0 and store.get("pair@1+2", "hello") is None
    store.put([("hello", _stats()), ("other", _stats("pair@3+4"))])
    assert store.get("pair@1+2", "hello") == _stats()
    assert store.get("pair@3+4", "hello") is None  # another pair's numbers never stand in

    reopened = StatsStore(path)
    assert len(reopened) == 2
    assert reopened.get("pair@1+2", "hello") == _stats()
    assert list(reopened.pairs()) == ["pair@1+2", "pair@3+4"]


def test_text_key_is_the_sha256_of_the_exact_text() -> None:
    assert text_key("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert text_key("abc") != text_key("abc ")
