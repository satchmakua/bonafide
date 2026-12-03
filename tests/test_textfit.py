"""Profile fitting, checked against data whose true answer is known."""

from __future__ import annotations

import math
import random
from itertools import pairwise

import pytest

from bonafide.signals.profile import ModelPair
from bonafide.signals.textguard import inspect
from bonafide.signals.textstats import (
    TokenStats,
    binoculars_score,
    fast_detectgpt_score,
    prefix_sums,
)
from bonafide.textfit import (
    FitRow,
    fit_guard,
    fit_profile,
    fit_reliabilities,
    fit_valley,
    fold_of,
    log_loss,
    prefix_for,
    quantile,
    usable_grid,
)

PAIR = ModelPair(
    name="tiny",
    observer="org/base",
    observer_revision="a" * 40,
    performer="org/instruct",
    performer_revision="b" * 40,
)
PROSE = "The cat sat on the mat and it was happy that the day had been so quiet."


def test_quantile_interpolates_between_order_statistics() -> None:
    assert quantile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert quantile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0
    with pytest.raises(ValueError, match="empty"):
        quantile([], 0.5)


def test_valley_recovers_a_known_likelihood_ratio_whatever_the_class_balance() -> None:
    # Scores are N(+1, 1) for AI and N(-1, 1) for human, so the true log-likelihood ratio
    # is exactly 2 * score. Three AI rows to every human row: a posterior would carry that
    # imbalance as an offset of log(3) = 1.10 everywhere, and the link must remove it.
    rng = random.Random(7)
    labels = [1] * 9000 + [0] * 3000
    scores = [rng.gauss(1.0 if y else -1.0, 1.0) for y in labels]
    table = fit_valley(scores, labels)
    for score in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        assert table.at(score) == pytest.approx(2.0 * score, abs=0.5)
    # One-sided data is the case where the valley's floor sits at one end.
    assert all(b >= a for a, b in pairwise(table.llrs))


def test_valley_fits_both_sides_of_a_class_that_spreads_wider() -> None:
    # Human scores are N(0, 1) and AI scores N(0, 3). The true log-likelihood ratio is
    # log(1/3) + s^2 * (1/2 - 1/18): -1.10 at the centre, zero near |s| = 1.57, and
    # positive in BOTH tails. No straight line has that shape.
    rng = random.Random(21)
    labels = [1] * 8000 + [0] * 8000
    scores = [rng.gauss(0.0, 3.0 if y else 1.0) for y in labels]
    table = fit_valley(scores, labels)

    def truth(score: float) -> float:
        return math.log(1.0 / 3.0) + score * score * (0.5 - 1.0 / 18.0)

    for score in (-2.5, -2.0, -1.0, 0.0, 1.0, 2.0, 2.5):
        assert table.at(score) == pytest.approx(truth(score), abs=0.45)
    assert table.at(-4.0) > 2.5 and table.at(4.0) > 2.5
    # The evidence falls to a floor and climbs again: it never wiggles on the way.
    floor = table.llrs.index(min(table.llrs))
    assert all(b <= a for a, b in pairwise(table.llrs[: floor + 1]))
    assert all(b >= a for a, b in pairwise(table.llrs[floor:]))


def test_valley_claims_no_more_than_its_rows_can_show() -> None:
    # 50 rows a side that never overlap. A fitted line could run to any slope; the table
    # stops at what a block of pure rows supports. The largest block here holds 33 rows,
    # so the evidence is at most log((33 + 1/2) / (1/2)) = 4.2.
    rng = random.Random(13)
    labels = [1] * 50 + [0] * 50
    scores = [rng.uniform(1.0, 2.0) if y else rng.uniform(-2.0, -1.0) for y in labels]
    table = fit_valley(scores, labels)
    cap = math.log(33.5 / 0.5)
    assert max(table.llrs) == pytest.approx(cap, abs=1e-3)
    assert min(table.llrs) == pytest.approx(-cap, abs=1e-3)
    assert table.at(1.9) > 3.0 and table.at(-1.9) < -3.0
    assert table.at(50.0) == max(table.llrs)  # however extreme the score


def test_valley_depends_only_on_the_order_of_the_scores() -> None:
    # Binoculars lives near 1 with a spread of 0.1 and Fast-DetectGPT near 0 with a spread
    # of 2. Shifting and stretching a score must not change the evidence a text gets.
    rng = random.Random(11)
    labels = [1] * 3000 + [0] * 3000
    scores = [rng.gauss(1.0 if y else -1.0, 1.0) for y in labels]
    table = fit_valley(scores, labels)
    stretched = fit_valley([0.9 + 0.05 * s for s in scores], labels)
    assert stretched.llrs == table.llrs
    for score in scores[:50]:
        assert stretched.at(0.9 + 0.05 * score) == pytest.approx(table.at(score), abs=1e-9)


def test_valley_keeps_rows_of_one_score_together() -> None:
    # Scores rounded to whole numbers: ten distinct values, hundreds of rows each. A cell
    # edge inside a run of equal scores would give one score two different answers.
    rng = random.Random(17)
    labels = [1] * 2000 + [0] * 2000
    scores = [float(round(rng.gauss(6.0 if y else 4.0, 1.5))) for y in labels]
    table = fit_valley(scores, labels)
    assert len(table.scores) <= len(set(scores))
    assert all(b > a for a, b in pairwise(table.scores))
    assert table.at(8.0) > 1.0 and table.at(2.0) < -1.0


def test_a_small_pure_block_at_the_far_end_is_not_weaker_than_its_neighbor() -> None:
    # In score order: 2 AI rows, then 40 rows of which 39 are AI, then 40 human rows.
    # Smoothed on its own the pair at the end would be log(2.5 / 0.5) = 1.61, weaker than
    # the 40 rows beside it at log(39.5 / 1.5) = 3.27, although its score is the more
    # extreme. The shape says it is at least as strong, so it takes that value.
    labels = [1, 1, 0] + [1] * 39 + [0] * 40
    scores = [float(i) for i in range(len(labels))]
    table = fit_valley(scores, labels, cell_rows=2)
    assert table.llrs == pytest.approx(
        (math.log(39.5 / 1.5), math.log(39.5 / 1.5), math.log(0.5 / 40.5)), abs=1e-3
    )
    assert table.scores == (0.0, 21.0, 61.0)  # each block's median score


def test_valley_needs_both_classes_and_varying_scores() -> None:
    with pytest.raises(ValueError, match="both classes"):
        fit_valley([0.1, 0.2, 0.3], [1, 1, 1])
    with pytest.raises(ValueError, match="scores that vary"):
        fit_valley([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0])


def test_folds_are_fixed_by_name_and_roughly_even() -> None:
    assert fold_of("source-17") == fold_of("source-17")
    ones = sum(fold_of(f"source-{i}") for i in range(2000))
    assert 900 <= ones <= 1100


def test_two_copies_of_one_detector_share_a_single_vote() -> None:
    # Two detectors reporting the *same* correct evidence: at full weight each, the fused
    # evidence would be doubled. The fitted weights must add up to one vote between them.
    rng = random.Random(3)
    labels = [1] * 2000 + [0] * 2000
    llr = [2.0 * rng.gauss(1.0 if y else -1.0, 1.0) for y in labels]
    weights, loss = fit_reliabilities([llr, llr], labels)
    assert sum(weights) == pytest.approx(1.0, abs=0.08)
    assert loss == pytest.approx(log_loss(llr, labels), abs=0.002)


def test_a_detector_that_only_adds_noise_gets_no_weight() -> None:
    rng = random.Random(5)
    labels = [1] * 2000 + [0] * 2000
    good = [2.0 * rng.gauss(1.0 if y else -1.0, 1.0) for y in labels]
    noise = [rng.gauss(0.0, 3.0) for _ in labels]
    weights, _ = fit_reliabilities([good, noise], labels)
    assert weights[0] == pytest.approx(1.0, abs=0.08)
    assert weights[1] == pytest.approx(0.0, abs=0.03)


def _stats(rng: random.Random, label: int, n_tokens: int) -> TokenStats:
    # The performer is less surprised by AI text than by human text; what the observer
    # expects is the same for both. That is the pattern both detectors read.
    surprise = 2.7 if label else 3.0
    nll = [rng.gauss(surprise, 0.9) for _ in range(n_tokens)]
    xent = [rng.gauss(3.0, 0.3) for _ in range(n_tokens)]
    var = [abs(rng.gauss(4.0, 0.5)) + 0.1 for _ in range(n_tokens)]
    return TokenStats(
        pair=PAIR.id, n_tokens=n_tokens, truncated=False, prefixes=prefix_sums(nll, xent, var)
    )


def _rows(n_per_class: int = 600, seed: int = 0) -> list[FitRow]:
    rng = random.Random(seed)
    report = inspect(PROSE)
    lengths = (40, 70, 100, 150, 300)
    return [
        FitRow(
            stats=_stats(rng, label, rng.choice(lengths)),
            label=label,
            report=report,
            group=f"source-{label}-{i}",
        )
        for label in (0, 1)
        for i in range(n_per_class)
    ]


def test_usable_grid_stops_where_the_rows_run_out() -> None:
    rows = _rows(n_per_class=300)
    # Lengths 40..300 were drawn evenly: every row reaches 32, 80% reach 64, 20% reach 256.
    grid = (32, 64, 128, 256, 384)
    assert usable_grid(rows, grid=grid, min_rows_per_class=40) == (32, 64, 128, 256)
    assert usable_grid(rows, grid=grid, min_rows_per_class=100) == (32, 64, 128)
    assert usable_grid(rows, grid=(384, 512), min_rows_per_class=1) == ()


def test_prefix_for_reads_the_whole_text_up_to_the_top_length() -> None:
    rng = random.Random(1)
    short = _stats(rng, 1, 70)
    long = _stats(rng, 1, 300)
    assert prefix_for(short, 128) == short.full
    cut = prefix_for(long, 128)
    assert cut is not None and cut.n == 128
    empty = TokenStats(pair=PAIR.id, n_tokens=0, truncated=False, prefixes=())
    assert prefix_for(empty, 128) is None


def test_guard_limits_sit_at_the_edge_of_the_fitted_text() -> None:
    reports = [inspect(PROSE)] * 200
    limits = fit_guard(reports)
    assert limits.min_function_word_rate == pytest.approx(reports[0].function_word_rate, abs=1e-4)
    assert limits.max_mixed_script_rate == 0.0


def test_fit_profile_end_to_end() -> None:
    rows = _rows()
    profile = fit_profile(rows, PAIR, min_rows_per_class=80, meta={"corpus": "synthetic"})
    assert profile.pair == PAIR
    assert profile.min_tokens == 32
    assert set(profile.links) == {"binoculars", "fast-detectgpt"}
    bino, fdgpt = profile.links["binoculars"], profile.links["fast-detectgpt"]
    # A fifth of the rows are 300 tokens long: 120 of each class reach 192 and 256, none 384.
    assert bino.grid == fdgpt.grid == (32, 48, 64, 96, 128, 192, 256)
    for table in bino.tables:  # a low ratio leans AI, a high one human
        assert table.llrs[0] > 0.0 > table.llrs[-1]
    for table in fdgpt.tables:  # a high curvature leans AI, a low one human
        assert table.llrs[-1] > 0.0 > table.llrs[0]
    # The two detectors read the same sums, so between them they carry about one vote.
    assert 0.7 <= bino.reliability + fdgpt.reliability <= 1.4
    # Longer text separates better, and the fit records that from held-out evidence.
    by_length = profile.fit["by_length"]["binoculars"]
    assert by_length["256"]["auroc"] > by_length["128"]["auroc"] > by_length["32"]["auroc"] > 0.8
    assert by_length["32"] == {"n_ai": 600, "n_human": 600, "auroc": by_length["32"]["auroc"]}
    assert profile.fit["corpus"] == "synthetic"
    # Fused, the two are no worse than either alone.
    fusion = profile.fit["fusion"]
    assert fusion["log_loss"] <= min(fusion["log_loss_single"].values())
    # On fresh texts the evidence points the right way, for each detector.
    rng = random.Random(99)
    for link, score in ((bino, binoculars_score), (fdgpt, fast_detectgpt_score)):
        ai = [_stats(rng, 1, 200).full for _ in range(40)]
        human = [_stats(rng, 0, 200).full for _ in range(40)]
        assert sum(link.llr(score(s), s.n) for s in ai) / 40 > 1.0
        assert sum(link.llr(score(s), s.n) for s in human) / 40 < -1.0


def test_fit_profile_is_repeatable() -> None:
    first = fit_profile(_rows(), PAIR, min_rows_per_class=80)
    again = fit_profile(_rows(), PAIR, min_rows_per_class=80)
    assert first == again and first.fingerprint == again.fingerprint


def test_fit_profile_refuses_what_it_cannot_fit() -> None:
    rows = _rows(n_per_class=30)
    with pytest.raises(ValueError, match="nothing to fit"):
        fit_profile(rows, PAIR, min_rows_per_class=200)
    other = ModelPair(
        name="other", observer="o", observer_revision="c" * 40, performer="p",
        performer_revision="d" * 40,
    )  # fmt: skip
    with pytest.raises(ValueError, match="not other@"):
        fit_profile(rows, other, min_rows_per_class=10)
    # Every row from one source: nothing independent is left to hold out.
    lumped = [
        FitRow(stats=row.stats, label=row.label, report=row.report, group="one") for row in rows
    ]
    with pytest.raises(ValueError, match="too few groups"):
        fit_profile(lumped, PAIR, min_rows_per_class=10)


def test_log_loss_hand_value() -> None:
    # log-odds 0 is p = 0.5 for both rows: -log(0.5) each.
    assert log_loss([0.0, 0.0], [1, 0]) == pytest.approx(math.log(2.0))
