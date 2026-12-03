"""Fitters: known-answer fits, their intervals, degenerate inputs and the recorded prior."""

from __future__ import annotations

import math
import random

import pytest

from bonafide.calibration import (
    CalibrationArtifact,
    IsotonicCalibrator,
    PlattCalibrator,
    calibrator_from_dict,
    logit,
    sigmoid,
)
from bonafide.training import fit_artifact, fit_isotonic, fit_platt, wilson_interval


def _separable(n: int = 40) -> tuple[list[float], list[int]]:
    xs = [float(i - n // 2) for i in range(n)]
    ys = [1 if x > 0 else 0 for x in xs]
    return xs, ys


def test_single_class_corpus_is_rejected() -> None:
    # A human-only calibration set would give q_ai = inf -> the gate decides "ai" for everything:
    # a confident false accusation from zero AI examples. Fitting must refuse.
    with pytest.raises(ValueError, match="single-class"):
        fit_artifact([-1.0, -2.0, -3.0], [0, 0, 0])
    with pytest.raises(ValueError, match="single-class"):
        fit_artifact([1.0, 2.0, 3.0], [1, 1, 1])


def test_empty_corpus_fails_at_fit_time_not_inference() -> None:
    with pytest.raises(ValueError, match="at least one"):
        fit_isotonic([], [])
    with pytest.raises(ValueError, match="single-class"):
        fit_artifact([], [])


def test_fit_records_the_prior_and_folds_it_into_the_fingerprint() -> None:
    xs, ys = _separable()
    a = fit_artifact(xs, ys, prior_ai=0.5)
    b = fit_artifact(xs, ys, prior_ai=0.7)
    assert a.fit_prior == 0.5 and b.fit_prior == 0.7
    assert a.fingerprint != b.fingerprint  # different prior -> different calibration -> distinct id
    assert a.version != b.version


def test_platt_stays_finite_on_perfectly_separable_data() -> None:
    xs, ys = _separable(60)
    cal = fit_platt(xs, ys)
    assert math.isfinite(cal.a) and math.isfinite(cal.b)
    assert 0.0 <= cal.probability(0.0) <= 1.0


def test_artifact_without_a_recorded_prior_reports_none() -> None:
    from bonafide.calibration import default_artifact

    assert default_artifact().fit_prior is None
    assert CalibrationArtifact.from_dict(fit_artifact(*_separable()).to_dict()).fit_prior == 0.5


def _logistic_sample(
    rng: random.Random, n: int, a: float, b: float
) -> tuple[list[float], list[int]]:
    xs = [rng.gauss(0.0, 2.0) for _ in range(n)]
    ys = [1 if rng.random() < sigmoid(a * x + b) else 0 for x in xs]
    return xs, ys


def test_platt_recovers_a_known_logistic_curve() -> None:
    xs, ys = _logistic_sample(random.Random(4), 20000, a=1.5, b=-0.5)
    cal = fit_platt(xs, ys)
    assert cal.a == pytest.approx(1.5, abs=0.06)
    assert cal.b == pytest.approx(-0.5, abs=0.06)
    assert cal.version == "platt-v2"


def test_platt_smoothing_bounds_the_fit_on_perfectly_separable_data() -> None:
    # 30 examples a side that never overlap. Hard labels would send the slope to infinity;
    # Platt's smoothed labels stop it where 30 examples can vouch for it: the fit's
    # confidence at each class's centre stays near 31/32.
    xs, ys = _separable(60)
    cal = fit_platt(xs, ys)
    assert 0.0 < cal.a < 2.0
    assert cal.probability(15.0) > 0.95 and cal.probability(-15.0) < 0.05
    assert cal.probability(1.0) < 0.9  # one step past the boundary is not yet certain


def test_platt_interval_is_narrowest_where_the_examples_are() -> None:
    xs, ys = _logistic_sample(random.Random(6), 2000, a=1.0, b=0.0)
    cal = fit_platt(xs, ys)
    var_a, _, var_b = cal.cov
    assert var_a > 0.0 and var_b > 0.0

    def width_in_log_odds(x: float) -> float:
        lo, hi = cal.interval(x)
        return logit(hi) - logit(lo)

    assert width_in_log_odds(0.0) < width_in_log_odds(4.0) < width_in_log_odds(8.0)
    lo, hi = cal.interval(0.3)
    assert lo < cal.probability(0.3) < hi


def test_platt_interval_covers_the_truth_at_its_stated_rate() -> None:
    # Refit on 300 fresh samples of a known curve and count how often the 90% interval at
    # a fixed input holds the true probability. 400 trials put the count's own standard
    # error at 1.5 points, so 85%-95% is the range an honest 90% interval lands in.
    rng = random.Random(8)
    truth = sigmoid(1.2 * 1.0 - 0.3)
    hits = 0
    trials = 400
    for _ in range(trials):
        xs, ys = _logistic_sample(rng, 300, a=1.2, b=-0.3)
        lo, hi = fit_platt(xs, ys).interval(1.0)
        hits += lo <= truth <= hi
    assert 0.85 <= hits / trials <= 0.95


def test_platt_needs_at_least_one_example() -> None:
    with pytest.raises(ValueError, match="at least one"):
        fit_platt([], [])


def test_a_fitted_platt_calibrator_round_trips_with_its_interval() -> None:
    xs, ys = _logistic_sample(random.Random(9), 500, a=1.0, b=0.2)
    cal = fit_platt(xs, ys)
    clone = calibrator_from_dict(cal.to_dict())
    assert clone == cal
    assert clone.interval(0.7) == cal.interval(0.7)
    # A calibrator written without a covariance keeps the fixed band it always had.
    plain = PlattCalibrator(a=1.0, b=0.0, ci_halfwidth=0.5)
    assert plain.interval(0.0) == (sigmoid(-0.5), sigmoid(0.5))
    assert "cov" not in plain.to_dict()


def test_wilson_interval_hand_values() -> None:
    # 8 of 10 at 90% confidence: z = 1.6449, centre (0.8 + z^2/20) / (1 + z^2/10) = 0.7362,
    # half-width z * sqrt(0.016 + z^2/400) / (1 + z^2/10) = 0.1953.
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.5409, abs=5e-4)
    assert hi == pytest.approx(0.9315, abs=5e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    # Nothing but successes still leaves room below 1, and the interval never leaves [0, 1].
    lo, hi = wilson_interval(20, 20)
    assert 0.85 < lo < 1.0 and hi == 1.0


def test_isotonic_interval_holds_the_true_share_and_tightens_with_data() -> None:
    rng = random.Random(10)

    def draw(n: int) -> tuple[list[float], list[int]]:
        xs = [rng.gauss(0.0, 2.0) for _ in range(n)]
        return xs, [1 if rng.random() < sigmoid(x) else 0 for x in xs]

    small = fit_isotonic(*draw(300))
    large = fit_isotonic(*draw(30000))
    assert small.version == large.version == "isotonic-v2"
    for cal in (small, large):
        assert len(cal.lo) == len(cal.hi) == len(cal.xs)
        for low, y, high in zip(cal.lo, cal.ys, cal.hi, strict=True):
            assert 0.0 <= low <= y <= high <= 1.0
        # Both bounds rise with the log-odds, like the fit itself.
        assert list(cal.lo) == sorted(cal.lo) and list(cal.hi) == sorted(cal.hi)

    def mean_width(cal: IsotonicCalibrator) -> float:
        points = [x / 4.0 for x in range(-12, 13)]
        return sum(cal.interval(x)[1] - cal.interval(x)[0] for x in points) / len(points)

    assert mean_width(large) < mean_width(small) / 2.0
    # With 30,000 examples the interval sits on the true curve.
    for x in (-2.0, -1.0, 0.0, 1.0, 2.0):
        lo, hi = large.interval(x)
        assert lo - 0.03 <= sigmoid(x) <= hi + 0.03


def test_isotonic_table_keeps_only_the_ends_of_each_flat_stretch() -> None:
    # Six distinct scores whose labels pool into two flat stretches: 0,0,0 then 1,1,1.
    cal = fit_isotonic([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], [0, 0, 0, 1, 1, 1])
    assert cal.xs == (-3.0, -1.0, 1.0, 3.0)
    assert cal.ys[0] == cal.ys[1] < cal.ys[2] == cal.ys[3]
