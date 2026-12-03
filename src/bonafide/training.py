"""Fit calibrators and abstention gates from labeled ``(log_odds, label)`` data.

Pure stdlib — no numpy/sklearn. The three fitters:

- ``fit_platt``          — logistic (Platt/temperature) scaling: Newton's method on smoothed labels.
- ``fit_isotonic``       — monotone calibration by pool-adjacent-violators (PAVA).
- ``fit_conformal_gate`` — class-conditional split-conformal thresholds (the coverage guarantee).

``fit_artifact`` bundles a calibrator + gate into a ``CalibrationArtifact``. Labels are 1 = AI,
0 = human (``as_label`` accepts the string forms too).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .calibration import (
    CI_CONFIDENCE,
    CI_Z,
    CalibrationArtifact,
    Calibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalGate,
    sigmoid,
)

__all__ = [
    "CI_CONFIDENCE",
    "CI_Z",
    "as_label",
    "conformal_quantile",
    "fit_artifact",
    "fit_conformal_gate",
    "fit_isotonic",
    "fit_platt",
    "wilson_interval",
]

_EPS = 1e-4
# Added to the Hessian's diagonal so it can always be inverted, as in Lin, Lin and Weng.
_HESSIAN_FLOOR = 1e-12


def as_label(value: object) -> int:
    """Normalize a label to 1 (AI) or 0 (human).

    Args:
        value: A label: a word such as "ai" or "human", or a number.

    Returns:
        1 for AI, 0 for human.

    Raises:
        ValueError: If a string label is not one of the known words.
    """
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"ai", "1", "machine", "generated", "synthetic"}:
            return 1
        if v in {"human", "0", "real"}:
            return 0
        raise ValueError(f"unrecognized label: {value!r}")
    return 1 if int(value) == 1 else 0  # type: ignore[call-overload]


def fit_platt(
    log_odds: Sequence[float], labels: Sequence[int], *, iterations: int = 100
) -> PlattCalibrator:
    """Fit ``p = sigmoid(a*L + b)`` by Platt's method: logistic regression on smoothed labels.

    The targets are Platt's: ``(n_ai + 1) / (n_ai + 2)`` for an AI example and
    ``1 / (n_human + 2)`` for a human one, in place of 1 and 0. With hard labels a sample
    the score separates perfectly has no best fit, because the slope can always grow;
    with smoothed ones it always has one, and the pull fades as the sample grows. Newton's
    method with a backtracking line search finds it (Lin, Lin and Weng, 2007).

    The inverse of the Hessian at the optimum is the covariance of ``(a, b)``, recorded
    so the calibrator can report a confidence interval.

    Args:
        log_odds: The raw fused log-odds.
        labels: The true labels.
        iterations: The most Newton steps.

    Returns:
        The fitted calibrator.

    Raises:
        ValueError: If there are no examples.
    """
    xs = [float(v) for v in log_odds]
    ys = [as_label(v) for v in labels]
    if not xs:
        raise ValueError("fit_platt requires at least one (log_odds, label) example")
    n_ai = sum(ys)
    n_human = len(ys) - n_ai
    target_ai = (n_ai + 1.0) / (n_ai + 2.0)
    target_human = 1.0 / (n_human + 2.0)
    targets = [target_ai if y == 1 else target_human for y in ys]

    def loss(a: float, b: float) -> float:
        # -t*log(p) - (1-t)*log(1-p) with p = sigmoid(f), written so neither log overflows.
        total = 0.0
        for x, t in zip(xs, targets, strict=True):
            f = a * x + b
            if f >= 0.0:
                total += (1.0 - t) * f + math.log1p(math.exp(-f))
            else:
                total += -t * f + math.log1p(math.exp(f))
        return total

    def curvature(a: float, b: float) -> tuple[float, float, float, float, float]:
        g_a = g_b = h_aa = h_ab = h_bb = 0.0
        for x, t in zip(xs, targets, strict=True):
            p = sigmoid(a * x + b)
            w = p * (1.0 - p)
            g_a += (p - t) * x
            g_b += p - t
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w
        return g_a, g_b, h_aa + _HESSIAN_FLOOR, h_ab, h_bb + _HESSIAN_FLOOR

    a, b = 0.0, math.log((n_ai + 1.0) / (n_human + 1.0))
    value = loss(a, b)
    for _ in range(iterations):
        g_a, g_b, h_aa, h_ab, h_bb = curvature(a, b)
        if abs(g_a) < 1e-9 and abs(g_b) < 1e-9:
            break
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 0.0:
            break
        d_a = -(h_bb * g_a - h_ab * g_b) / det
        d_b = -(h_aa * g_b - h_ab * g_a) / det
        slope = g_a * d_a + g_b * d_b  # the loss's rate of change along the step; negative
        step = 1.0
        while step >= 1e-10:
            trial = loss(a + step * d_a, b + step * d_b)
            if trial <= value + 1e-4 * step * slope:
                break
            step /= 2.0
        else:
            break  # no step along the Newton direction lowers the loss: already at the optimum
        a, b, value = a + step * d_a, b + step * d_b, trial

    _, _, h_aa, h_ab, h_bb = curvature(a, b)
    det = h_aa * h_bb - h_ab * h_ab
    cov = (h_bb / det, -h_ab / det, h_aa / det) if det > 0.0 else ()
    return PlattCalibrator(a=a, b=b, version="platt-v2", cov=cov)


def _pava_blocks(values: list[float], weights: list[float]) -> list[tuple[float, float, int]]:
    """Pool-adjacent-violators: merge neighbors until the block means are increasing.

    Args:
        values: The values, in order.
        weights: Each value's weight.

    Returns:
        The blocks, in order: each one's weighted sum, total weight and item count. A
        block's fitted value is its weighted sum over its weight.
    """
    blocks: list[tuple[float, float, int]] = []
    for value, weight in zip(values, weights, strict=True):
        block = (value * weight, weight, 1)
        while blocks and blocks[-1][0] / blocks[-1][1] >= block[0] / block[1]:
            prev = blocks.pop()
            block = (block[0] + prev[0], block[1] + prev[1], block[2] + prev[2])
        blocks.append(block)
    return blocks


def _pava(values: list[float], weights: list[float]) -> list[float]:
    """Pool-adjacent-violators: the non-decreasing least-squares fit of ``values``.

    Args:
        values: The values, in order.
        weights: Each value's weight.

    Returns:
        The fitted non-decreasing values.
    """
    fitted: list[float] = []
    for wsum, weight, n_items in _pava_blocks(values, weights):
        fitted.extend([wsum / weight] * n_items)
    return fitted


def wilson_interval(successes: float, n: float, *, z: float = CI_Z) -> tuple[float, float]:
    """The Wilson score interval for a binomial proportion.

    Unlike the textbook normal interval it stays inside [0, 1] and stays honest for a
    handful of examples or a share at 0 or 1, which is where calibration blocks live.

    Args:
        successes: How many of the examples were positive.
        n: How many examples there were.
        z: The normal quantile of the interval's confidence level.

    Returns:
        The interval's low and high ends; (0, 1) with no examples.
    """
    if n <= 0.0:
        return (0.0, 1.0)
    share = successes / n
    scale = 1.0 + z * z / n
    centre = (share + z * z / (2.0 * n)) / scale
    half = z * math.sqrt(share * (1.0 - share) / n + z * z / (4.0 * n * n)) / scale
    return (max(0.0, centre - half), min(1.0, centre + half))


def fit_isotonic(log_odds: Sequence[float], labels: Sequence[int]) -> IsotonicCalibrator:
    """Fit a monotone calibration table via PAVA over labels sorted by log-odds.

    Args:
        log_odds: The raw fused log-odds.
        labels: The true labels.

    Returns:
        The fitted calibrator.

    Raises:
        ValueError: If there are no examples.
    """
    paired = sorted(zip((float(v) for v in log_odds), (as_label(v) for v in labels), strict=True))
    if not paired:
        raise ValueError("fit_isotonic requires at least one (log_odds, label) example")
    # Average duplicate log-odds before PAVA so the table has unique, sorted breakpoints.
    grouped: dict[float, list[int]] = {}
    for x, y in paired:
        grouped.setdefault(x, []).append(y)
    unique = sorted(grouped)
    means = [sum(grouped[x]) / len(grouped[x]) for x in unique]
    weights = [float(len(grouped[x])) for x in unique]

    # One table row at each end of every block: the fit is flat inside a block and ramps
    # between blocks, so the rows in between add nothing. Each block also gets a Wilson
    # interval for its share of AI, from the examples that fell in it.
    xs: list[float] = []
    ys: list[float] = []
    bounds: list[tuple[float, float]] = []
    start = 0
    for wsum, weight, n_items in _pava_blocks(means, weights):
        ends = sorted({unique[start], unique[start + n_items - 1]})
        value = min(max(wsum / weight, _EPS), 1.0 - _EPS)
        interval = wilson_interval(wsum, weight)
        xs.extend(ends)
        ys.extend([value] * len(ends))
        bounds.extend([interval] * len(ends))
        start += n_items
    # The true share rises with the log-odds, so a block's lower bound also bounds every
    # block to its right, and its upper bound every block to its left. Carrying them
    # across keeps both curves non-decreasing and lets small blocks borrow from big ones.
    lo = list(_running_max([low for low, _ in bounds]))
    hi = list(reversed(_running_min(list(reversed([high for _, high in bounds])))))
    halfwidth = max((xs[-1] - xs[0]) / 10.0, 0.5) if len(xs) >= 2 else 1.0
    return IsotonicCalibrator(
        xs=tuple(xs),
        ys=tuple(ys),
        ci_halfwidth=halfwidth,
        version="isotonic-v2",
        lo=tuple(min(low, y) for low, y in zip(lo, ys, strict=True)),
        hi=tuple(max(high, y) for high, y in zip(hi, ys, strict=True)),
    )


def _running_max(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        out.append(value if not out else max(out[-1], value))
    return out


def _running_min(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        out.append(value if not out else min(out[-1], value))
    return out


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """The split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score.

    It is inf if that exceeds n, meaning "include this class for every input".

    Args:
        scores: The nonconformity scores.
        alpha: The target error rate.

    Returns:
        The threshold.
    """
    n = len(scores)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return sorted(scores)[k - 1]


def fit_conformal_gate(
    log_odds: Sequence[float], labels: Sequence[int], *, alpha: float = 0.1
) -> SplitConformalGate:
    """Fit class-conditional conformal thresholds (nonconformity: -L for ai, +L for human).

    Args:
        log_odds: The raw fused log-odds.
        labels: The true labels.
        alpha: The target error rate.

    Returns:
        The fitted gate.
    """
    xs = [float(v) for v in log_odds]
    ys = [as_label(v) for v in labels]
    ai_scores = [-x for x, y in zip(xs, ys, strict=True) if y == 1]
    human_scores = [x for x, y in zip(xs, ys, strict=True) if y == 0]
    return SplitConformalGate(
        q_ai=conformal_quantile(ai_scores, alpha),
        q_human=conformal_quantile(human_scores, alpha),
        alpha=alpha,
    )


def fit_artifact(
    log_odds: Sequence[float],
    labels: Sequence[int],
    *,
    method: str = "isotonic",
    alpha: float = 0.1,
    prior_ai: float = 0.5,
    meta: dict[str, object] | None = None,
) -> CalibrationArtifact:
    """Fit a calibrator (``method`` = isotonic | platt) plus a conformal gate at level ``alpha``.

    ``prior_ai`` is the prior the ``log_odds`` were computed at; it is recorded so inference can
    lock to the same calibrated scale. Both classes must be present — calibrating a detector on a
    one-class corpus produces a gate that emits confident false 'ai'/'human' decisions.

    Args:
        log_odds: The raw fused log-odds.
        labels: The true labels.
        method: The calibration method: isotonic or platt.
        alpha: The target error rate for the gate.
        prior_ai: The prior the log-odds were computed at.
        meta: Provenance to record in the artifact.

    Returns:
        The artifact.

    Raises:
        ValueError: If only one class is present, or the method is unknown.
    """
    ys = [as_label(v) for v in labels]
    n_ai = sum(ys)
    if n_ai == 0 or n_ai == len(ys):
        raise ValueError(
            f"calibration corpus is single-class ({n_ai} AI / {len(ys) - n_ai} human); "
            "fitting needs both classes"
        )
    calibrator: Calibrator
    if method == "isotonic":
        calibrator = fit_isotonic(log_odds, ys)
    elif method == "platt":
        calibrator = fit_platt(log_odds, ys)
    else:
        raise ValueError(f"unknown calibration method: {method!r}")
    gate = fit_conformal_gate(log_odds, ys, alpha=alpha)
    info: dict[str, object] = {
        "method": method,
        "alpha": alpha,
        "prior_ai": prior_ai,
        "n_calibration": len(ys),
        "n_ai": n_ai,
    }
    if meta:
        info.update(meta)
    return CalibrationArtifact(calibrator=calibrator, gate=gate, meta=info)
