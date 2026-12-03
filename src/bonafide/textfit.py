"""Fit a text profile: each detector's score link, their fusion weights, and the guard limits.

Input is labeled text that has already been scored by a model pair (``TokenStats``), so
fitting needs no GPU and takes seconds. Three things are fitted, all on the same rows:

1. **A score link per detector, per length.** At each grid length, every text long enough
   is cut to that length (its statistics already hold the prefix sums) and a table is
   fitted from the detector's score to a log-likelihood ratio (`fit_valley`). Short texts
   separate worse, and a link fitted per length says so: the same score is weaker
   evidence at 48 tokens than at 384.
2. **Fusion weights.** Binoculars and Fast-DetectGPT read the same three sums, so adding
   their log-likelihood ratios at full weight would count one observation twice. The
   weights are the pair of values in [0, 1] that minimize log-loss of the weighted sum,
   found by a coarse-to-fine grid search (the loss is convex, and a grid is easy to audit).
   They are fitted on held-out evidence: the rows are split in two, and each half is
   linked by tables fitted on the other, so the weights are not flattered by tables that
   have already seen the rows.
3. **Guard limits.** The share of English function words and of mixed-alphabet words is
   measured on every row, and the limits are set at the edge of what the rows show.

**Why the link is a valley, not a line.** Human writing sits in a band of scores. AI text
spreads wider, to both sides of it: more predictable than people write when a model
decodes greedily, and less predictable when it samples under a repetition penalty. So
along a detector's score the share of AI falls and then rises. A straight-line link,
the usual choice, gives the far side of the band the wrong sign.

Rows used here must not be reused to fit or evaluate the fused calibration; that needs
its own split (ADR-0004).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from .calibration import logit, sigmoid
from .eval import auroc
from .signals.profile import LinkTable, ModelPair, ScoreLink, TextProfile
from .signals.textguard import GuardLimits, GuardReport
from .signals.textstats import DETECTORS, LENGTH_GRID, SCORE_DECIMALS, PrefixStats, TokenStats

# A link is fitted only where the data can support it.
MIN_ROWS_PER_CLASS = 200
# Rows pooled into one cell before a link's shape is fitted. Pooling keeps a single odd
# row from carving out a block of its own; the fit merges cells further where it needs to.
CELL_ROWS = 32
# The share of fitted rows the guard is allowed to turn away. RAID holds a few texts that
# are not English prose (posts in Turkish or Hindi, bare ingredient lists), about 0.6% of
# its training text. An edge at 0.5% fell inside them and let Dutch or Portuguese prose
# through; at 1% it sits just past them, in the lower tail of the English text.
GUARD_QUANTILE = 0.01

_Block = tuple[float, float, int]  # AI rows, all rows, cells pooled


@dataclass(frozen=True)
class FitRow:
    """One labeled, scored text.

    Attributes:
        stats: The text's token statistics.
        label: 1 for AI, 0 for human.
        report: The guard's measurements of the text.
        group: What the text must stay together with when rows are held out: texts
            written from the same source or prompt share a group.
    """

    stats: TokenStats
    label: int
    report: GuardReport
    group: str


def fold_of(group: str) -> int:
    """Assign a group of rows to one of the two held-out halves.

    Args:
        group: The group's name.

    Returns:
        0 or 1, fixed by a hash of the name, so a fit is repeatable.
    """
    return hashlib.sha256(f"fold:{group}".encode()).digest()[0] & 1


def quantile(values: Sequence[float], q: float) -> float:
    """Read a quantile off a sample by linear interpolation between order statistics.

    Args:
        values: The sample; it need not be sorted.
        q: The quantile, 0 to 1.

    Returns:
        The quantile.

    Raises:
        ValueError: If the sample is empty.
    """
    if not values:
        raise ValueError("quantile of an empty sample")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def prefix_for(stats: TokenStats, top: int) -> PrefixStats | None:
    """Pick the statistics a detector reads for a text: all of it, up to a top length.

    Args:
        stats: The text's token statistics.
        top: The longest length the detector's link is fitted at.

    Returns:
        The sums over the whole text, or over its first ``top`` tokens if it is longer;
        None for a text with no scored token, or no sums kept at ``top``.
    """
    if not stats.prefixes:
        return None
    return stats.full if stats.n_tokens <= top else stats.at(top)


def _block_loglik(ai: float, rows: float) -> float:
    """Score a block's labels by how well the block's own share of AI explains them.

    Args:
        ai: The block's AI rows.
        rows: The block's rows.

    Returns:
        The binomial log-likelihood of the labels at the share ``ai / rows``; 0 for a
        block of one class.
    """
    if ai <= 0.0 or ai >= rows:
        return 0.0
    return ai * math.log(ai / rows) + (rows - ai) * math.log((rows - ai) / rows)


def _prefix_fits(cells: Sequence[tuple[float, float]]) -> list[float]:
    """Score the best non-increasing fit to every prefix of a run of cells.

    Args:
        cells: Each cell's AI rows and all rows, in score order.

    Returns:
        For m from 0 to the number of cells: the log-likelihood of the best fit to the
        first m cells in which the share of AI never rises.
    """
    fits = [0.0]
    stack: list[tuple[float, float]] = []
    total = 0.0
    for ai, rows in cells:
        block = (ai, rows)
        # Pool-adjacent-violators: a block may not hold a larger share than the one before.
        while stack and stack[-1][0] * block[1] <= block[0] * stack[-1][1]:
            previous = stack.pop()
            total -= _block_loglik(*previous)
            block = (previous[0] + block[0], previous[1] + block[1])
        stack.append(block)
        total += _block_loglik(*block)
        fits.append(total)
    return fits


def _pool(cells: Sequence[tuple[float, float]], *, falling: bool) -> list[_Block]:
    """Pool cells into blocks whose share of AI only falls, or only rises.

    Args:
        cells: Each cell's AI rows and all rows, in score order.
        falling: Whether the share must fall along the score; otherwise it must rise.

    Returns:
        The blocks, in order: each one's AI rows, all rows and number of cells.
    """
    blocks: list[_Block] = []
    for ai, rows in cells:
        block: _Block = (ai, rows, 1)
        while blocks:
            before = blocks[-1][0] * block[1]  # the two shares, cross-multiplied
            after = block[0] * blocks[-1][1]
            if (before > after) if falling else (before < after):
                break
            previous = blocks.pop()
            block = (previous[0] + block[0], previous[1] + block[1], previous[2] + block[2])
        blocks.append(block)
    return blocks


def fit_valley(
    scores: Sequence[float], labels: Sequence[int], *, cell_rows: int = CELL_ROWS
) -> LinkTable:
    """Fit a score-to-evidence table whose share of AI falls, then rises, along the score.

    Rows are sorted by score and pooled into cells of about ``cell_rows``. The cells are
    then merged into blocks so that the share of AI never rises up to some score and
    never falls after it: pool-adjacent-violators on either side of a split, with the
    split chosen by likelihood. A score that only ever leans one way is the case where
    the split sits at one end.

    A block's evidence is the log of its smoothed odds of AI, ``(ai + 1/2)`` to
    ``(human + 1/2)``, less the log-odds of the whole sample, which makes it a likelihood
    ratio and not a posterior. The half counts are the Jeffreys prior, so a block's
    evidence is bounded by its size: 200 texts that were all AI are evidence of about
    400 to 1, never certainty. Where smoothing leaves a small block at the far end of a
    side weaker than its neighbor toward the valley, it takes the neighbor's value: the
    shape says the truth is at least that strong.

    The table holds each block's median score and its evidence.

    Args:
        scores: A detector's scores.
        labels: The true labels, 1 for AI.
        cell_rows: About how many rows to pool into each cell.

    Returns:
        The table.

    Raises:
        ValueError: If the scores do not vary, or a class is missing.
    """
    n = len(scores)
    n_ai = sum(labels)
    if n_ai == 0 or n_ai == n:
        raise ValueError("a score link needs both classes")
    order = sorted(range(n), key=scores.__getitem__)
    ordered = [scores[i] for i in order]
    marks = [labels[i] for i in order]
    if ordered[0] == ordered[-1]:
        raise ValueError("a score link needs scores that vary")

    # Cell edges at even steps, moved right where a step would split rows of one score.
    wanted = max(1, n // cell_rows)
    edges = [0]
    for k in range(1, wanted):
        edge = round(k * n / wanted)
        while edge < n and ordered[edge] == ordered[edge - 1]:
            edge += 1
        if edges[-1] < edge < n:
            edges.append(edge)
    edges.append(n)
    cells = [(float(sum(marks[a:b])), float(b - a)) for a, b in pairwise(edges)]

    # The split: cells before it are fitted falling, cells from it on are fitted rising.
    falling = _prefix_fits(cells)
    rising = _prefix_fits(cells[::-1])
    split = max(range(len(cells) + 1), key=lambda m: (falling[m] + rising[len(cells) - m], -m))
    left = _pool(cells[:split], falling=True)
    right = _pool(cells[split:], falling=False)

    prior = math.log(n_ai / (n - n_ai))
    values = [math.log((ai + 0.5) / (rows - ai + 0.5)) - prior for ai, rows, _ in left + right]
    for k in range(len(left) - 2, -1, -1):
        values[k] = max(values[k], values[k + 1])
    for k in range(len(left) + 1, len(values)):
        values[k] = max(values[k], values[k - 1])

    points: list[tuple[float, float]] = []
    cell = 0
    for (_, _, pooled), value in zip(left + right, values, strict=True):
        first, last = edges[cell], edges[cell + pooled] - 1
        points.append((ordered[(first + last) // 2], round(value, 4)))
        cell += pooled
    # A flat stretch needs only its two ends.
    kept = [
        point
        for k, point in enumerate(points)
        if not (0 < k < len(points) - 1 and points[k - 1][1] == point[1] == points[k + 1][1])
    ]
    return LinkTable(scores=tuple(x for x, _ in kept), llrs=tuple(y for _, y in kept))


def usable_grid(
    rows: Sequence[FitRow], *, grid: Sequence[int], min_rows_per_class: int
) -> tuple[int, ...]:
    """Find the grid lengths with enough rows of each class to fit a link at.

    Args:
        rows: The labeled, scored texts.
        grid: The candidate lengths, ascending.
        min_rows_per_class: The fewest rows of each class a length needs.

    Returns:
        The usable lengths: the longest run of consecutive candidates that all have
        enough rows, starting from the shortest that does.
    """
    usable: list[int] = []
    for length in grid:
        counts = [0, 0]
        for row in rows:
            if row.stats.at(length) is not None:
                counts[row.label] += 1
        if min(counts) >= min_rows_per_class:
            usable.append(length)
        elif usable:
            break
    return tuple(usable)


def scores_at(detector: str, rows: Sequence[FitRow], length: int) -> tuple[list[float], list[int]]:
    """Collect a detector's scores for the rows long enough to be cut to a length.

    Args:
        detector: The detector's signal id.
        rows: The labeled, scored texts.
        length: The length, in tokens, to cut each text to.

    Returns:
        The scores, rounded as detection rounds them, and the labels of the same rows.
    """
    score_of = DETECTORS[detector]
    scores: list[float] = []
    labels: list[int] = []
    for row in rows:
        prefix = row.stats.at(length)
        if prefix is not None:
            scores.append(round(score_of(prefix), SCORE_DECIMALS))
            labels.append(row.label)
    return scores, labels


def fit_link(detector: str, rows: Sequence[FitRow], *, grid: Sequence[int]) -> ScoreLink:
    """Fit one detector's score link at every grid length.

    Args:
        detector: The detector's signal id.
        rows: The labeled, scored texts.
        grid: The lengths to fit at; each must have rows of both classes.

    Returns:
        The link, at full reliability.
    """
    tables = tuple(fit_valley(*scores_at(detector, rows, length)) for length in grid)
    return ScoreLink(grid=tuple(grid), tables=tables, reliability=1.0)


def log_loss(log_odds: Sequence[float], labels: Sequence[int]) -> float:
    """Compute the mean negative log-likelihood of labels under predicted log-odds.

    Args:
        log_odds: The predicted log-odds of AI.
        labels: The true labels, 1 for AI.

    Returns:
        The mean log-loss, in nats.
    """
    total = 0.0
    for value, label in zip(log_odds, labels, strict=True):
        p = min(max(sigmoid(value), 1e-12), 1.0 - 1e-12)
        total -= math.log(p) if label == 1 else math.log(1.0 - p)
    return total / len(labels)


def fit_reliabilities(
    llrs: Sequence[Sequence[float]], labels: Sequence[int]
) -> tuple[tuple[float, ...], float]:
    """Find the weights in [0, 1] whose weighted sum of evidence has the lowest log-loss.

    The search is a grid over each weight, refined twice around the best point. The
    loss is convex in the weights, so the refinement converges on the constrained
    optimum; a grid keeps the result free of step-size and stopping-rule choices.

    Args:
        llrs: One sequence of log-likelihood ratios per detector, row-aligned.
        labels: The true labels, 1 for AI.

    Returns:
        One weight per detector, and the log-loss they reach. The prediction is the
        weighted sum plus the log-odds of the rows' class balance.

    Raises:
        ValueError: If more than three detectors are given; the grid grows too fast.
    """
    count = len(llrs)
    if count > 3:
        raise ValueError("fit_reliabilities supports at most three detectors")
    prior = logit(sum(labels) / len(labels))
    rows = list(zip(*llrs, strict=True))

    def loss(weights: Sequence[float]) -> float:
        fused = [
            prior + math.fsum(w * v for w, v in zip(weights, row, strict=True)) for row in rows
        ]
        return log_loss(fused, labels)

    best: tuple[float, ...] = tuple(0.5 for _ in range(count))
    best_loss = loss(best)
    step = 0.1
    for _ in range(3):  # steps of 0.1, then 0.02, then 0.004
        axes = [
            sorted({min(1.0, max(0.0, centre + step * k)) for k in range(-5, 6)}) for centre in best
        ]
        for candidate in _product(axes):
            value = loss(candidate)
            if value < best_loss - 1e-12:
                best, best_loss = candidate, value
        step /= 5.0
    return tuple(round(w, 3) for w in best), best_loss


def _product(axes: Sequence[Sequence[float]]) -> list[tuple[float, ...]]:
    points: list[tuple[float, ...]] = [()]
    for axis in axes:
        points = [(*point, value) for point in points for value in axis]
    return points


def fit_guard(
    reports: Sequence[GuardReport], *, quantile_out: float = GUARD_QUANTILE
) -> GuardLimits:
    """Set the guard's limits at the edge of what the fitted rows show.

    Args:
        reports: The guard's measurements of every fitted text.
        quantile_out: The share of fitted texts each limit may turn away.

    Returns:
        The limits.
    """
    function_rates = [report.function_word_rate for report in reports]
    mixed_rates = [report.mixed_script_rate for report in reports]
    return GuardLimits(
        min_function_word_rate=round(quantile(function_rates, quantile_out), 4),
        max_mixed_script_rate=round(quantile(mixed_rates, 1.0 - quantile_out), 4),
    )


def fit_profile(
    rows: Sequence[FitRow],
    pair: ModelPair,
    *,
    grid: Sequence[int] = LENGTH_GRID,
    min_rows_per_class: int = MIN_ROWS_PER_CLASS,
    meta: dict[str, Any] | None = None,
) -> TextProfile:
    """Fit a text profile from labeled, scored texts.

    Args:
        rows: The labeled, scored texts, all from the profile's model pair.
        pair: The model pair the texts were scored with.
        grid: The candidate lengths to fit links at.
        min_rows_per_class: The fewest rows of each class a length needs to be fitted.
        meta: Provenance to record in the profile, such as the corpus.

    Returns:
        The profile. Its ``fit`` records, per detector and length, the rows of each
        class and the separation (AUROC) of held-out evidence, and what fusing the
        detectors gained.

    Raises:
        ValueError: If rows come from a different model pair, no grid length has enough
            rows of both classes, or the rows' groups are too few to hold half out.
    """
    foreign = {row.stats.pair for row in rows} - {pair.id}
    if foreign:
        raise ValueError(f"rows were scored with {sorted(foreign)}, not {pair.id}")
    lengths = usable_grid(rows, grid=grid, min_rows_per_class=min_rows_per_class)
    if not lengths:
        raise ValueError(
            f"no grid length has {min_rows_per_class} rows of each class; nothing to fit"
        )
    links = {detector: fit_link(detector, rows, grid=lengths) for detector in DETECTORS}

    # Held-out evidence: every row linked by tables fitted on the other half of the rows.
    folds = [fold_of(row.group) for row in rows]
    halves = [
        [row for row, fold in zip(rows, folds, strict=True) if fold != held] for held in (0, 1)
    ]
    for half in halves:
        if usable_grid(half, grid=lengths, min_rows_per_class=2) != lengths:
            raise ValueError(
                "the rows fall into too few groups to hold half of them out at every length"
            )
    held_links = [
        {detector: fit_link(detector, half, grid=lengths) for detector in DETECTORS}
        for half in halves
    ]

    summaries: dict[str, Any] = {}
    for detector, score_of in DETECTORS.items():
        summary: dict[str, Any] = {}
        for length in lengths:
            evidence: list[float] = []
            labels: list[int] = []
            for row, fold in zip(rows, folds, strict=True):
                prefix = row.stats.at(length)
                if prefix is not None:
                    score = round(score_of(prefix), SCORE_DECIMALS)
                    evidence.append(held_links[fold][detector].llr(score, length))
                    labels.append(row.label)
            summary[str(length)] = {
                "n_ai": sum(labels),
                "n_human": len(labels) - sum(labels),
                "auroc": round(auroc(evidence, labels), 4),
            }
        summaries[detector] = summary

    # Fusion weights, on each text at the length a detector would actually read it.
    top = lengths[-1]
    read = [
        (prefix, row.label, fold)
        for row, fold in zip(rows, folds, strict=True)
        if (prefix := prefix_for(row.stats, top)) is not None and prefix.n >= lengths[0]
    ]
    labels = [label for _, label, _ in read]
    llrs = [
        [
            held_links[fold][detector].llr(round(score_of(prefix), SCORE_DECIMALS), prefix.n)
            for prefix, _, fold in read
        ]
        for detector, score_of in DETECTORS.items()
    ]
    weights, fused_loss = fit_reliabilities(llrs, labels)
    for detector, weight in zip(DETECTORS, weights, strict=True):
        links[detector] = links[detector].with_reliability(weight)

    prior = logit(sum(labels) / len(labels))
    fit: dict[str, Any] = {
        "rows": len(rows),
        "rows_ai": sum(row.label for row in rows),
        "by_length": summaries,
        "fusion": {
            "rows": len(labels),
            "log_loss": round(fused_loss, 5),
            "log_loss_single": {
                detector: round(log_loss([prior + v for v in values], labels), 5)
                for detector, values in zip(DETECTORS, llrs, strict=True)
            },
        },
    }
    if meta:
        fit.update(meta)
    return TextProfile(
        pair=pair,
        min_tokens=lengths[0],
        links=links,
        guard=fit_guard([row.report for row in rows]),
        fit=fit,
    )
