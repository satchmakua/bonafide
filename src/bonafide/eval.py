"""Evaluation harness — the discipline that keeps calibration honest (DESIGN.md §6.8).

Runs a labeled corpus through the engine and reports the metrics that matter for a detector
that must not falsely accuse: calibration (ECE, Brier), separation (AUROC), the human false-
positive rate at the operating point, the abstention rate, the empirical conformal coverage
vs. its guarantee, and all of the decision rates again per group (a domain, a generator, an
attack, non-native English writers).

Pure stdlib. Corpus format is JSONL, one object a line::

    {"text": "...", "label": "ai"|"human", "group": "...", "split": "...", "meta": {...}}

Only ``text`` and ``label`` are required.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .calibration import CalibrationArtifact, SplitConformalGate, logit
from .fusion import judge, split_log_odds
from .signals.base import SignalRegistry
from .training import as_label
from .types import Decision


@dataclass(frozen=True)
class Example:
    """One labeled example of a corpus.

    Attributes:
        text: The text.
        label: 1 for AI, 0 for human.
        group: The subgroup it belongs to, for per-group error rates.
        split: The split it belongs to, such as ``train`` or ``test``; empty if the
            corpus has none.
        meta: Anything else the corpus records about it, such as its domain or generator.
    """

    text: str
    label: int  # 1 = AI, 0 = human
    group: str = "all"
    split: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    def key(self, by: str) -> str:
        """Name the group this example falls in under a grouping.

        Args:
            by: ``group``, ``split``, or the name of a ``meta`` field.

        Returns:
            The group; ``unknown`` if the example lacks that field or leaves it empty.
        """
        if by == "group":
            return self.group
        if by == "split":
            return self.split or "unknown"
        return str(self.meta.get(by) or "unknown")


@dataclass(frozen=True)
class Scored:
    """One example's raw score, before calibration.

    Attributes:
        log_odds: The fused log-odds of the non-conclusive signals, the score a
            calibration is fitted on; None when none of them applied to this input.
        label: 1 for AI, 0 for human.
        group: The subgroup it belongs to.
        conclusive: The summed log-likelihood ratios of the conclusive signals; None
            when none of them applied.
    """

    log_odds: float | None  # None when no non-conclusive signal applied to this input
    label: int
    group: str
    conclusive: float | None = None


def load_corpus(path: str | Path, *, split: str | None = None) -> list[Example]:
    """Read a labeled JSONL corpus: one ``{text, label, group?, split?, meta?}`` object a line.

    Args:
        path: The corpus file; a leading byte-order mark is ignored.
        split: Keep only the examples of this split; None keeps them all.

    Returns:
        The examples, in file order.
    """
    examples: list[Example] = []
    # utf-8-sig strips a leading BOM (Windows Notepad / Excel / PowerShell default) and decodes
    # BOM-less UTF-8 identically, so a valid corpus doesn't crash on line 1. Lines end at "\n"
    # only: a text may hold other line-breaking characters (U+2028, U+0085) unescaped.
    with Path(path).open(encoding="utf-8-sig", newline="\n") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_split = str(row.get("split", ""))
            if split is not None and row_split != split:
                continue
            examples.append(
                Example(
                    text=row["text"],
                    label=as_label(row["label"]),
                    group=str(row.get("group", "all")),
                    split=row_split,
                    meta={str(k): str(v) for k, v in dict(row.get("meta") or {}).items()},
                )
            )
    return examples


def score_corpus(
    examples: Sequence[Example],
    *,
    registry: SignalRegistry | None = None,
    prior_ai: float = 0.5,
    group_by: str = "group",
    progress: Callable[[int, int], None] | None = None,
) -> list[Scored]:
    """Run the detectors over each example and keep the raw fused log-odds (pre-calibration).

    Args:
        examples: The examples.
        registry: The signals to run; None for the default ones.
        prior_ai: The prior probability of AI.
        group_by: How to group the examples: ``group``, ``split`` or a ``meta`` field.
        progress: Called every 200 examples, and at the end, with the count done and
            the total.

    Returns:
        One score per example.
    """
    from .engine import default_registry
    from .ingest import context_from_text

    reg = registry or default_registry()
    scored: list[Scored] = []
    for done, ex in enumerate(examples, start=1):
        ctx = context_from_text(ex.text)
        evidence = [s.analyze(ctx) for s in reg.for_modality(ctx.modality) if s.applies_to(ctx)]
        log_odds, conclusive = split_log_odds(evidence, prior_ai=prior_ai)
        scored.append(Scored(log_odds, ex.label, ex.key(group_by), conclusive))
        if progress is not None and (done % 200 == 0 or done == len(examples)):
            progress(done, len(examples))
    return scored


# --- metrics (pure functions over (probability, label) pairs) ------------------------------


def ece(probs: Sequence[float], labels: Sequence[int], *, bins: int = 10) -> float:
    """Expected Calibration Error: |confidence - accuracy| averaged over confidence bins.

    Args:
        probs: Predicted probabilities of AI.
        labels: The true labels.
        bins: How many equal-width confidence bins.

    Returns:
        The error; NaN with no examples.
    """
    n = len(probs)
    if n == 0:
        return math.nan
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [
            i
            for i in range(n)
            if (max(probs[i], 1 - probs[i]) > lo or b == 0) and max(probs[i], 1 - probs[i]) <= hi
        ]
        if not idx:
            continue
        conf = sum(max(probs[i], 1 - probs[i]) for i in idx) / len(idx)
        acc = sum(1 for i in idx if (probs[i] >= 0.5) == (labels[i] == 1)) / len(idx)
        total += (len(idx) / n) * abs(conf - acc)
    return total


def brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    """The Brier score: the mean squared gap between probability and label.

    Args:
        probs: Predicted probabilities of AI.
        labels: The true labels.

    Returns:
        The score; NaN with no examples.
    """
    if not probs:
        return math.nan
    return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / len(probs)


def auroc(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve via average-rank (Mann-Whitney U), tie-aware.

    Args:
        probs: Predicted probabilities of AI.
        labels: The true labels.

    Returns:
        The area; NaN unless both classes are present.
    """
    data = sorted(zip(probs, labels, strict=True), key=lambda t: t[0])
    n = len(data)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and data[j][0] == data[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0  # average of the 1-based ranks i+1..j
        for k in range(i, j):
            ranks[k] = avg
        i = j
    n_pos = sum(1 for _, y in data if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    rank_sum_pos = sum(ranks[k] for k in range(n) if data[k][1] == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@dataclass(frozen=True)
class GroupReport:
    """The decision rates within one group of a corpus.

    Attributes:
        n_ai: AI examples in the group.
        n_human: Human examples in the group.
        fpr: P(decision = ai | label = human); NaN with no human example.
        tpr: P(decision = ai | label = ai); NaN with no AI example.
        fnr: P(decision = human | label = ai); NaN with no AI example.
        abstention_rate: The share of the group's examples left undecided.
    """

    n_ai: int
    n_human: int
    fpr: float
    tpr: float
    fnr: float
    abstention_rate: float


@dataclass(frozen=True)
class EvalReport:
    """How a calibration artifact performs on a labeled corpus.

    Attributes:
        n: Examples in the corpus.
        n_ai: AI examples.
        n_human: Human examples.
        n_scored: Examples a signal applied to.
        ece: Expected calibration error.
        brier: Brier score.
        auroc: Area under the ROC curve.
        fpr: P(decision = ai | label = human), over all humans.
        fnr: P(decision = human | label = ai).
        abstention_rate: The share of examples the gate abstained on.
        coverage_ai: Empirical conformal coverage of the ai class; NaN if the gate is not
            conformal.
        coverage_human: Empirical conformal coverage of the human class.
        target_coverage: The coverage the gate promises.
        fpr_by_group: The false-positive rate of each subgroup.
        artifact_version: The evaluated artifact's version.
        tpr: P(decision = ai | label = ai).
        groups: The decision rates of each subgroup.
    """

    n: int
    n_ai: int
    n_human: int
    n_scored: int  # a signal applied
    ece: float
    brier: float
    auroc: float
    fpr: float  # P(decision = ai | label = human), over ALL humans
    fnr: float  # P(decision = human | label = ai)
    abstention_rate: float
    coverage_ai: float  # empirical conformal coverage (nan if gate is non-conformal)
    coverage_human: float
    target_coverage: float
    fpr_by_group: dict[str, float] = field(default_factory=dict)
    artifact_version: str = ""
    tpr: float = math.nan
    groups: dict[str, GroupReport] = field(default_factory=dict)


def evaluate(
    scored: Sequence[Scored], artifact: CalibrationArtifact, *, prior_ai: float = 0.5
) -> EvalReport:
    """Apply a fitted artifact to pre-scored examples and compute the report.

    Args:
        scored: The scored examples.
        artifact: The artifact to evaluate.
        prior_ai: The prior the scores were computed at.

    Returns:
        The report.
    """
    probs: list[float] = []
    prob_labels: list[int] = []
    decisions: list[tuple[Decision, int, str]] = []
    cov_ai_hits = cov_ai_n = cov_hu_hits = cov_hu_n = 0
    gate = artifact.gate
    gate_alpha = _gate_alpha(artifact)
    call_alpha = 0.1 if math.isnan(gate_alpha) else gate_alpha

    for s in scored:
        if s.log_odds is None and s.conclusive is None:
            decisions.append(("abstain", s.label, s.group))
            continue
        p_ai, _, decision = judge(
            s.log_odds,
            s.conclusive,
            prior_ai=prior_ai,
            alpha=call_alpha,
            calibrator=artifact.calibrator,
            gate=gate,
        )
        probs.append(p_ai)
        prob_labels.append(s.label)
        decisions.append((decision, s.label, s.group))
        if isinstance(gate, SplitConformalGate):
            base = s.log_odds if s.log_odds is not None else logit(prior_ai)
            members = gate.predict_set(base + (s.conclusive or 0.0))
            if s.label == 1:
                cov_ai_n += 1
                cov_ai_hits += "ai" in members
            else:
                cov_hu_n += 1
                cov_hu_hits += "human" in members

    humans = [d for d in decisions if d[1] == 0]
    ais = [d for d in decisions if d[1] == 1]
    groups = {
        name: _group_report([d for d in decisions if d[2] == name])
        for name in sorted({g for _, _, g in decisions})
    }

    return EvalReport(
        n=len(scored),
        n_ai=len(ais),
        n_human=len(humans),
        n_scored=len(probs),
        ece=ece(probs, prob_labels),
        brier=brier(probs, prob_labels),
        auroc=auroc(probs, prob_labels),
        fpr=_rate(humans, "ai"),
        fnr=_rate(ais, "human"),
        abstention_rate=sum(1 for d in decisions if d[0] == "abstain") / max(len(decisions), 1),
        coverage_ai=cov_ai_hits / cov_ai_n if cov_ai_n else math.nan,
        coverage_human=cov_hu_hits / cov_hu_n if cov_hu_n else math.nan,
        target_coverage=1.0 - gate_alpha,
        fpr_by_group={name: report.fpr for name, report in groups.items()},
        artifact_version=artifact.version,
        tpr=_rate(ais, "ai"),
        groups=groups,
    )


def _group_report(rows: Sequence[tuple[Decision, int, str]]) -> GroupReport:
    humans = [d for d in rows if d[1] == 0]
    ais = [d for d in rows if d[1] == 1]
    return GroupReport(
        n_ai=len(ais),
        n_human=len(humans),
        fpr=_rate(humans, "ai"),
        tpr=_rate(ais, "ai"),
        fnr=_rate(ais, "human"),
        abstention_rate=_rate(rows, "abstain"),
    )


def _rate(rows: Sequence[tuple[Decision, int, str]], decision: Decision) -> float:
    if not rows:
        return math.nan
    return sum(1 for d in rows if d[0] == decision) / len(rows)


def _gate_alpha(artifact: CalibrationArtifact) -> float:
    gate = artifact.gate
    return gate.alpha if isinstance(gate, SplitConformalGate) else float("nan")


def format_report(report: EvalReport) -> str:
    """Render an evaluation report as plain text for the terminal.

    Args:
        report: The report.

    Returns:
        The text, ASCII only.
    """

    def pct(x: float) -> str:
        return "n/a" if math.isnan(x) else f"{x * 100:.1f}%"

    lines = [
        f"Bonafide eval  |  artifact: {report.artifact_version}",
        f"  corpus: {report.n} examples ({report.n_ai} AI, {report.n_human} human); "
        f"{report.n_scored} scored, {report.n - report.n_scored} no-signal",
        f"  calibration:  ECE {pct(report.ece)}   Brier {report.brier:.4f}   "
        f"AUROC {'n/a' if math.isnan(report.auroc) else f'{report.auroc:.3f}'}",
        f"  decisions:    FPR {pct(report.fpr)}   FNR {pct(report.fnr)}   "
        f"TPR {pct(report.tpr)}   abstain {pct(report.abstention_rate)}",
        f"  conformal:    coverage AI {pct(report.coverage_ai)} / "
        f"human {pct(report.coverage_human)}   (target {pct(report.target_coverage)})",
    ]
    if len(report.groups) > 1:
        width = max(len(name) for name in report.groups)
        lines.append("  by group:")
        lines.append(
            f"    {'group':<{width}}  {'human':>6} {'AI':>6}  {'FPR':>6} {'TPR':>6} "
            f"{'FNR':>6} {'abstain':>7}"
        )
        for name, group in report.groups.items():
            lines.append(
                f"    {name:<{width}}  {group.n_human:>6} {group.n_ai:>6}  {pct(group.fpr):>6} "
                f"{pct(group.tpr):>6} {pct(group.fnr):>6} {pct(group.abstention_rate):>7}"
            )
    return "\n".join(lines).encode("ascii", "backslashreplace").decode("ascii")


def run_eval(
    corpus_path: str | Path,
    *,
    artifact_path: str | Path | None = None,
    prior_ai: float = 0.5,
    registry: SignalRegistry | None = None,
    split: str | None = None,
    group_by: str = "group",
    progress: Callable[[int, int], None] | None = None,
) -> EvalReport:
    """Score a corpus and evaluate an artifact on it.

    Scores at the artifact's fit-time prior when it records one, so the evaluation measures
    the calibrated scale; otherwise at `prior_ai`.

    Args:
        corpus_path: The labeled JSONL corpus.
        artifact_path: The artifact; None for the default calibration of the registry's
            text signals.
        prior_ai: The prior probability of AI, when the artifact records none.
        registry: The signals to run; None for the default ones.
        split: Evaluate only this split of the corpus; None for all of it.
        group_by: How to group the per-group rates: ``group``, ``split`` or a ``meta``
            field.
        progress: Called as examples are scored, with the count done and the total.

    Returns:
        The report.
    """
    from .engine import calibration_for, default_registry
    from .types import Modality

    reg = registry or default_registry()
    explicit = CalibrationArtifact.load(artifact_path) if artifact_path is not None else None
    artifact = calibration_for(Modality.TEXT, reg, explicit=explicit)
    # Score at the artifact's fit-time prior when it records one, so eval measures the calibrated
    # scale (matching how detection locks the prior); otherwise use the caller's prior.
    fit_prior = artifact.fit_prior
    effective_prior = fit_prior if fit_prior is not None else prior_ai
    scored = score_corpus(
        load_corpus(corpus_path, split=split),
        registry=reg,
        prior_ai=effective_prior,
        group_by=group_by,
        progress=progress,
    )
    return evaluate(scored, artifact, prior_ai=effective_prior)

