"""The evidence-fusion engine — Bonafide's core (DESIGN.md §4, ADR-0002).

Accumulate applicable evidence in log-odds space, calibrate to a probability, gate the
decision (with abstention), and surface conflicts. Pure and deterministic: a ``Verdict`` is a
function of ``(evidence, prior, calibrator, gate, alpha)`` alone — which is what makes it
reproducible and auditable.

Evidence comes in two kinds, and they are combined in two steps (ADR-0006). The
statistical detectors are fused and then calibrated: their fused log-odds is the scale a
calibration is fitted on. Conclusive evidence (verified provenance, a keyed watermark)
already is a likelihood ratio, and a fitted calibration has never seen it. So it is added
after calibration, in log-odds, where it can move the answer as far as it deserves.
"""

from __future__ import annotations

from collections.abc import Sequence

from .calibration import (
    Calibrator,
    ConformalGate,
    DeadbandGate,
    IdentityCalibrator,
    logit,
    sigmoid,
)
from .types import Decision, Evidence, Modality, SignalTier, Verdict

FUSION_VERSION = "logodds-v1"


def split_log_odds(
    evidence: Sequence[Evidence], *, prior_ai: float = 0.5
) -> tuple[float | None, float | None]:
    """Fuse evidence into its calibrated part and its conclusive part.

    Args:
        evidence: Every signal's evidence.
        prior_ai: The prior probability of AI.

    Returns:
        The prior's log-odds plus the contributions of the applicable non-conclusive
        signals, or None when none applied; and the summed contributions of the
        applicable conclusive signals, or None when none applied.
    """
    applicable = [e for e in evidence if e.applicable]
    scored = [e.contribution for e in applicable if e.tier is not SignalTier.CONCLUSIVE]
    decisive = [e.contribution for e in applicable if e.tier is SignalTier.CONCLUSIVE]
    return (
        logit(prior_ai) + sum(scored) if scored else None,
        sum(decisive) if decisive else None,
    )


def raw_log_odds(evidence: Sequence[Evidence], *, prior_ai: float = 0.5) -> float | None:
    """The fused log-odds a calibration is fitted against, or ``None`` when it has none.

    This is the raw score of the non-conclusive signals, the one the calibrator and the
    conformal gate are fit on (training/eval). It is kept separate from ``fuse`` so
    fitting never depends on a calibrator.

    Args:
        evidence: Every signal's evidence.
        prior_ai: The prior probability of AI.

    Returns:
        The fused log-odds, or None when no non-conclusive signal applied.
    """
    return split_log_odds(evidence, prior_ai=prior_ai)[0]


def judge(
    scored: float | None,
    decisive: float | None,
    *,
    prior_ai: float,
    alpha: float,
    calibrator: Calibrator,
    gate: ConformalGate,
) -> tuple[float, tuple[float, float], Decision]:
    """Turn fused log-odds into a probability, its interval and a decision.

    Detection and evaluation both go through here, so an evaluation measures exactly what
    detection does.

    Args:
        scored: The fused log-odds of the non-conclusive signals; None when none applied.
        decisive: The summed log-likelihood ratios of the conclusive signals; None when
            none applied. At least one of the two must be given.
        prior_ai: The prior probability of AI.
        alpha: The target error rate for the gate.
        calibrator: The calibrator, fitted on the non-conclusive signals' log-odds.
        gate: The abstention gate.

    Returns:
        The probability of AI, its interval, and the gate's decision.

    Raises:
        ValueError: If no evidence of either kind is given.
    """
    if scored is None and decisive is None:
        raise ValueError("judge needs evidence: no signal applied")
    extra = decisive or 0.0
    if scored is None:
        # Only conclusive evidence spoke. A fitted calibration maps the other signals'
        # scale and has nothing to say here, so the likelihood ratio is read as it is.
        total = logit(prior_ai) + extra
        plain = IdentityCalibrator()
        return plain.probability(total), plain.interval(total), gate.decide(total, alpha)
    p_ai = calibrator.probability(scored)
    low, high = calibrator.interval(scored)
    if decisive is not None:
        p_ai, low, high = (sigmoid(logit(value) + extra) for value in (p_ai, low, high))
    return p_ai, (low, high), gate.decide(scored + extra, alpha)


def detect_conflicts(applicable: Sequence[Evidence]) -> list[str]:
    """Flag opposite-sign CONCLUSIVE signals, and any conflict a signal declared itself.

    For example C2PA 'camera capture' against a verified AI watermark, or a
    ``detail["conflict"]`` string such as a tampered provenance chain. High-trust signals
    must never be silently averaged against each other, and a conflict always forces
    ``abstain``.

    Args:
        applicable: The evidence of the signals that applied.

    Returns:
        One description per conflict.
    """
    conflicts = [str(e.detail["conflict"]) for e in applicable if e.detail.get("conflict")]
    conclusive = [e for e in applicable if e.tier is SignalTier.CONCLUSIVE and e.reliability > 0.0]
    pos = [e.signal_id for e in conclusive if e.llr > 0.0]
    neg = [e.signal_id for e in conclusive if e.llr < 0.0]
    if pos and neg:
        conflicts.append(
            f"Conclusive signals disagree: {', '.join(pos)} indicate AI; "
            f"{', '.join(neg)} indicate human/authentic."
        )
    return conflicts


def fuse(
    evidence: Sequence[Evidence],
    *,
    modality: Modality,
    engine_version: str,
    prior_ai: float = 0.5,
    alpha: float = 0.05,
    calibrator: Calibrator | None = None,
    gate: ConformalGate | None = None,
) -> Verdict:
    """Combine ``evidence`` into a single calibrated ``Verdict``.

    ``prior_ai`` is the base rate of AI content before any evidence (domain-configurable).
    ``alpha`` is the target error rate the abstention gate aims for.

    Args:
        evidence: Every signal's evidence.
        modality: The input's modality.
        engine_version: The version to stamp into the verdict.
        prior_ai: The prior probability of AI.
        alpha: The target error rate.
        calibrator: The calibrator; None for the uncalibrated default.
        gate: The abstention gate; None for the dead-band default.

    Returns:
        The verdict.
    """
    active_calibrator: Calibrator = calibrator or IdentityCalibrator()
    active_gate: ConformalGate = gate or DeadbandGate()
    # Coverage is what the GATE delivers, never the runtime alpha — a fitted conformal gate
    # enforces the alpha it was fit at, so sourcing this from alpha would overstate the guarantee.
    coverage = active_gate.coverage(alpha)
    ev = tuple(evidence)
    applicable = [e for e in ev if e.applicable]
    conflicts = detect_conflicts(applicable)

    if not applicable:
        # No signal spoke to this input. Absence is never evidence of "human" — we abstain.
        return Verdict(
            p_ai=prior_ai,
            ci=(0.0, 1.0),
            decision="abstain",
            coverage=coverage,
            modality=modality,
            evidence=ev,
            conflicts=("no applicable signals",),
            engine_version=engine_version,
            prior_ai=prior_ai,
        )

    scored, decisive = split_log_odds(ev, prior_ai=prior_ai)
    p_ai, ci, decision = judge(
        scored,
        decisive,
        prior_ai=prior_ai,
        alpha=alpha,
        calibrator=active_calibrator,
        gate=active_gate,
    )

    if conflicts and decision != "abstain":
        decision = "abstain"  # honesty beats a coin-flip when high-trust signals disagree

    return Verdict(
        p_ai=p_ai,
        ci=ci,
        decision=decision,
        coverage=coverage,
        modality=modality,
        evidence=ev,
        conflicts=tuple(conflicts),
        engine_version=engine_version,
        prior_ai=prior_ai,
    )
