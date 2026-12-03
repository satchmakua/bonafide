"""Core domain types — the contract the whole engine is built around (DESIGN.md §4).

Two rules make everything else work:

1. A detector never returns a bare boolean or an uncalibrated score. It returns an
   ``Evidence`` record: a log-likelihood-ratio toward AI plus a reliability weight.
2. A ``Verdict`` lists *every* signal that ran — including the ones that didn't
   apply — so the answer is always fully explainable and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Modality(StrEnum):
    """The kind of media an input is. Text + image ship in v1; audio/video are planned.

    Attributes:
        TEXT: Text.
        IMAGE: Images.
        AUDIO: Audio (planned).
        VIDEO: Video (planned).
    """

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class SignalTier(StrEnum):
    """How much a signal is trusted, in principle. Drives default reliability + conflict logic.

    Attributes:
        CONCLUSIVE: Cryptographic provenance, or a verified watermark.
        STRONG: A supervised detector, in distribution.
        WEAK: A zero-shot, heuristic or stylometric detector.
        CONTEXT: Metadata hints; never decisive.
    """

    CONCLUSIVE = "conclusive"  # cryptographic provenance, verified watermark
    STRONG = "strong"  # supervised detector, in-distribution
    WEAK = "weak"  # zero-shot / heuristic / stylometric
    CONTEXT = "context"  # metadata hints — never decisive


Decision = Literal["ai", "human", "abstain"]


class Evidence(BaseModel):
    """One signal's contribution toward the verdict.

    ``llr`` is a log-likelihood-ratio: ``log[ p(evidence | AI) / p(evidence | human) ]``.
    Positive leans AI, negative leans human, zero is neutral. ``reliability`` (0..1) is how
    much we trust this signal *for this input* — the out-of-distribution guard drives it to 0.

    Attributes:
        model_config: Pydantic settings: evidence is immutable.
        signal_id: The signal that produced it.
        applicable: Whether the signal applied to this input.
        llr: The log-likelihood ratio.
        reliability: How much the signal is trusted for this input, 0 to 1.
        tier: The signal's trust tier.
        detail: What the signal found, for the evidence trail.
        model_version: The signal's version.
    """

    model_config = ConfigDict(frozen=True)

    signal_id: str
    applicable: bool
    llr: float = 0.0
    reliability: float = Field(default=0.0, ge=0.0, le=1.0)
    tier: SignalTier = SignalTier.WEAK
    detail: dict[str, Any] = Field(default_factory=dict)
    model_version: str = "unversioned"

    @property
    def contribution(self) -> float:
        """Signed weight this signal adds to the fused log-odds (0 when not applicable)."""
        return self.reliability * self.llr if self.applicable else 0.0


class Verdict(BaseModel):
    """The fused, calibrated answer — plus the full evidence trail behind it.

    Attributes:
        model_config: Pydantic settings: a verdict is immutable.
        p_ai: The calibrated probability the input is AI-generated.
        ci: The interval around it, low and high.
        decision: ai, human or abstain.
        coverage: The coverage the abstention gate delivers.
        modality: The input's modality.
        evidence: Every signal's evidence, applicable or not.
        engine_version: The engine and calibration that produced it.
        conflicts: Conflicts between high-trust signals; any forces abstain.
        prior_ai: The prior probability of AI the evidence was added to. A fitted
            calibration keeps the prior it was fitted at, so this can differ from the
            prior a caller asked for.
    """

    model_config = ConfigDict(frozen=True)

    p_ai: float
    ci: tuple[float, float]
    decision: Decision
    coverage: float
    modality: Modality
    evidence: tuple[Evidence, ...]
    engine_version: str
    conflicts: tuple[str, ...] = ()
    prior_ai: float = 0.5


@dataclass(frozen=True)
class InputContext:
    """The normalized input handed to signals. Internal carrier — not serialized.

    Attributes:
        modality: The input's modality.
        text: The text, for text input.
        data: The raw bytes, if any.
        path: The file's name, if known.
        mime: The MIME type, if known.
        meta: Anything else a signal may use.
    """

    modality: Modality
    text: str | None = None
    data: bytes | None = None
    path: str | None = None
    mime: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
