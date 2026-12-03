"""Calibration + abstention: turn a fused log-odds into an honest probability and decision.

This module is **inference only** and pure-Python (no numpy) so it stays a zero-heavy-dep core
that ``fusion.py`` can import. Fitting the calibrators/gates from labeled data lives in
``training.py`` (also pure Python); the fitted objects serialize to JSON and load back here.
Everything is a monotone function of the fused log-odds ``L``:

- ``Calibrator``    maps ``L`` to a calibrated probability (identity/sigmoid, Platt, or isotonic).
- ``ConformalGate`` decides ai / human / abstain (a dead-band, or split-conformal with a
  distribution-free, class-conditional coverage guarantee).

Conformal works on ANY nonconformity score, so we score directly on ``L`` (``s_ai = -L``,
``s_human = +L``) — no dependence on the calibrator, which keeps the two orthogonal.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ._version import __version__
from .types import Decision

INF = float("inf")

CI_CONFIDENCE = 0.90
"""The confidence level of the interval a fitted calibrator reports around ``p_ai``."""

CI_Z = 1.6448536269514722
"""The normal quantile for a two-sided interval at ``CI_CONFIDENCE``."""


def logit(p: float) -> float:
    """Inverse sigmoid, clamped away from 0/1 to keep the log-odds finite.

    Args:
        p: A probability.

    Returns:
        Its log-odds.
    """
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    """Numerically stable logistic function.

    Args:
        x: A log-odds.

    Returns:
        Its probability.
    """
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _encode_threshold(value: float) -> float | None:
    """+inf ('always include this class') -> JSON null, so the artifact stays valid JSON.

    ``json.dumps`` would otherwise emit the bare token ``Infinity``, which Python accepts but is
    invalid per the JSON spec and rejected by strict parsers (jq, other languages, validators).

    Args:
        value: A fitted threshold.

    Returns:
        The threshold, or None for +inf.
    """
    return None if math.isinf(value) else value


def _decode_threshold(value: float | None) -> float:
    return math.inf if value is None else float(value)


def _interp(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    """Piecewise-linear interpolation over a sorted table, clamped at both ends.

    Args:
        x: Where to read the table.
        xs: The table's sorted breakpoints.
        ys: The value at each breakpoint.

    Returns:
        The interpolated value.
    """
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    if x1 == x0:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


class Calibrator(Protocol):
    """Maps a fused log-odds to a calibrated probability + an interval."""

    @property
    def version(self) -> str:
        """The calibrator's version, stamped into every Verdict."""
        ...

    def probability(self, log_odds: float) -> float:
        """Map a fused log-odds to a calibrated probability of AI.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The probability.
        """
        ...

    def interval(self, log_odds: float) -> tuple[float, float]:
        """Map a fused log-odds to an interval around its calibrated probability.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The interval's low and high probabilities.
        """
        ...

    def to_dict(self) -> dict[str, Any]:
        """The calibrator as JSON-ready data, for a calibration artifact.

        Returns:
            Its kind and fitted parameters.
        """
        ...


class ConformalGate(Protocol):
    """Decides ai / human / abstain from a fused log-odds at a target error rate ``alpha``."""

    @property
    def version(self) -> str:
        """The gate's version, stamped into every Verdict."""
        ...

    def decide(self, log_odds: float, alpha: float) -> Decision:
        """Decide ai, human or abstain for a fused log-odds.

        Args:
            log_odds: The fused log-odds.
            alpha: The target error rate; a fitted gate uses the one it was fit at.

        Returns:
            The decision.
        """
        ...

    def coverage(self, alpha: float) -> float:
        """The coverage the gate actually delivers.

        It comes from the gate, never the runtime alpha, so a reported guarantee can never
        overstate what the gate enforces.

        Args:
            alpha: The runtime target error rate.

        Returns:
            The coverage, as a probability.
        """
        ...

    def to_dict(self) -> dict[str, Any]:
        """The gate as JSON-ready data, for a calibration artifact.

        Returns:
            Its kind and fitted parameters.
        """
        ...


# --- Calibrators ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityCalibrator:
    """Default: ``p = sigmoid(L)``, with a fixed-width interval in log-odds space.

    Honest but uncalibrated — used until a fitted calibrator is available. The engine falls
    back to this whenever no calibration artifact is loaded.

    Attributes:
        ci_margin: Half the interval's width, in log-odds.
        version: The calibrator's version.
    """

    ci_margin: float = 1.0
    version: str = "identity-v0"

    def probability(self, log_odds: float) -> float:
        """The logistic of the log-odds, uncalibrated.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The probability.
        """
        return sigmoid(log_odds)

    def interval(self, log_odds: float) -> tuple[float, float]:
        """The logistic of the log-odds `ci_margin` either side.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The interval's low and high probabilities.
        """
        return (sigmoid(log_odds - self.ci_margin), sigmoid(log_odds + self.ci_margin))

    def to_dict(self) -> dict[str, Any]:
        """The calibrator as JSON-ready data.

        Returns:
            Its kind, margin and version.
        """
        return {"kind": "identity", "ci_margin": self.ci_margin, "version": self.version}


@dataclass(frozen=True)
class PlattCalibrator:
    """Temperature/Platt scaling: ``p = sigmoid(a * L + b)`` with a scalar slope + bias.

    Fit by ``training.fit_platt``, which also records ``cov``: the covariance of the fitted
    ``(a, b)``. From it the calibrator reports the standard interval for a logistic fit,
    ``a * L + b`` give or take ``CI_Z`` standard errors, which is narrow where the fit had
    many examples and widens away from them. It covers the sampling error of the two
    fitted numbers. It does not cover a calibration curve that is not logistic in shape;
    with enough examples the isotonic calibrator makes no such assumption.

    A calibrator without ``cov`` (written before it existed, or built by hand) reads a
    fixed ``ci_halfwidth`` either side instead.

    Attributes:
        a: The fitted slope.
        b: The fitted bias.
        ci_halfwidth: The fallback interval's half-width, in scaled log-odds.
        version: The calibrator's version.
        cov: The variance of ``a``, the covariance of ``a`` and ``b``, and the variance
            of ``b``; empty if not fitted.
    """

    a: float
    b: float
    ci_halfwidth: float = 1.0
    version: str = "platt-v1"
    cov: tuple[float, ...] = ()

    def probability(self, log_odds: float) -> float:
        """The logistic of the scaled log-odds.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The probability.
        """
        return sigmoid(self.a * log_odds + self.b)

    def interval(self, log_odds: float) -> tuple[float, float]:
        """The confidence interval of the fitted probability at these log-odds.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The interval's low and high probabilities. Without a fitted covariance, the
            logistic of the scaled log-odds `ci_halfwidth` either side.
        """
        center = self.a * log_odds + self.b
        half = self.ci_halfwidth
        if len(self.cov) == 3:
            var_a, cov_ab, var_b = self.cov
            variance = log_odds * log_odds * var_a + 2.0 * log_odds * cov_ab + var_b
            half = CI_Z * math.sqrt(max(variance, 0.0))
        return (sigmoid(center - half), sigmoid(center + half))

    def to_dict(self) -> dict[str, Any]:
        """The calibrator as JSON-ready data.

        Returns:
            Its kind, fitted parameters and version, and the covariance if fitted.
        """
        data: dict[str, Any] = {
            "kind": "platt",
            "a": self.a,
            "b": self.b,
            "ci_halfwidth": self.ci_halfwidth,
            "version": self.version,
        }
        if self.cov:
            data["cov"] = list(self.cov)
        return data


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Isotonic (monotone, non-parametric) calibration: a fitted step/interpolation table.

    ``xs`` are sorted log-odds breakpoints, ``ys`` the calibrated probabilities (non-decreasing).
    Fit by ``training.fit_isotonic`` (pool-adjacent-violators). Inference is a pure-Python
    interpolation, so no numpy is needed at runtime.

    A fit also records ``lo`` and ``hi``: at each breakpoint, a confidence interval for the
    share of AI among calibration examples scored like it. That is the interval a Verdict
    reports. A table without them (written before they existed, or built by hand) falls
    back to reading ``ys`` a fixed ``ci_halfwidth`` either side.

    Attributes:
        xs: The sorted log-odds breakpoints.
        ys: The calibrated probability at each breakpoint, non-decreasing.
        ci_halfwidth: The fallback interval's half-width, in log-odds.
        version: The calibrator's version.
        lo: The interval's lower bound at each breakpoint; empty if not fitted.
        hi: The interval's upper bound at each breakpoint; empty if not fitted.
    """

    xs: tuple[float, ...]
    ys: tuple[float, ...]
    ci_halfwidth: float = 1.0
    version: str = "isotonic-v1"
    lo: tuple[float, ...] = ()
    hi: tuple[float, ...] = ()

    def probability(self, log_odds: float) -> float:
        """Read the calibrated probability off the table.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The probability.
        """
        return _interp(log_odds, self.xs, self.ys)

    def interval(self, log_odds: float) -> tuple[float, float]:
        """Read the fitted confidence interval off the table.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The interval's low and high probabilities. Without fitted bounds, the
            calibrated probabilities `ci_halfwidth` either side of the log-odds.
        """
        if self.lo and self.hi:
            return (_interp(log_odds, self.xs, self.lo), _interp(log_odds, self.xs, self.hi))
        return (
            _interp(log_odds - self.ci_halfwidth, self.xs, self.ys),
            _interp(log_odds + self.ci_halfwidth, self.xs, self.ys),
        )

    def to_dict(self) -> dict[str, Any]:
        """The calibrator as JSON-ready data.

        Returns:
            Its kind, table and version, and the interval bounds if fitted.
        """
        data: dict[str, Any] = {
            "kind": "isotonic",
            "xs": list(self.xs),
            "ys": list(self.ys),
            "ci_halfwidth": self.ci_halfwidth,
            "version": self.version,
        }
        if self.lo and self.hi:
            data["lo"] = list(self.lo)
            data["hi"] = list(self.hi)
        return data


def calibrator_from_dict(data: dict[str, Any]) -> Calibrator:
    """Rebuild a calibrator from its `to_dict` data.

    Args:
        data: The data, with its ``kind``.

    Returns:
        The calibrator.

    Raises:
        ValueError: If the kind is unknown.
    """
    kind = data["kind"]
    if kind == "identity":
        return IdentityCalibrator(ci_margin=data["ci_margin"], version=data["version"])
    if kind == "platt":
        return PlattCalibrator(
            a=data["a"],
            b=data["b"],
            ci_halfwidth=data["ci_halfwidth"],
            version=data["version"],
            cov=tuple(data.get("cov", ())),
        )
    if kind == "isotonic":
        return IsotonicCalibrator(
            xs=tuple(data["xs"]),
            ys=tuple(data["ys"]),
            ci_halfwidth=data["ci_halfwidth"],
            version=data["version"],
            lo=tuple(data.get("lo", ())),
            hi=tuple(data.get("hi", ())),
        )
    raise ValueError(f"unknown calibrator kind: {kind!r}")


# --- Abstention gates ----------------------------------------------------------------------


@dataclass(frozen=True)
class DeadbandGate:
    """Default: abstain when the fused log-odds sits inside a dead-band around zero.

    Honest (it abstains on weak evidence) but with no coverage guarantee. Replaced by
    ``SplitConformalGate`` once a calibration set is available.

    Attributes:
        deadband: The half-width of the band, in log-odds.
        version: The gate's version.
    """

    deadband: float = 1.0
    version: str = "deadband-v0"

    def decide(self, log_odds: float, alpha: float) -> Decision:
        """Abstain inside the band; otherwise the sign decides.

        Args:
            log_odds: The fused log-odds.
            alpha: Not used: the band is fixed.

        Returns:
            The decision.
        """
        if abs(log_odds) < self.deadband:
            return "abstain"
        return "ai" if log_odds > 0.0 else "human"

    def coverage(self, alpha: float) -> float:
        """The nominal coverage ``1 - alpha``: this gate carries no formal guarantee.

        Args:
            alpha: The runtime target error rate.

        Returns:
            The nominal coverage.
        """
        return 1.0 - alpha  # a nominal target only — this gate carries no formal guarantee

    def to_dict(self) -> dict[str, Any]:
        """The gate as JSON-ready data.

        Returns:
            Its kind, band and version.
        """
        return {"kind": "deadband", "deadband": self.deadband, "version": self.version}


@dataclass(frozen=True)
class SplitConformalGate:
    """Split-conformal abstention with a class-conditional (Mondrian) coverage guarantee.

    Fit by ``training.fit_conformal_gate`` at a target error rate ``alpha`` (baked in). Scores
    are nonconformities on the log-odds: ``s_ai = -L`` and ``s_human = +L``. A class is included
    in the prediction set when its score is at or below that class's fitted quantile:

        ai in C(x)     iff  -L <= q_ai      (i.e. L >= -q_ai)
        human in C(x)  iff  +L <= q_human   (i.e. L <=  q_human)

    A singleton set yields that label; an ambiguous ({ai, human}) or empty set yields abstain.
    Guarantee (exchangeability): for each class, P(true label in C) >= 1 - alpha.

    Attributes:
        q_ai: The fitted quantile of the ai class's nonconformity.
        q_human: The fitted quantile of the human class's nonconformity.
        alpha: The error rate the gate was fit at.
        version: The gate's version.
    """

    q_ai: float
    q_human: float
    alpha: float
    version: str = "split-conformal-v1"

    def predict_set(self, log_odds: float) -> frozenset[str]:
        """The conformal prediction set — the classes whose nonconformity is within tolerance.

        Args:
            log_odds: The fused log-odds.

        Returns:
            The classes in the set: ai, human, both or neither.
        """
        members = set()
        if -log_odds <= self.q_ai:
            members.add("ai")
        if log_odds <= self.q_human:
            members.add("human")
        return frozenset(members)

    def decide(self, log_odds: float, alpha: float) -> Decision:
        """Decide from the prediction set: a singleton decides, anything else abstains.

        Args:
            log_odds: The fused log-odds.
            alpha: Not used: the gate keeps the alpha it was fit at.

        Returns:
            The decision.
        """
        members = self.predict_set(log_odds)
        if members == {"ai"}:
            return "ai"
        if members == {"human"}:
            return "human"
        return "abstain"  # both classes plausible, or neither

    def coverage(self, alpha: float) -> float:
        # The guarantee is baked into the fitted thresholds at self.alpha; the runtime alpha is
        # irrelevant (decide ignores it too), so reporting 1 - self.alpha can never overstate it.
        """The coverage the gate was fit to: ``1 - alpha`` at its own alpha.

        Args:
            alpha: Not used, so the guarantee is never overstated.

        Returns:
            The coverage.
        """
        return 1.0 - self.alpha

    def to_dict(self) -> dict[str, Any]:
        """The gate as JSON-ready data, +inf thresholds as null.

        Returns:
            Its kind, thresholds, alpha and version.
        """
        return {
            "kind": "split-conformal",
            "q_ai": _encode_threshold(self.q_ai),
            "q_human": _encode_threshold(self.q_human),
            "alpha": self.alpha,
            "version": self.version,
        }


def gate_from_dict(data: dict[str, Any]) -> ConformalGate:
    """Rebuild a gate from its `to_dict` data.

    Args:
        data: The data, with its ``kind``.

    Returns:
        The gate.

    Raises:
        ValueError: If the kind is unknown.
    """
    kind = data["kind"]
    if kind == "deadband":
        return DeadbandGate(deadband=data["deadband"], version=data["version"])
    if kind == "split-conformal":
        return SplitConformalGate(
            q_ai=_decode_threshold(data["q_ai"]),
            q_human=_decode_threshold(data["q_human"]),
            alpha=data["alpha"],
            version=data["version"],
        )
    raise ValueError(f"unknown gate kind: {kind!r}")


# --- Artifact: a calibrator + gate + provenance, serialized to one JSON file ---------------


@dataclass(frozen=True)
class CalibrationArtifact:
    """A fitted calibrator + abstention gate, plus the provenance to make a Verdict auditable.

    Saved to / loaded from a single JSON file. The ``fingerprint`` is a content hash of the
    fitted parameters, stamped into the engine version so two runs with different calibration
    can never look identical.

    Attributes:
        calibrator: Maps log-odds to probabilities.
        gate: Decides ai, human or abstain.
        meta: Provenance: the corpus, the prior it was fit at, and the like.
    """

    calibrator: Calibrator
    gate: ConformalGate
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def fit_prior(self) -> float | None:
        """The prior_ai the log-odds were calibrated at, if recorded — locked in at inference."""
        value = self.meta.get("prior_ai")
        return float(value) if value is not None else None

    @property
    def fingerprint(self) -> str:
        # Prior is included: the same calibrator/gate fit at a different prior is a different
        # calibration (the log-odds scale shifts), so it must get a distinct fingerprint.
        """A 12-hex content hash of the fitted calibrator, gate and prior."""
        payload = json.dumps(
            {
                "calibrator": self.calibrator.to_dict(),
                "gate": self.gate.to_dict(),
                "prior_ai": self.fit_prior,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @property
    def version(self) -> str:
        """The calibrator's and gate's versions plus the fingerprint, for the engine version."""
        return f"{self.calibrator.version}+{self.gate.version}+fit/{self.fingerprint}"

    def to_dict(self) -> dict[str, Any]:
        """The artifact as JSON-ready data, with the version of Bonafide that wrote it.

        Returns:
            The data.
        """
        return {
            "bonafide_version": __version__,
            "calibrator": self.calibrator.to_dict(),
            "gate": self.gate.to_dict(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationArtifact:
        """Rebuild an artifact from its `to_dict` data.

        Args:
            data: The data.

        Returns:
            The artifact.
        """
        return cls(
            calibrator=calibrator_from_dict(data["calibrator"]),
            gate=gate_from_dict(data["gate"]),
            meta=data.get("meta", {}),
        )

    def save(self, path: str | Path) -> None:
        """Write the artifact as JSON.

        Args:
            path: Where to write.
        """
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CalibrationArtifact:
        """Read an artifact written by `save`.

        Args:
            path: The JSON file.

        Returns:
            The artifact.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def default_artifact() -> CalibrationArtifact:
    """The uncalibrated fallback used until a fitted artifact is trained and shipped.

    Returns:
        The identity calibrator with the dead-band gate.
    """
    return CalibrationArtifact(
        calibrator=IdentityCalibrator(),
        gate=DeadbandGate(),
        meta={"note": "uncalibrated default (identity + dead-band)"},
    )
