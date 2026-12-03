"""The orchestrator: ingest -> route to a modality's signals -> collect Evidence -> fuse.

This is the thin spine the whole product hangs off. Public entry points are ``detect`` and its
typed siblings (``detect_text`` / ``detect_file`` / ``detect_bytes``). A ``CalibrationArtifact``
(fitted calibrator + abstention gate) is threaded through and stamped into every Verdict.

Which calibration a run uses is decided per input, by ``calibration_for``: the artifact the
caller passed, else the one named by ``BONAFIDE_CALIBRATION``, else the fitted artifact that
ships for the input's modality, else the uncalibrated identity/dead-band fallback. A fitted
artifact is only valid for the signals it was fitted on, so it is used only when the run's
signals are exactly those, at the same versions.
"""

from __future__ import annotations

import json
import os
from functools import cache
from importlib import resources
from pathlib import Path

from ._version import __version__
from .calibration import CalibrationArtifact, default_artifact
from .fusion import FUSION_VERSION, fuse
from .ingest import context_from_bytes, context_from_path, context_from_text
from .signals.base import SignalRegistry, not_applicable
from .signals.profile import TextProfile, active_profile
from .signals.synthid import SynthIdTextSignal, active_watermarks
from .signals.textstats import StatsStore
from .signals.zeroshot import TextEnsemble
from .types import Evidence, InputContext, Modality, SignalTier, Verdict

CALIBRATION_ENV = "BONAFIDE_CALIBRATION"
"""Environment variable naming a fitted calibration artifact to use in place of the bundled one."""


class CalibrationMismatchError(ValueError):
    """A calibration artifact was asked to judge signals or input it was not fitted on."""


def engine_version(artifact: CalibrationArtifact | None = None) -> str:
    """Version string stamped into every Verdict for reproducibility (incl. the calibration).

    Args:
        artifact: The calibration in use; None for the uncalibrated default.

    Returns:
        The version.
    """
    cal = (artifact or default_artifact()).version
    return f"bonafide/{__version__}+fuse-{FUSION_VERSION}+cal-{cal}"


def default_registry(
    *, profile: TextProfile | None = None, stats: StatsStore | None = None
) -> SignalRegistry:
    """The signals wired up by default.

    Grows one adapter per milestone. The zero-shot text detectors are registered whenever a
    fitted profile is available, whether or not the ``[text]`` extra is installed: without
    it they report that they could not run, which is more use than their silent absence.
    A SynthID-Text reader is registered for each watermark ``BONAFIDE_SYNTHID`` configures.
    The provenance signal is offered only when its extra is installed.

    Args:
        profile: The fitted text profile to detect with; None for the active one (the
            bundled profile, or the one ``BONAFIDE_TEXT_PROFILE`` names).
        stats: Saved token statistics for the text detectors to read before running
            their models; None for none.

    Returns:
        The registry.
    """
    registry = SignalRegistry()
    text_profile = profile if profile is not None else active_profile()
    if text_profile is not None:
        for signal in TextEnsemble(text_profile, store=stats).signals():
            registry.register(signal)
    for watermark in active_watermarks():
        registry.register(SynthIdTextSignal(watermark))
    try:
        from .signals.provenance import C2paSignal  # requires the [provenance] extra
    except ImportError:
        pass
    else:
        registry.register(C2paSignal())
    return registry


def fitted_signals(registry: SignalRegistry, modality: Modality) -> dict[str, str]:
    """Name the signals a fused calibration depends on, with their versions.

    Conclusive signals (provenance, a verified watermark) are left out: they apply to few
    inputs and decide those on their own, so a calibration is fitted on the others.

    Args:
        registry: The signals of a run.
        modality: The input's modality.

    Returns:
        The version of each non-conclusive signal for that modality, by signal id.
    """
    return {
        signal.id: signal.version
        for signal in registry.for_modality(modality)
        if signal.tier is not SignalTier.CONCLUSIVE
    }


def calibration_mismatch(
    artifact: CalibrationArtifact, modality: Modality, registry: SignalRegistry
) -> str | None:
    """Say why a calibration artifact does not fit a run, if it does not.

    An artifact that records neither its modality nor its signals cannot be checked and is
    taken as given.

    Args:
        artifact: The calibration artifact.
        modality: The input's modality.
        registry: The signals of the run.

    Returns:
        The reason, or None if the artifact fits.
    """
    fitted_for = artifact.meta.get("modality")
    if fitted_for is not None and fitted_for != modality.value:
        return f"it was fitted on {fitted_for} input, and this input is {modality.value}"
    recorded = artifact.meta.get("signals")
    if recorded is None:
        return None
    current = fitted_signals(registry, modality)
    if dict(recorded) != current:
        was = ", ".join(f"{k} {v}" for k, v in sorted(dict(recorded).items())) or "no signals"
        now = ", ".join(f"{k} {v}" for k, v in sorted(current.items())) or "no signals"
        return f"it was fitted on [{was}], and this run has [{now}]"
    return None


@cache
def bundled_calibration(modality: Modality) -> CalibrationArtifact | None:
    """Load the fitted calibration artifact that ships for a modality.

    Args:
        modality: The modality.

    Returns:
        The artifact, or None if this build ships none for that modality.
    """
    resource = resources.files("bonafide.signals").joinpath(
        f"data/{modality.value}/calibration.json"
    )
    if not resource.is_file():
        return None
    return CalibrationArtifact.from_dict(json.loads(resource.read_text(encoding="utf-8")))


def calibration_for(
    modality: Modality,
    registry: SignalRegistry,
    *,
    explicit: CalibrationArtifact | None = None,
) -> CalibrationArtifact:
    """Choose the calibration for one input.

    In order: the artifact the caller passed; the artifact ``BONAFIDE_CALIBRATION`` names,
    if it was fitted for this modality; the bundled artifact for this modality, if this
    run's signals are the ones it was fitted on; the uncalibrated fallback.

    Args:
        modality: The input's modality.
        registry: The signals of the run.
        explicit: An artifact the caller chose; None for none.

    Returns:
        The calibration artifact to use.

    Raises:
        CalibrationMismatchError: If an artifact the caller or the environment chose does
            not fit this run's signals, or the caller's does not fit this modality.
    """
    if explicit is not None:
        problem = calibration_mismatch(explicit, modality, registry)
        if problem is not None:
            raise CalibrationMismatchError(f"this calibration does not fit: {problem}")
        return explicit
    named = os.environ.get(CALIBRATION_ENV, "").strip()
    if named:
        chosen = CalibrationArtifact.load(Path(named))
        if chosen.meta.get("modality") in (None, modality.value):
            problem = calibration_mismatch(chosen, modality, registry)
            if problem is not None:
                raise CalibrationMismatchError(
                    f"the calibration {CALIBRATION_ENV} names does not fit: {problem}"
                )
            return chosen
    bundled = bundled_calibration(modality)
    if bundled is not None and calibration_mismatch(bundled, modality, registry) is None:
        return bundled
    return default_artifact()


def _run(
    ctx: InputContext,
    *,
    registry: SignalRegistry | None,
    prior_ai: float,
    alpha: float,
    calibration: CalibrationArtifact | None,
) -> Verdict:
    signals = registry or default_registry()
    artifact = calibration_for(ctx.modality, signals, explicit=calibration)
    evidence: list[Evidence] = []
    for signal in signals.for_modality(ctx.modality):
        if signal.applies_to(ctx):
            evidence.append(signal.analyze(ctx))
        else:
            evidence.append(not_applicable(signal, note="out of distribution / not applicable"))
    # A fitted calibrator was trained against log-odds computed at its fit-time prior; using a
    # different prior here would shift inputs off the calibrated scale. So the artifact's recorded
    # prior wins whenever present (the uncalibrated default records none, so the caller's holds).
    effective_prior = artifact.fit_prior if artifact.fit_prior is not None else prior_ai
    return fuse(
        evidence,
        modality=ctx.modality,
        engine_version=engine_version(artifact),
        prior_ai=effective_prior,
        alpha=alpha,
        calibrator=artifact.calibrator,
        gate=artifact.gate,
    )


def detect_text(
    text: str,
    *,
    prior_ai: float = 0.5,
    alpha: float = 0.05,
    registry: SignalRegistry | None = None,
    calibration: CalibrationArtifact | None = None,
) -> Verdict:
    """Detect on a raw text string.

    Args:
        text: The text.
        prior_ai: The prior probability of AI. A fitted calibration keeps the prior it
            was fitted at and ignores this.
        alpha: The target error rate for the abstention gate. A fitted gate keeps the
            rate it was fitted at and ignores this.
        registry: The signals to run; None for the default ones.
        calibration: The fitted artifact; None lets `calibration_for` choose.

    Returns:
        The verdict.
    """
    return _run(
        context_from_text(text),
        registry=registry,
        prior_ai=prior_ai,
        alpha=alpha,
        calibration=calibration,
    )


def detect_bytes(
    data: bytes,
    *,
    path: str | None = None,
    prior_ai: float = 0.5,
    alpha: float = 0.05,
    registry: SignalRegistry | None = None,
    calibration: CalibrationArtifact | None = None,
) -> Verdict:
    """Detect on raw bytes (modality is sniffed; ``path`` helps the sniffer).

    Args:
        data: The bytes.
        path: The file's name, if known.
        prior_ai: The prior probability of AI. A fitted calibration keeps the prior it
            was fitted at and ignores this.
        alpha: The target error rate for the abstention gate. A fitted gate keeps the
            rate it was fitted at and ignores this.
        registry: The signals to run; None for the default ones.
        calibration: The fitted artifact; None lets `calibration_for` choose.

    Returns:
        The verdict.
    """
    return _run(
        context_from_bytes(data, path=path),
        registry=registry,
        prior_ai=prior_ai,
        alpha=alpha,
        calibration=calibration,
    )


def detect_file(
    path: str | Path,
    *,
    prior_ai: float = 0.5,
    alpha: float = 0.05,
    registry: SignalRegistry | None = None,
    calibration: CalibrationArtifact | None = None,
) -> Verdict:
    """Detect on a file, read from disk.

    Args:
        path: The file.
        prior_ai: The prior probability of AI. A fitted calibration keeps the prior it
            was fitted at and ignores this.
        alpha: The target error rate for the abstention gate. A fitted gate keeps the
            rate it was fitted at and ignores this.
        registry: The signals to run; None for the default ones.
        calibration: The fitted artifact; None lets `calibration_for` choose.

    Returns:
        The verdict.
    """
    return _run(
        context_from_path(path),
        registry=registry,
        prior_ai=prior_ai,
        alpha=alpha,
        calibration=calibration,
    )


def detect(
    source: str | Path,
    *,
    prior_ai: float = 0.5,
    alpha: float = 0.05,
    registry: SignalRegistry | None = None,
    calibration: CalibrationArtifact | None = None,
) -> Verdict:
    """Convenience entry point: treat ``source`` as a file if it exists on disk, else as text.

    Args:
        source: A path, or text.
        prior_ai: The prior probability of AI. A fitted calibration keeps the prior it
            was fitted at and ignores this.
        alpha: The target error rate for the abstention gate. A fitted gate keeps the
            rate it was fitted at and ignores this.
        registry: The signals to run; None for the default ones.
        calibration: The fitted artifact; None lets `calibration_for` choose.

    Returns:
        The verdict.
    """
    try:
        is_file = Path(source).is_file()
    except OSError:
        is_file = False
    if is_file:
        return detect_file(
            source, prior_ai=prior_ai, alpha=alpha, registry=registry, calibration=calibration
        )
    return detect_text(
        str(source), prior_ai=prior_ai, alpha=alpha, registry=registry, calibration=calibration
    )
