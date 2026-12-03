"""FastAPI service exposing the engine over HTTP.

Run: ``uv run uvicorn bonafide.service.app:app --reload``. Interactive docs at ``/docs``.

The service detects with the same defaults as the CLI: the bundled text profile and the
fitted calibration that ships with it, or the ones ``BONAFIDE_TEXT_PROFILE`` and
``BONAFIDE_CALIBRATION`` name. The text detectors load their models on the first text
request, which therefore takes longer than the rest.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from .._version import __version__
from ..calibration import SplitConformalGate
from ..engine import (
    CalibrationMismatchError,
    calibration_for,
    default_registry,
    detect_bytes,
    detect_text,
    engine_version,
)
from ..types import Modality, Verdict

app = FastAPI(
    title="Bonafide",
    version=__version__,
    description="Calibrated, provenance-first detection of AI-generated media.",
)

# An endpoint's docstring is its OpenAPI description. FastAPI cuts that text at a form
# feed (\f), so each one's Args/Returns/Raises sections sit after one, out of the API
# docs; a raw string can't hold a form feed, hence their `noqa: D301`.

# Uvicorn/Starlette impose no body-size limit; an unbounded read() of an attacker-sized
# upload exhausts memory. Generous for any single image or text asset.
MAX_UPLOAD_BYTES = 64 * 2**20

# The modalities with detectors today; `/calibration` reports on each.
_MODALITIES = (Modality.TEXT, Modality.IMAGE)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Report that the service is up, and which version is running.

    \f
    Returns:
        The status and the package version.
    """  # noqa: D301
    return {"status": "ok", "version": __version__}


@app.get("/signals")
def signals() -> list[dict[str, object]]:
    """List the registered detection signals and their versions.

    \f
    Returns:
        Each signal's id, tier, modalities and version.
    """  # noqa: D301
    return [
        {
            "id": s.id,
            "tier": s.tier.value,
            "modalities": sorted(m.value for m in s.modalities),
            "version": s.version,
        }
        for s in default_registry().signals
    ]


@app.get("/calibration")
def calibration() -> dict[str, dict[str, object]]:
    """Report the calibration each kind of input is judged with.

    \f
    Returns:
        Per modality: the engine version a verdict will carry, whether the calibration
        is a fitted one, the coverage its abstention gate guarantees (null for the
        unfitted fallback, which guarantees none), and the prior it is fixed at (null
        if the caller's prior applies).

    Raises:
        HTTPException: 500 if the calibration this deployment is configured with does
            not fit its signals.
    """  # noqa: D301
    registry = default_registry()
    report: dict[str, dict[str, object]] = {}
    for modality in _MODALITIES:
        try:
            artifact = calibration_for(modality, registry)
        except CalibrationMismatchError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        gate = artifact.gate
        fitted = isinstance(gate, SplitConformalGate)
        report[modality.value] = {
            "engine": engine_version(artifact),
            "fitted": fitted,
            "coverage": gate.coverage(0.0) if fitted else None,
            "prior_ai": artifact.fit_prior,
        }
    return report


@app.post("/detect")
async def detect_endpoint(
    text: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
    prior: Annotated[float, Form()] = 0.5,
    alpha: Annotated[float, Form()] = 0.05,
) -> Verdict:
    """Analyze either a ``text`` field or an uploaded ``file`` and return a Verdict.

    \f
    Args:
        text: The text to analyze.
        file: A file to analyze instead, up to ``MAX_UPLOAD_BYTES``.
        prior: The prior probability of AI. A fitted calibration keeps its own; the
            verdict's ``prior_ai`` says which was used.
        alpha: The target error rate for the abstention gate. A fitted gate keeps its own.

    Returns:
        The verdict.

    Raises:
        HTTPException: 413 if the file is over the upload limit, 422 if neither a text
            nor a file was given, 500 if the calibration this deployment is configured
            with does not fit its signals.
    """  # noqa: D301
    # Detection is blocking work (the text detectors run two language models), so it runs
    # on a worker thread and the event loop stays free for other requests.
    try:
        if file is not None:
            data = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {MAX_UPLOAD_BYTES // 2**20} MiB upload limit.",
                )
            return await run_in_threadpool(
                detect_bytes, data, path=file.filename, prior_ai=prior, alpha=alpha
            )
        if text is not None:
            return await run_in_threadpool(detect_text, text, prior_ai=prior, alpha=alpha)
    except CalibrationMismatchError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    raise HTTPException(status_code=422, detail="Provide either a 'text' field or a 'file' upload.")
