"""``bonafide`` command-line interface — the first way to drive the engine by hand.

``detect`` is the everyday command. The rest reproduce the fit behind it, in order:
``score`` runs the scoring models over a labeled corpus and saves each text's token
statistics; ``fit-profile`` fits the text detectors' score links from them; ``fit`` fits the
fused calibration and abstention gate; ``eval`` measures the result on held-out text.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import typer

from .calibration import CalibrationArtifact
from .engine import (
    CalibrationMismatchError,
    default_registry,
    detect_file,
    detect_text,
    fitted_signals,
)
from .report import format_verdict
from .signals.base import SignalRegistry
from .signals.profile import PAIRS, ModelPair, TextProfile, active_profile
from .signals.textstats import StatsStore
from .types import Modality

# A command's docstring is its --help text. Typer cuts that text at a form feed (\f),
# so each command's Args and Raises sections sit after one, out of --help. A raw
# string can't hold a form feed (hence `noqa: D301`). In a one-paragraph docstring
# a blank line before the form feed would show as an empty paragraph, so it sits
# right under the summary, which Ruff then reads as one with it (hence D205, D415).
app = typer.Typer(
    add_completion=False,
    help="Bonafide - calibrated, provenance-first AI-content detection.",
)

_PROFILE_HELP = "Fitted text profile (JSON) to use in place of the bundled one."
_STATS_HELP = "Saved token statistics (JSONL) to read in place of running the models."
_SPLIT_HELP = "Use only this split of the corpus."


@app.callback()
def _root() -> None:
    """Group callback (Typer collapses a lone command to the root; this keeps subcommands named)."""


def _registry(profile: Path | None, stats: Path | None) -> SignalRegistry:
    """Build a run's signals from the ``--profile`` and ``--stats`` options.

    Args:
        profile: A fitted text profile to use; None for the active one.
        stats: Saved token statistics to read; None for none.

    Returns:
        The registry.
    """
    return default_registry(
        profile=TextProfile.load(profile) if profile is not None else None,
        stats=StatsStore(stats) if stats is not None else None,
    )


def _pair(name: str | None) -> ModelPair:
    """Resolve the ``--pair`` option to a model pair.

    Args:
        name: A pair's name; None for the active text profile's pair.

    Returns:
        The model pair.

    Raises:
        typer.BadParameter: If the name is unknown, or no name is given and no text
            profile is active.
    """
    if name is None:
        profile = active_profile()
        if profile is None:
            raise typer.BadParameter(
                f"no text profile is active; name a model pair with --pair ({', '.join(PAIRS)})"
            )
        return profile.pair
    if name not in PAIRS:
        raise typer.BadParameter(f"unknown model pair {name!r}; known pairs: {', '.join(PAIRS)}")
    return PAIRS[name]


def _progress(label: str, *, every: float = 30.0) -> Callable[[int, int], None]:
    """Make a progress callback that prints a line to stderr now and then.

    Args:
        label: What is being counted.
        every: The fewest seconds between lines.

    Returns:
        The callback, taking the count done and the total.
    """
    started = time.monotonic()
    last = [started]

    def report(done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - last[0] < every:
            return
        last[0] = now
        rate = done / max(now - started, 1e-9)
        minutes = (total - done) / rate / 60.0 if rate > 0.0 else 0.0
        typer.echo(
            f"  {label}: {done}/{total}  ({rate:.1f}/s, about {minutes:.0f} min left)", err=True
        )

    return report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@app.command()
def detect(
    source: str = typer.Argument(..., help="Path to a file to analyze (or raw text with --text)."),
    text: bool = typer.Option(False, "--text", "-t", help="Treat SOURCE as raw text, not a path."),
    prior: float = typer.Option(0.5, help="Prior probability of AI, in (0, 1)."),
    alpha: float = typer.Option(0.05, help="Target error rate for the abstention gate."),
    calibration: Path | None = typer.Option(
        None, "--calibration", "-c", help="Path to a fitted calibration artifact (JSON)."
    ),
    profile: Path | None = typer.Option(None, "--profile", "-p", help=_PROFILE_HELP),
    as_json: bool = typer.Option(False, "--json", help="Emit the raw Verdict as JSON."),
) -> None:
    """Analyze SOURCE and print a calibrated verdict with its evidence trail.
    \f

    Args:
        source: Path to a file to analyze (or raw text with --text).
        text: Treat SOURCE as raw text, not a path.
        prior: Prior probability of AI, in (0, 1).
        alpha: Target error rate for the abstention gate.
        calibration: Path to a fitted calibration artifact (JSON).
        profile: Fitted text profile (JSON) to use in place of the bundled one.
        as_json: Emit the raw Verdict as JSON.

    Raises:
        typer.BadParameter: If the calibration artifact does not fit the signals or the
            kind of input it is used with.
    """  # noqa: D205, D301, D415
    artifact = CalibrationArtifact.load(calibration) if calibration is not None else None
    registry = _registry(profile, None) if profile is not None else None
    try:
        if text or not Path(source).is_file():
            verdict = detect_text(
                source, prior_ai=prior, alpha=alpha, calibration=artifact, registry=registry
            )
        else:
            verdict = detect_file(
                source, prior_ai=prior, alpha=alpha, calibration=artifact, registry=registry
            )
    except CalibrationMismatchError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if as_json:
        # ensure_ascii (the json default) keeps redirected stdout safe on Windows cp1252,
        # where pydantic's model_dump_json would emit raw non-ASCII and raise.
        typer.echo(json.dumps(verdict.model_dump(mode="json"), indent=2))
    else:
        typer.echo(format_verdict(verdict))
    if verdict.prior_ai != prior:
        typer.echo(
            f"note: --prior {prior:g} was not applied; the calibration in use was fitted at "
            f"a prior of {verdict.prior_ai:g} and keeps it.",
            err=True,
        )


@app.command()
def score(
    corpus: Path = typer.Argument(..., help="Labeled JSONL corpus: {text, label, ...}."),
    stats: Path = typer.Option(..., "--stats", "-s", help="Statistics file (JSONL) to add to."),
    pair: str | None = typer.Option(
        None, help="Model pair to score with (default: the active text profile's)."
    ),
    split: str | None = typer.Option(None, help=_SPLIT_HELP),
) -> None:
    """Run the scoring models over a corpus and save each text's token statistics.
    \f

    Needs the ``[text]`` extra. Texts already in the statistics file are skipped, so a
    stopped run picks up where it left off.

    Args:
        corpus: Labeled JSONL corpus: {text, label, ...}.
        stats: Statistics file (JSONL) to add to.
        pair: Model pair to score with (default: the active text profile's).
        split: Use only this split of the corpus.

    Raises:
        typer.BadParameter: If the scoring models cannot be loaded.
    """  # noqa: D205, D301, D415
    from .eval import load_corpus
    from .signals.zeroshot import load_scorer, score_into

    chosen = _pair(pair)
    examples = load_corpus(corpus, split=split)
    store = StatsStore(stats)
    try:
        scorer = load_scorer(chosen)
    except RuntimeError as exc:
        raise typer.BadParameter(f"cannot load the scoring models: {exc}") from exc
    typer.echo(f"Scoring {len(examples)} texts with {chosen.id} on {scorer.compute}", err=True)
    added = score_into(store, scorer, [ex.text for ex in examples], progress=_progress("scored"))
    typer.echo(f"Scored {added} new texts of {len(examples)} -> {stats}")


@app.command(name="fit-profile")
def fit_profile_cmd(
    corpus: Path = typer.Argument(..., help="Labeled JSONL corpus: {text, label, ...}."),
    stats: Path = typer.Option(..., "--stats", "-s", help="Statistics file from `score`."),
    out: Path = typer.Option(Path("profile.json"), "--out", "-o", help="Profile output path."),
    pair: str | None = typer.Option(
        None, help="Model pair the statistics came from (default: the active text profile's)."
    ),
    split: str | None = typer.Option(None, help=_SPLIT_HELP),
    together: str = typer.Option(
        "source_id",
        "--together",
        help="Corpus `meta` field shared by texts that came from one source or prompt.",
    ),
) -> None:
    """Fit the text detectors' profile from a scored corpus and write it to disk.
    \f

    The profile holds each detector's score-to-evidence link at every text length, the
    weights the detectors are fused with, and the limits of the text the fit saw.

    Args:
        corpus: Labeled JSONL corpus: {text, label, ...}.
        stats: Statistics file from `score`.
        out: Profile output path.
        pair: Model pair the statistics came from (default: the active text profile's).
        split: Use only this split of the corpus.
        together: Corpus `meta` field shared by texts that came from one source or
            prompt. Such texts are held out together when the fusion weights are
            fitted; a text without the field stands alone.

    Raises:
        typer.BadParameter: If texts of the corpus have no saved statistics, or the fit
            fails (too few rows of a class).
    """  # noqa: D205, D301, D415
    from .eval import load_corpus
    from .signals.textguard import inspect
    from .signals.textstats import text_key
    from .textfit import FitRow, fit_profile

    chosen = _pair(pair)
    store = StatsStore(stats)
    rows: list[FitRow] = []
    missing = 0
    for example in load_corpus(corpus, split=split):
        report = inspect(example.text)
        found = store.get(chosen.id, report.text)
        if found is None:
            missing += 1
        else:
            group = example.meta.get(together) or text_key(report.text)
            rows.append(FitRow(stats=found, label=example.label, report=report, group=group))
    if missing:
        raise typer.BadParameter(
            f"{missing} texts have no statistics for {chosen.id} in {stats}; "
            "run `bonafide score` on this corpus first"
        )
    meta = {"corpus": corpus.name, "corpus_sha256": _sha256(corpus), "split": split}
    try:
        profile = fit_profile(rows, chosen, meta=meta)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    profile.save(out)
    typer.echo(f"Fitted text profile {profile.fingerprint} on {len(rows)} texts -> {out}")
    for detector, link in profile.links.items():
        lengths = profile.fit["by_length"][detector]
        separation = "  ".join(f"{n}: {lengths[str(n)]['auroc']:.3f}" for n in link.grid)
        weight = f"weight {link.reliability:.3f}"
        typer.echo(f"  {detector:<15} {weight}   held-out AUROC by length  {separation}")
    fusion = profile.fit["fusion"]
    single = ", ".join(f"{name} {loss:.4f}" for name, loss in fusion["log_loss_single"].items())
    typer.echo(f"  held-out log-loss: fused {fusion['log_loss']:.4f}  (alone: {single})")
    typer.echo(
        f"  shortest text scored: {profile.min_tokens} tokens;  guard: at least "
        f"{profile.guard.min_function_word_rate:.1%} common English words, at most "
        f"{profile.guard.max_mixed_script_rate:.1%} mixed-alphabet words"
    )


@app.command()
def fit(
    corpus: Path = typer.Argument(..., help="Labeled JSONL corpus: {text, label, group?}."),
    out: Path = typer.Option(Path("calibration.json"), "--out", "-o", help="Artifact output path."),
    method: str = typer.Option("isotonic", help="Calibration method: isotonic | platt."),
    alpha: float = typer.Option(0.1, help="Target error rate for the conformal gate."),
    prior: float = typer.Option(0.5, help="Prior probability of AI, in (0, 1)."),
    split: str | None = typer.Option(None, help=_SPLIT_HELP),
    stats: Path | None = typer.Option(None, "--stats", "-s", help=_STATS_HELP),
    profile: Path | None = typer.Option(None, "--profile", "-p", help=_PROFILE_HELP),
) -> None:
    """Fit a calibration + abstention artifact from a labeled corpus and write it to disk.
    \f

    Args:
        corpus: Labeled JSONL corpus: {text, label, group?}.
        out: Artifact output path.
        method: Calibration method: isotonic | platt.
        alpha: Target error rate for the conformal gate.
        prior: Prior probability of AI, in (0, 1).
        split: Use only this split of the corpus.
        stats: Saved token statistics (JSONL) to read in place of running the models.
        profile: Fitted text profile (JSON) to use in place of the bundled one.

    Raises:
        typer.BadParameter: If no example produced an applicable signal, or the fit fails (a
            one-class corpus, an unknown method).
    """  # noqa: D205, D301, D415
    from .eval import load_corpus, score_corpus
    from .training import fit_artifact

    registry = _registry(profile, stats)
    examples = load_corpus(corpus, split=split)
    scored = score_corpus(examples, registry=registry, prior_ai=prior, progress=_progress("read"))
    labeled = [(s.log_odds, s.label) for s in scored if s.log_odds is not None]
    if not labeled:
        raise typer.BadParameter("No example produced an applicable signal; nothing to fit.")
    log_odds, labels = zip(*labeled, strict=True)
    try:
        artifact = fit_artifact(
            list(log_odds),
            list(labels),
            method=method,
            alpha=alpha,
            prior_ai=prior,
            meta={
                "corpus": corpus.name,
                "corpus_sha256": _sha256(corpus),
                "split": split,
                "n_no_signal": len(scored) - len(labeled),
                # What the artifact is valid for: detection checks both before using it.
                "modality": Modality.TEXT.value,
                "signals": fitted_signals(registry, Modality.TEXT),
            },
        )
    except ValueError as exc:  # single-class corpus, unknown method, ...
        raise typer.BadParameter(str(exc)) from exc
    artifact.save(out)
    typer.echo(f"Fitted {artifact.version}")
    typer.echo(f"  {len(labeled)}/{len(scored)} examples scored -> {out}")


@app.command(name="eval")
def eval_cmd(
    corpus: Path = typer.Argument(..., help="Labeled JSONL corpus: {text, label, group?}."),
    calibration: Path | None = typer.Option(
        None, "--calibration", "-c", help="Fitted artifact to evaluate (default: the bundled one)."
    ),
    prior: float = typer.Option(0.5, help="Prior probability of AI, in (0, 1)."),
    split: str | None = typer.Option(None, help=_SPLIT_HELP),
    by: str = typer.Option(
        "group", help="Report rates per: group, split, or a meta field (domain, model, attack)."
    ),
    stats: Path | None = typer.Option(None, "--stats", "-s", help=_STATS_HELP),
    profile: Path | None = typer.Option(None, "--profile", "-p", help=_PROFILE_HELP),
) -> None:
    """Evaluate calibration + decisions on a labeled corpus (ECE, FPR, coverage, ...).
    \f

    Args:
        corpus: Labeled JSONL corpus: {text, label, group?}.
        calibration: Fitted artifact to evaluate (default: the bundled one).
        prior: Prior probability of AI, in (0, 1).
        split: Use only this split of the corpus.
        by: Report rates per: group, split, or a meta field (domain, model, attack).
        stats: Saved token statistics (JSONL) to read in place of running the models.
        profile: Fitted text profile (JSON) to use in place of the bundled one.

    Raises:
        typer.BadParameter: If the calibration artifact does not fit the run's signals.
    """  # noqa: D205, D301, D415
    from .eval import format_report, run_eval

    try:
        report = run_eval(
            corpus,
            artifact_path=calibration,
            prior_ai=prior,
            registry=_registry(profile, stats),
            split=split,
            group_by=by,
            progress=_progress("read"),
        )
    except CalibrationMismatchError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_report(report))


def main() -> None:
    """Run the CLI."""
    app()


if __name__ == "__main__":
    main()
