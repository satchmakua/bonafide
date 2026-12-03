"""The zero-shot text detectors, Binoculars and Fast-DetectGPT, behind the ``Signal`` port.

Neither detector is trained on labeled text. Each reads a statistic off a pair of language
models (``textstats``) and a fitted link turns that statistic into a log-likelihood ratio
(``profile``). They share one ``TextEnsemble``, so a text passes through the models once
however many detectors read it.

A detector declines, reporting ``applicable=False`` with the reason, when:

- the text is outside what its link was fitted on (``textguard``): obfuscated with
  look-alike letters, or not English prose;
- the text has fewer scored tokens than the profile's floor;
- the scoring models cannot be loaded (the ``[text]`` extra is missing, or the weights are
  neither cached nor downloadable).

Declining contributes exactly zero. With nothing else to go on the engine abstains, which
is the honest answer in all three cases.
"""

from __future__ import annotations

import importlib.util
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..types import Evidence, InputContext, Modality, SignalTier
from .profile import ModelPair, ScoreLink, TextProfile
from .textguard import GuardReport, inspect
from .textstats import (
    DETECTORS,
    SCORE_DECIMALS,
    PrefixStats,
    Scorer,
    StatsStore,
    TokenStats,
    text_key,
)

_READINGS_KEPT = 64  # recent texts whose statistics stay in memory
_SAVE_EVERY = 16  # texts between saves when scoring a corpus: a stopped run loses at most this
_LOAD_ERRORS = (ImportError, OSError, RuntimeError, ValueError)

# Loading several GB of weights can fail for the life of the process (no network, no
# cache). Remember the failure per model pair so every later text does not retry it.
_LOAD_FAILURES: dict[str, str] = {}


def runtime_available() -> bool:
    """Report whether the ``[text]`` extra is installed, without importing it.

    Importing PyTorch takes seconds, so this only looks the packages up.

    Returns:
        Whether both ``torch`` and ``transformers`` can be imported.
    """
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


def load_scorer(pair: ModelPair) -> Scorer:
    """Load a model pair's scorer, once per process.

    Args:
        pair: The model pair.

    Returns:
        The scorer, with both models loaded.

    Raises:
        RuntimeError: If the ``[text]`` extra is not installed or the models cannot be
            loaded. The message says which, and the failure is remembered, so a later
            call fails at once instead of trying again.
    """
    if pair.id in _LOAD_FAILURES:
        raise RuntimeError(_LOAD_FAILURES[pair.id])
    if not runtime_available():
        _LOAD_FAILURES[pair.id] = "the [text] extra is not installed: pip install 'bonafide[text]'"
        raise RuntimeError(_LOAD_FAILURES[pair.id])
    try:
        from .scoring import shared_scorer  # needs the [text] extra

        return shared_scorer(pair)
    except _LOAD_ERRORS as exc:
        lines = str(exc).strip().splitlines()
        problem = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
        _LOAD_FAILURES[pair.id] = problem
        raise RuntimeError(problem) from exc


def score_into(
    store: StatsStore,
    scorer: Scorer,
    texts: Sequence[str],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Score texts into a statistics store, skipping the ones already there.

    Each text is scored as a detector would read it, with zero-width characters removed.
    Text the guard would decline is scored too, so a profile's limits can be fitted from
    the result.

    Args:
        store: The store to save into.
        scorer: The models to score with.
        texts: The input texts.
        progress: Called after each save with the texts done and the total to do.

    Returns:
        How many texts were newly scored.
    """
    pending = list(dict.fromkeys(inspect(text).text for text in texts))
    pending = [text for text in pending if store.get(scorer.pair_id, text) is None]
    for start in range(0, len(pending), _SAVE_EVERY):
        chunk = pending[start : start + _SAVE_EVERY]
        store.put(zip(chunk, scorer.token_stats(chunk), strict=True))
        if progress is not None:
            progress(min(start + _SAVE_EVERY, len(pending)), len(pending))
    return len(pending)


@dataclass(frozen=True)
class Reading:
    """What the ensemble measured about one text.

    Attributes:
        report: The guard's measurements, with the text as scored.
        stats: The token statistics; None if the text was declined or could not be scored.
        compute: Where the statistics came from: a device and precision, or ``stored``.
        problem: Why there are no statistics; None when there are.
    """

    report: GuardReport
    stats: TokenStats | None
    compute: str
    problem: str | None


class TextEnsemble:
    """The state the zero-shot text detectors share: a profile and one pair of models.

    The models load on the first text that needs them, once per process.

    Args:
        profile: The fitted profile to score and link with.
        scorer: The models to score with. None loads the profile's pair on first use.
        store: Saved token statistics to read before running the models (see
            `score_into`). None for none.

    Attributes:
        profile: The fitted profile.
    """

    profile: TextProfile

    def __init__(
        self,
        profile: TextProfile,
        *,
        scorer: Scorer | None = None,
        store: StatsStore | None = None,
    ) -> None:
        self.profile = profile
        self._scorer = scorer
        self._store = store
        self._readings: OrderedDict[str, Reading] = OrderedDict()
        self._lock = threading.Lock()

    def read(self, text: str) -> Reading:
        """Measure one text: run the guard, then get its token statistics.

        Text the guard places outside the profile's limits is not scored. Statistics come
        from the store when it has them, otherwise from the models.

        Args:
            text: The input text.

        Returns:
            The reading. Recent readings are kept, so the detectors that share this
            ensemble score a text once between them.
        """
        key = text_key(text)
        with self._lock:
            if key in self._readings:
                self._readings.move_to_end(key)
                return self._readings[key]
        reading = self._measure(text)
        with self._lock:
            self._readings[key] = reading
            while len(self._readings) > _READINGS_KEPT:
                self._readings.popitem(last=False)
        return reading

    def _measure(self, text: str) -> Reading:
        report = inspect(text)
        declined = report.outside(self.profile.guard)
        if declined is not None:
            return Reading(report=report, stats=None, compute="", problem=declined)
        if self._store is not None:
            stored = self._store.get(self.profile.pair.id, report.text)
            if stored is not None:
                return Reading(report=report, stats=stored, compute="stored", problem=None)
        if self._scorer is None:
            try:
                self._scorer = load_scorer(self.profile.pair)
            except RuntimeError as exc:
                problem = f"scoring models unavailable: {exc}"
                return Reading(report=report, stats=None, compute="", problem=problem)
        stats = self._scorer.token_stats([report.text])[0]
        return Reading(report=report, stats=stats, compute=self._scorer.compute, problem=None)

    def signals(self) -> tuple[ZeroShotSignal, ...]:
        """Build one signal per detector the profile has a link for.

        Returns:
            The signals, sharing this ensemble.
        """
        detectors = (BinocularsSignal, FastDetectGptSignal)
        return tuple(cls(self) for cls in detectors if cls.id in self.profile.links)


class ZeroShotSignal:
    """A zero-shot text detector: a statistic of a model pair, linked to evidence.

    Args:
        ensemble: The shared profile and models.

    Attributes:
        id: The signal's id.
        modalities: Text only.
        tier: Weak: a statistical detector is never conclusive on its own.
        version: The detector, the model pair with its revisions, and the fit.
    """

    id: str
    modalities = frozenset({Modality.TEXT})
    tier = SignalTier.WEAK
    version: str

    def __init__(self, ensemble: TextEnsemble) -> None:
        self._ensemble = ensemble
        profile = ensemble.profile
        self._link: ScoreLink = profile.links[self.id]
        self._score: Callable[[PrefixStats], float] = DETECTORS[self.id]
        self.version = f"{self.id}-v1+{profile.pair.id}+fit/{profile.fingerprint}"

    def applies_to(self, ctx: InputContext) -> bool:
        """Apply to any text that is not blank.

        Args:
            ctx: The input.

        Returns:
            Whether there is text to read. Whether it can be scored is decided in
            `analyze`, which needs the tokenizer.
        """
        return ctx.modality in self.modalities and bool(ctx.text and ctx.text.strip())

    def _declined(self, note: str, extra: dict[str, Any] | None = None) -> Evidence:
        return Evidence(
            signal_id=self.id,
            applicable=False,
            tier=self.tier,
            model_version=self.version,
            detail={"note": note, **(extra or {})},
        )

    def analyze(self, ctx: InputContext) -> Evidence:
        """Score the text and link the score to a log-likelihood ratio.

        Args:
            ctx: The input.

        Returns:
            The evidence. Not applicable, with the reason, for text outside the fitted
            limits, text too short to score, or models that cannot be loaded.
        """
        profile = self._ensemble.profile
        reading = self._ensemble.read(ctx.text or "")
        stats = reading.stats
        if stats is None:
            return self._declined(reading.problem or "text could not be scored")
        if stats.n_tokens < profile.min_tokens:
            return self._declined(
                f"too short: {stats.n_tokens} tokens scored, the fit starts at "
                f"{profile.min_tokens}",
                {"tokens": stats.n_tokens},
            )
        # Never read a score at a length the link was not fitted at: past the top of its
        # grid, use the statistics of the text's first grid[-1] tokens.
        top = self._link.grid[-1]
        prefix = stats.full if stats.n_tokens <= top else stats.at(top)
        if prefix is None:
            return self._declined(f"no statistics kept at {top} tokens for this text")
        score = round(self._score(prefix), SCORE_DECIMALS)
        detail: dict[str, Any] = {
            "score": score,
            "tokens": prefix.n,
            "pair": profile.pair.name,
            "compute": reading.compute,
        }
        if stats.truncated or prefix.n < stats.n_tokens:
            detail["truncated"] = f"first {prefix.n} tokens scored"
        if reading.report.zero_width_removed:
            detail["zero_width_removed"] = reading.report.zero_width_removed
        return Evidence(
            signal_id=self.id,
            applicable=True,
            llr=self._link.llr(score, prefix.n),
            reliability=self._link.reliability,
            tier=self.tier,
            model_version=self.version,
            detail=detail,
        )


class BinocularsSignal(ZeroShotSignal):
    """Binoculars: the performer's perplexity over the observer-performer cross-perplexity.

    Hans et al., "Spotting LLMs With Binoculars" (2024). A low ratio leans AI.

    Attributes:
        id: The signal's id.
    """

    id = "binoculars"


class FastDetectGptSignal(ZeroShotSignal):
    """Fast-DetectGPT: the conditional probability curvature, in its analytic form.

    Bao et al., "Fast-DetectGPT" (2024). A high curvature leans AI.

    Attributes:
        id: The signal's id.
    """

    id = "fast-detectgpt"
