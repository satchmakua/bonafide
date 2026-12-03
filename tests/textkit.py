"""Shared pieces for the text-detector tests: a word-level scorer and a corpus it separates.

The zero-shot detectors read token statistics off a pair of language models. Most tests
are about what happens around the models (the guard, the score links, fusion,
calibration, the CLI and the API), so they use `WordScorer` in the models' place: it
returns statistics of the same kind, computed from a fixed table of how surprising each
word is. Everything downstream of the statistics is the real code, and the profile and
calibration the tests detect with are fitted from those statistics by the real fitters.
The models themselves are tested in ``test_scoring``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path

from bonafide.calibration import CalibrationArtifact
from bonafide.engine import fitted_signals
from bonafide.eval import Example, score_corpus
from bonafide.signals.base import SignalRegistry
from bonafide.signals.profile import ModelPair, TextProfile
from bonafide.signals.textguard import inspect
from bonafide.signals.textstats import LENGTH_GRID, StatsStore, TokenStats, prefix_sums
from bonafide.signals.zeroshot import TextEnsemble
from bonafide.textfit import FitRow, fit_profile
from bonafide.training import fit_artifact
from bonafide.types import Modality

PAIR = ModelPair(
    name="words",
    observer="test/observer",
    observer_revision="a" * 40,
    performer="test/performer",
    performer_revision="b" * 40,
    max_tokens=160,
)

FUNCTION_WORDS = ("the", "of", "and", "to", "in", "is", "that", "it", "was", "for")
PLAIN_WORDS = (
    "river", "stone", "garden", "window", "morning", "letter", "market", "bridge", "candle",
    "harbor",
)  # fmt: skip
ODD_WORDS = (
    "quixotic", "zephyr", "obsidian", "marmalade", "kumquat", "bramble", "gossamer", "fjord",
    "sassafras", "cobalt",
)  # fmt: skip

# How surprised the performer is by each word. Function words surprise a model least and
# rare words most; machine text leans on the plain words.
SURPRISE = {
    **dict.fromkeys(FUNCTION_WORDS, 1.5),
    **dict.fromkeys(PLAIN_WORDS, 2.2),
    **dict.fromkeys(ODD_WORDS, 3.6),
}
UNKNOWN_SURPRISE = 3.0
EXPECTED_SURPRISE = 2.8  # what the observer expects at every position


class WordScorer:
    """Scores text a word at a time, from the fixed `SURPRISE` table.

    It has the shape of the ``Scorer`` protocol, so it goes where a model pair goes.

    Attributes:
        pair_id: The id of the pair it stands in for.
        compute: Where the numbers come from.
        texts_scored: How many texts it has scored, so a test can tell whether it ran.
    """

    pair_id: str
    compute: str
    texts_scored: int

    def __init__(self, pair: ModelPair = PAIR) -> None:
        self.pair = pair
        self.pair_id = pair.id
        self.compute = "test/words"
        self.texts_scored = 0
        self._grid = tuple(g for g in LENGTH_GRID if g <= pair.max_tokens)

    def token_stats(self, texts: Sequence[str]) -> list[TokenStats]:
        out: list[TokenStats] = []
        for text in texts:
            self.texts_scored += 1
            words = [word.strip(".,;:!?").lower() for word in text.split()]
            limit = self.pair.max_tokens + 1  # the first word is context only, never scored
            scored = words[1:limit]
            nll = [SURPRISE.get(word, UNKNOWN_SURPRISE) for word in scored]
            xent = [EXPECTED_SURPRISE] * len(scored)
            var = [3.0 + 0.25 * (len(word) % 4) for word in scored]
            out.append(
                TokenStats(
                    pair=self.pair_id,
                    n_tokens=len(scored),
                    truncated=len(words) > limit,
                    prefixes=prefix_sums(nll, xent, var, grid=self._grid),
                )
            )
        return out


def essay(rng: random.Random, label: int, n_words: int) -> str:
    """Write a text of function words alternating with content words.

    Machine-written text (label 1) takes 60% of its content words from the plain list and
    human-written text 40%, so the two classes overlap the way real ones do.

    Args:
        rng: The random source.
        label: 1 for machine-written, 0 for human-written.
        n_words: How many words.

    Returns:
        The text.
    """
    plain_share = 0.6 if label else 0.4
    words = [
        rng.choice(FUNCTION_WORDS)
        if i % 2 == 0
        else rng.choice(PLAIN_WORDS if rng.random() < plain_share else ODD_WORDS)
        for i in range(n_words)
    ]
    return " ".join(words).capitalize() + "."


def corpus(
    n_per_class: int, *, seed: int, lengths: Sequence[int] = (40, 70, 100, 140)
) -> list[Example]:
    """Make a labeled corpus of `essay` texts, machine-written first.

    Args:
        n_per_class: Texts of each class.
        seed: The random seed; each seed gives different texts.
        lengths: The word counts to draw from.

    Returns:
        The examples, each with its own ``source_id`` and a ``length`` of short or long.
    """
    rng = random.Random(seed)
    examples: list[Example] = []
    for label in (1, 0):
        for i in range(n_per_class):
            n_words = rng.choice(lengths)
            examples.append(
                Example(
                    text=essay(rng, label, n_words),
                    label=label,
                    meta={
                        "source_id": f"{seed}-{label}-{i}",
                        "length": "short" if n_words < 80 else "long",
                    },
                )
            )
    return examples


def write_corpus(path: Path, splits: Mapping[str, Sequence[Example]]) -> None:
    """Write examples as a JSONL corpus, each line tagged with its split.

    Args:
        path: The file to write.
        splits: The examples of each split, by split name.
    """
    lines = [
        json.dumps(
            {
                "text": ex.text,
                "label": "ai" if ex.label else "human",
                "split": name,
                "meta": ex.meta,
            }
        )
        for name, examples in splits.items()
        for ex in examples
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fit_rows(examples: Sequence[Example], scorer: WordScorer | None = None) -> list[FitRow]:
    """Score examples the way ``bonafide fit-profile`` reads them.

    Args:
        examples: The examples.
        scorer: The scorer; None for a fresh `WordScorer`.

    Returns:
        One fit row per example, grouped by its ``source_id``.
    """
    words = scorer or WordScorer()
    reports = [inspect(ex.text) for ex in examples]
    stats = words.token_stats([report.text for report in reports])
    return [
        FitRow(stats=found, label=ex.label, report=report, group=ex.meta["source_id"])
        for ex, report, found in zip(examples, reports, stats, strict=True)
    ]


@cache
def word_profile() -> TextProfile:
    """The text profile fitted on 300 texts of each class, once per test run.

    Returns:
        The profile.
    """
    rows = fit_rows(corpus(300, seed=1))
    return fit_profile(
        rows, PAIR, grid=(32, 64, 128), min_rows_per_class=40, meta={"corpus": "textkit"}
    )


def word_registry(
    profile: TextProfile | None = None,
    *,
    scorer: WordScorer | None = None,
    store: StatsStore | None = None,
) -> SignalRegistry:
    """Register the zero-shot detectors of a profile, scoring with a `WordScorer`.

    Args:
        profile: The profile; None for `word_profile`.
        scorer: The scorer; None for a fresh `WordScorer`.
        store: Saved statistics to read first; None for none.

    Returns:
        The registry, holding the two detectors.
    """
    registry = SignalRegistry()
    ensemble = TextEnsemble(profile or word_profile(), scorer=scorer or WordScorer(), store=store)
    for signal in ensemble.signals():
        registry.register(signal)
    return registry


@cache
def word_calibration() -> CalibrationArtifact:
    """The calibration fitted on 300 fresh texts of each class, once per test run.

    Returns:
        An isotonic calibration with a conformal gate at a 10% error rate, recording the
        detectors it was fitted on.
    """
    registry = word_registry()
    scored = score_corpus(corpus(300, seed=2), registry=registry)
    pairs = [(s.log_odds, s.label) for s in scored if s.log_odds is not None]
    return fit_artifact(
        [log_odds for log_odds, _ in pairs],
        [label for _, label in pairs],
        method="isotonic",
        alpha=0.1,
        meta={"modality": Modality.TEXT.value, "signals": fitted_signals(registry, Modality.TEXT)},
    )
