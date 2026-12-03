"""Token statistics behind the zero-shot text detectors, and the scores read from them.

Binoculars and Fast-DetectGPT look at a text through two language models that share a
tokenizer: an *observer* (a base model) and a *performer* (its instruction-tuned sibling).
For every token after the first, one pass of both models gives three numbers:

- ``nll``: how surprised the performer is by the token that was actually written,
  ``-log p_performer(token)``.
- ``xent``: how surprised the performer is, on average, by what the observer expected at
  that position, ``-sum_v p_observer(v) * log p_performer(v)``.
- ``var``: the variance of the performer's log-probability under the observer's
  distribution at that position.

Both detectors are ratios of sums of these, so the sums are all that needs keeping. They
are kept at a fixed grid of prefix lengths as well as for the whole text, because a causal
model's numbers for a prefix do not depend on what follows it: one pass over a text also
scores its first 32, 48, 64, ... tokens, which is what lets the score-to-evidence links be
fitted per length (``textfit``).

This module is pure Python. The models that produce the numbers live in ``scoring``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

# Prefix lengths, in scored tokens, at which the sums are kept. Roughly geometric: the
# detectors sharpen with the square root of the length, so evenly spaced lengths would
# waste points on long texts and starve short ones.
LENGTH_GRID: tuple[int, ...] = (32, 48, 64, 96, 128, 192, 256, 384, 512)

# A score is rounded to this many decimals before it is linked to evidence, in fitting and
# in detection alike. The models' arithmetic differs in the last few digits between
# devices; rounding keeps one text's evidence the same on all of them.
SCORE_DECIMALS = 4


@dataclass(frozen=True)
class PrefixStats:
    """The summed token statistics of a text's first ``n`` scored tokens.

    Attributes:
        n: How many tokens the sums cover.
        nll: The performer's summed negative log-likelihood of the written tokens.
        xent: The summed cross-entropy from the observer's distribution to the performer's.
        var: The summed variance of the performer's log-probability under the observer.
    """

    n: int
    nll: float
    xent: float
    var: float


def binoculars_score(stats: PrefixStats) -> float:
    """Compute the Binoculars score: perplexity over cross-perplexity, in log space.

    Machine text is unsurprising to the performer *relative to* what the observer expected,
    so lower means more machine-like. Human text typically scores near or above 1.

    Args:
        stats: The summed statistics of the text or prefix.

    Returns:
        ``nll / xent``.

    Raises:
        ValueError: If the cross-entropy sum is not positive, which no real text gives.
    """
    if stats.xent <= 0.0:
        raise ValueError("cross-entropy sum must be positive to form a Binoculars score")
    return stats.nll / stats.xent


def fast_detectgpt_score(stats: PrefixStats) -> float:
    """Compute the Fast-DetectGPT score: the conditional probability curvature.

    It is the written text's log-likelihood under the performer, minus the log-likelihood
    the observer's own samples would average, in units of that average's standard
    deviation. Machine text sits near or above that average, so higher means more
    machine-like.

    Args:
        stats: The summed statistics of the text or prefix.

    Returns:
        ``(xent - nll) / sqrt(var)``.

    Raises:
        ValueError: If the variance sum is not positive, which no real text gives.
    """
    if stats.var <= 0.0:
        raise ValueError("variance sum must be positive to form a Fast-DetectGPT score")
    return (stats.xent - stats.nll) / math.sqrt(stats.var)


# Each zero-shot detector, by signal id, and the score it reads from the token statistics.
DETECTORS: dict[str, Callable[[PrefixStats], float]] = {
    "binoculars": binoculars_score,
    "fast-detectgpt": fast_detectgpt_score,
}


@dataclass(frozen=True)
class TokenStats:
    """One text's token statistics from one model pair, at every kept prefix length.

    Attributes:
        pair: The id of the model pair that produced them, revisions included.
        n_tokens: How many tokens were scored: every token after the first, up to the
            pair's limit.
        truncated: Whether the text ran past the pair's limit, so only its start was scored.
        prefixes: The sums at each grid length the text reaches, shortest first, ending
            with the sums over all ``n_tokens``.
    """

    pair: str
    n_tokens: int
    truncated: bool
    prefixes: tuple[PrefixStats, ...]

    @property
    def full(self) -> PrefixStats:
        """The sums over every scored token."""
        return self.prefixes[-1]

    def at(self, n: int) -> PrefixStats | None:
        """Look up the sums over the first ``n`` scored tokens.

        Args:
            n: A prefix length.

        Returns:
            The sums, or None if that length was not kept or the text is shorter.
        """
        for prefix in self.prefixes:
            if prefix.n == n:
                return prefix
        return None

    def to_dict(self) -> dict[str, Any]:
        """The statistics as JSON-ready data.

        Returns:
            The pair, the token count, the truncation flag and one row per prefix.
        """
        return {
            "pair": self.pair,
            "n": self.n_tokens,
            "truncated": self.truncated,
            "prefix": [[p.n, p.nll, p.xent, p.var] for p in self.prefixes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenStats:
        """Rebuild statistics from their `to_dict` data.

        Args:
            data: The data.

        Returns:
            The statistics.
        """
        return cls(
            pair=str(data["pair"]),
            n_tokens=int(data["n"]),
            truncated=bool(data["truncated"]),
            prefixes=tuple(
                PrefixStats(n=int(n), nll=float(nll), xent=float(xent), var=float(var))
                for n, nll, xent, var in data["prefix"]
            ),
        )


def prefix_sums(
    nll: Sequence[float],
    xent: Sequence[float],
    var: Sequence[float],
    *,
    grid: Sequence[int] = LENGTH_GRID,
) -> tuple[PrefixStats, ...]:
    """Sum per-token statistics at each grid length the text reaches, and over all of it.

    Args:
        nll: The performer's negative log-likelihood of each scored token, in order.
        xent: The observer-to-performer cross-entropy at each scored position.
        var: The variance of the performer's log-probability at each scored position.
        grid: The prefix lengths to keep, ascending.

    Returns:
        One entry per grid length up to the text's length, then one for the whole text
        unless a grid length already equals it. Empty for a text with no scored token.

    Raises:
        ValueError: If the three sequences differ in length.
    """
    n_tokens = len(nll)
    if len(xent) != n_tokens or len(var) != n_tokens:
        raise ValueError("per-token statistics must have one entry per scored token")
    wanted = sorted({g for g in grid if g <= n_tokens} | ({n_tokens} if n_tokens else set()))
    out: list[PrefixStats] = []
    total_nll = total_xent = total_var = 0.0
    done = 0
    for n in wanted:
        # fsum over each stretch keeps the totals independent of how a batch was chunked.
        total_nll += math.fsum(nll[done:n])
        total_xent += math.fsum(xent[done:n])
        total_var += math.fsum(var[done:n])
        done = n
        out.append(PrefixStats(n=n, nll=total_nll, xent=total_xent, var=total_var))
    return tuple(out)


def text_key(text: str) -> str:
    """Hash a text to the key its statistics are stored under.

    Args:
        text: The text, exactly as scored.

    Returns:
        The SHA-256 of its UTF-8 bytes, in hex.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Scorer(Protocol):
    """Runs a model pair over texts and returns their token statistics.

    Attributes:
        pair_id: The id of the model pair, revisions included.
        compute: Where and how the models run, such as ``cuda/float16``.
    """

    pair_id: str
    compute: str

    def token_stats(self, texts: Sequence[str]) -> list[TokenStats]:
        """Score a batch of texts.

        Args:
            texts: The texts.

        Returns:
            One set of statistics per text, in order.
        """
        ...


class StatsStore:
    """Token statistics saved to a JSONL file, so a corpus is scored by the models once.

    Each line holds one text's key and statistics. Lines are appended as texts are scored,
    which makes a long scoring run resumable: what is on disk is skipped next time.

    Args:
        path: The JSONL file. It is created on the first `put` if missing.

    Attributes:
        path: The JSONL file.
    """

    path: Path

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._rows: dict[tuple[str, str], TokenStats] = {}
        if self.path.is_file():
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    stats = TokenStats.from_dict(row["stats"])
                    self._rows[(stats.pair, str(row["key"]))] = stats

    def __len__(self) -> int:
        return len(self._rows)

    def pairs(self) -> Iterator[str]:
        """Yield the id of each model pair with statistics in the store.

        Yields:
            Each pair id, once.
        """
        yield from sorted({pair for pair, _ in self._rows})

    def get(self, pair: str, text: str) -> TokenStats | None:
        """Look up a text's statistics.

        Args:
            pair: The model pair's id.
            text: The text, exactly as scored.

        Returns:
            The statistics, or None if the store has none for that pair and text.
        """
        return self._rows.get((pair, text_key(text)))

    def put(self, items: Iterable[tuple[str, TokenStats]]) -> None:
        """Save statistics, appending them to the file.

        Args:
            items: Pairs of a text, exactly as scored, and its statistics.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for text, stats in items:
                key = text_key(text)
                self._rows[(stats.pair, key)] = stats
                handle.write(json.dumps({"key": key, "stats": stats.to_dict()}) + "\n")
