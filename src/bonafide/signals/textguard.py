"""The out-of-distribution guard for text: decline input the detectors were not fitted for.

A statistical detector is only as good as the match between the text it is shown and the
text its score links were fitted on. This module measures three cheap things about an
input and compares them with limits recorded at fit time:

- **Invisible characters.** Zero-width characters change the tokens a model sees without
  changing what a reader sees. They are removed before scoring, and counted.
- **Mixed-alphabet words.** A word spelled with letters from two alphabets (a Latin word
  with a Cyrillic "a" in it) reads the same to a person and is noise to a model. This is
  the homoglyph attack, and it makes any text look human to a perplexity detector. Text
  with too many such words is declined.
- **English function words.** The profile is fitted on English prose. The share of words
  that are common English function words drops close to zero in other languages, so text
  below the fitted floor is declined.

Declining means the signal reports ``applicable=False`` with the reason, which contributes
exactly zero: the engine abstains instead of guessing. Pure Python, no dependencies.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

# Zero-width space, non-joiner, joiner, word joiner and the byte-order mark.
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*")

# The most frequent English function words. Closed-class words carry almost no topic, so
# their share of a text is stable across subjects and collapses in other languages.
_FUNCTION_WORDS = frozenset(
    {
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be",
        "because", "been", "but", "by", "can", "could", "did", "do", "does", "for", "from",
        "had", "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "just", "more", "most", "my", "no", "not", "of", "on", "one", "only",
        "or", "other", "our", "out", "she", "so", "some", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "to", "up", "was", "we", "were",
        "what", "when", "which", "who", "will", "with", "would", "you", "your",
    }
)  # fmt: skip


@lru_cache(maxsize=4096)
def _script(char: str) -> str:
    """Name the alphabet a letter belongs to, from its Unicode character name.

    Args:
        char: One letter.

    Returns:
        The first word of its Unicode name, such as ``LATIN`` or ``CYRILLIC``; empty for
        an unnamed character.
    """
    return unicodedata.name(char, "").split(" ", 1)[0]


def _is_mixed(word: str) -> bool:
    scripts = {_script(char) for char in word if char.isalpha()}
    scripts.discard("")
    return len(scripts) > 1


@dataclass(frozen=True)
class GuardLimits:
    """The limits of the text a profile was fitted on.

    Attributes:
        min_function_word_rate: The lowest share of English function words among a
            text's words that the fit saw.
        max_mixed_script_rate: The highest share of mixed-alphabet words the fit saw.
    """

    min_function_word_rate: float
    max_mixed_script_rate: float

    def to_dict(self) -> dict[str, Any]:
        """The limits as JSON-ready data.

        Returns:
            Its fields.
        """
        return {
            "min_function_word_rate": self.min_function_word_rate,
            "max_mixed_script_rate": self.max_mixed_script_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardLimits:
        """Rebuild limits from their `to_dict` data.

        Args:
            data: The data.

        Returns:
            The limits.
        """
        return cls(
            min_function_word_rate=float(data["min_function_word_rate"]),
            max_mixed_script_rate=float(data["max_mixed_script_rate"]),
        )


@dataclass(frozen=True)
class GuardReport:
    """What the guard measured about one input.

    Attributes:
        text: The text to score: the input with zero-width characters removed.
        zero_width_removed: How many zero-width characters were removed.
        words: How many words the text has.
        mixed_script_words: How many of them mix alphabets.
        function_words: How many of them are common English function words.
    """

    text: str
    zero_width_removed: int
    words: int
    mixed_script_words: int
    function_words: int

    @property
    def function_word_rate(self) -> float:
        """The share of words that are common English function words; 0 with no words."""
        return self.function_words / self.words if self.words else 0.0

    @property
    def mixed_script_rate(self) -> float:
        """The share of words that mix alphabets; 0 with no words."""
        return self.mixed_script_words / self.words if self.words else 0.0

    def outside(self, limits: GuardLimits) -> str | None:
        """Say why the input is outside a profile's fitted limits, if it is.

        Args:
            limits: The profile's limits.

        Returns:
            The reason, or None if the input is inside the limits.
        """
        if self.mixed_script_rate > limits.max_mixed_script_rate:
            return (
                f"{self.mixed_script_words} of {self.words} words mix alphabets "
                "(look-alike letters), which hides text from the scoring models"
            )
        if self.function_word_rate < limits.min_function_word_rate:
            return (
                f"only {self.function_word_rate:.0%} of words are common English words "
                f"(the fit saw {limits.min_function_word_rate:.0%} or more): "
                "not the English prose the detectors were fitted on"
            )
        return None


def inspect(text: str) -> GuardReport:
    """Measure an input and prepare it for scoring.

    Args:
        text: The input text.

    Returns:
        The measurements, with the text to score.
    """
    cleaned, removed = _ZERO_WIDTH.subn("", text)
    words = _WORD.findall(cleaned)
    return GuardReport(
        text=cleaned,
        zero_width_removed=removed,
        words=len(words),
        mixed_script_words=sum(1 for word in words if _is_mixed(word)),
        function_words=sum(1 for word in words if word.lower() in _FUNCTION_WORDS),
    )
