"""The fitted profile behind the zero-shot text detectors.

A zero-shot detector produces a raw score, and a raw score is not evidence. The profile is
what turns one into the other. It names the model pair the scores come from, pinned to
exact revisions, and for each detector holds a ``ScoreLink``: a table, fitted on labeled
text, from a score to a log-likelihood ratio at each text length. It also holds the
limits of the text the fit saw, so input from outside them is declined instead of scored
(``textguard``).

Everything here is pure Python and loads from one JSON file. The profile's content hash
goes into every signal's version, so a Verdict pins the exact fit that produced it.
Fitting lives in ``textfit``.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from importlib import resources
from itertools import pairwise
from pathlib import Path
from typing import Any

from .textguard import GuardLimits

PROFILE_FORMAT = 1
"""The version of the profile's JSON layout."""

PROFILE_ENV = "BONAFIDE_TEXT_PROFILE"
"""Environment variable naming a profile to use in place of the bundled one, or ``none``."""

_BUNDLED = "data/text/profile.json"


@dataclass(frozen=True)
class ModelPair:
    """The two language models a profile's scores come from.

    Attributes:
        name: A short name for the pair, used in versions and reports.
        observer: The Hugging Face repository of the observer (base) model.
        observer_revision: The exact commit of the observer.
        performer: The Hugging Face repository of the performer (instruction-tuned) model.
        performer_revision: The exact commit of the performer.
        max_tokens: The most tokens scored per text; longer texts are cut to their start.
    """

    name: str
    observer: str
    observer_revision: str
    performer: str
    performer_revision: str
    max_tokens: int = 512

    @property
    def id(self) -> str:
        """The pair's name with both revisions, as stored statistics and versions cite it."""
        return f"{self.name}@{self.observer_revision[:8]}+{self.performer_revision[:8]}"

    def to_dict(self) -> dict[str, Any]:
        """The pair as JSON-ready data.

        Returns:
            Its fields.
        """
        return {
            "name": self.name,
            "observer": self.observer,
            "observer_revision": self.observer_revision,
            "performer": self.performer,
            "performer_revision": self.performer_revision,
            "max_tokens": self.max_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelPair:
        """Rebuild a pair from its `to_dict` data.

        Args:
            data: The data.

        Returns:
            The pair.
        """
        return cls(
            name=str(data["name"]),
            observer=str(data["observer"]),
            observer_revision=str(data["observer_revision"]),
            performer=str(data["performer"]),
            performer_revision=str(data["performer_revision"]),
            max_tokens=int(data["max_tokens"]),
        )


# The model pairs measured for the text ensemble (ADR-0005). Each is a base model and its
# instruction-tuned sibling, Apache-2.0, pinned to the commit that was measured. A profile
# carries its own pair, so this table only names the ones `bonafide score` can start from.
PAIRS: dict[str, ModelPair] = {
    pair.name: pair
    for pair in (
        ModelPair(
            name="qwen2.5-0.5b",
            observer="Qwen/Qwen2.5-0.5B",
            observer_revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
            performer="Qwen/Qwen2.5-0.5B-Instruct",
            performer_revision="7ae557604adf67be50417f59c2c2f167def9a775",
        ),
        ModelPair(
            name="qwen2.5-1.5b",
            observer="Qwen/Qwen2.5-1.5B",
            observer_revision="8faed761d45a263340a0528343f099c05c9a4323",
            performer="Qwen/Qwen2.5-1.5B-Instruct",
            performer_revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        ),
        ModelPair(
            name="smollm2-360m",
            observer="HuggingFaceTB/SmolLM2-360M",
            observer_revision="f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
            performer="HuggingFaceTB/SmolLM2-360M-Instruct",
            performer_revision="a10cc1512eabd3dde888204e902eca88bddb4951",
        ),
        ModelPair(
            name="smollm2-1.7b",
            observer="HuggingFaceTB/SmolLM2-1.7B",
            observer_revision="effd688a12921b4cc83e3312b6feb579f70f9c71",
            performer="HuggingFaceTB/SmolLM2-1.7B-Instruct",
            performer_revision="31b70e2e869a7173562077fd711b654946d38674",
        ),
    )
}


@dataclass(frozen=True)
class LinkTable:
    """One detector's score-to-evidence table at one text length.

    Between two breakpoints the evidence is interpolated linearly; outside them it stays
    at the nearest end. So a table never claims more than its strongest fitted value,
    however extreme the score.

    Attributes:
        scores: The breakpoints: detector scores, ascending and distinct.
        llrs: The log-likelihood ratio toward AI at each breakpoint.
    """

    scores: tuple[float, ...]
    llrs: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.scores or len(self.scores) != len(self.llrs):
            raise ValueError("a link table needs one evidence value per score, and at least one")
        if any(b <= a for a, b in pairwise(self.scores)):
            raise ValueError("a link table's scores must be ascending and distinct")

    def at(self, score: float) -> float:
        """Read the evidence for a score off the table.

        Args:
            score: The detector's raw score.

        Returns:
            The log-likelihood ratio toward AI.
        """
        if score <= self.scores[0]:
            return self.llrs[0]
        if score >= self.scores[-1]:
            return self.llrs[-1]
        upper = bisect.bisect_right(self.scores, score)
        lower = upper - 1
        share = (score - self.scores[lower]) / (self.scores[upper] - self.scores[lower])
        return self.llrs[lower] + share * (self.llrs[upper] - self.llrs[lower])

    def to_dict(self) -> dict[str, Any]:
        """The table as JSON-ready data.

        Returns:
            Its fields.
        """
        return {"scores": list(self.scores), "llrs": list(self.llrs)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinkTable:
        """Rebuild a table from its `to_dict` data.

        Args:
            data: The data.

        Returns:
            The table.
        """
        return cls(
            scores=tuple(float(v) for v in data["scores"]),
            llrs=tuple(float(v) for v in data["llrs"]),
        )


@dataclass(frozen=True)
class ScoreLink:
    """Maps one detector's raw score to a log-likelihood ratio toward AI, at any length.

    At each grid length the link is a table, fitted on labeled text cut to that length:
    for texts with a similar score, how much likelier the score is under AI than under
    human writing (``textfit`` says how it is fitted). Between grid lengths the two
    neighboring tables' answers are blended, linearly in the logarithm of the length.

    Attributes:
        grid: The token lengths the link was fitted at, ascending.
        tables: The fitted table at each grid length.
        reliability: The weight the detector's evidence carries in fusion, 0 to 1. Fitted
            jointly across the profile's detectors, so two that read the same statistics
            are not counted twice.
    """

    grid: tuple[int, ...]
    tables: tuple[LinkTable, ...]
    reliability: float

    def __post_init__(self) -> None:
        if not self.grid or len(self.tables) != len(self.grid):
            raise ValueError("a score link needs one table per grid length, and at least one")
        if list(self.grid) != sorted(set(self.grid)):
            raise ValueError("a score link's grid lengths must be ascending and distinct")
        if not 0.0 <= self.reliability <= 1.0:
            raise ValueError("a score link's reliability must be between 0 and 1")

    def llr(self, score: float, n_tokens: int) -> float:
        """Convert a score to a log-likelihood ratio toward AI.

        Args:
            score: The detector's raw score.
            n_tokens: How many tokens the score was computed over. Lengths outside the
                grid use its nearest end.

        Returns:
            The log-likelihood ratio: positive leans AI, negative leans human.
        """
        if n_tokens <= self.grid[0]:
            return self.tables[0].at(score)
        if n_tokens >= self.grid[-1]:
            return self.tables[-1].at(score)
        upper = bisect.bisect_right(self.grid, n_tokens)
        lower = upper - 1
        span = math.log(self.grid[upper]) - math.log(self.grid[lower])
        weight = (math.log(n_tokens) - math.log(self.grid[lower])) / span
        return (1.0 - weight) * self.tables[lower].at(score) + weight * self.tables[upper].at(score)

    def with_reliability(self, reliability: float) -> ScoreLink:
        """Copy the link with another fusion weight.

        Args:
            reliability: The new weight, 0 to 1.

        Returns:
            The copy.
        """
        return ScoreLink(grid=self.grid, tables=self.tables, reliability=reliability)

    def to_dict(self) -> dict[str, Any]:
        """The link as JSON-ready data.

        Returns:
            Its fields.
        """
        return {
            "grid": list(self.grid),
            "tables": [table.to_dict() for table in self.tables],
            "reliability": self.reliability,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreLink:
        """Rebuild a link from its `to_dict` data.

        Args:
            data: The data.

        Returns:
            The link.
        """
        return cls(
            grid=tuple(int(g) for g in data["grid"]),
            tables=tuple(LinkTable.from_dict(table) for table in data["tables"]),
            reliability=float(data["reliability"]),
        )


@dataclass(frozen=True)
class TextProfile:
    """Everything fitted that the zero-shot text detectors need to turn text into evidence.

    Attributes:
        pair: The model pair the scores come from.
        min_tokens: The fewest scored tokens a text needs; shorter texts are not scored.
        links: Each detector's score link, by signal id.
        guard: The limits of the text the fit saw; input outside them is declined.
        fit: Where the fit came from: the corpus, its size, the date, the measured
            separation. Not part of the fingerprint.
    """

    pair: ModelPair
    min_tokens: int
    links: dict[str, ScoreLink]
    guard: GuardLimits
    fit: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """A 12-hex content hash of the pair, the links and the limits."""
        payload = json.dumps(self._fitted(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _fitted(self) -> dict[str, Any]:
        return {
            "pair": self.pair.to_dict(),
            "min_tokens": self.min_tokens,
            "links": {name: link.to_dict() for name, link in sorted(self.links.items())},
            "guard": self.guard.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        """The profile as JSON-ready data.

        Returns:
            The layout version, the fitted parts and the fit's provenance.
        """
        return {"format": PROFILE_FORMAT, **self._fitted(), "fit": self.fit}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextProfile:
        """Rebuild a profile from its `to_dict` data.

        Args:
            data: The data.

        Returns:
            The profile.

        Raises:
            ValueError: If the data is in a layout this version does not read.
        """
        if data.get("format") != PROFILE_FORMAT:
            raise ValueError(f"unsupported text profile format: {data.get('format')!r}")
        return cls(
            pair=ModelPair.from_dict(data["pair"]),
            min_tokens=int(data["min_tokens"]),
            links={name: ScoreLink.from_dict(link) for name, link in data["links"].items()},
            guard=GuardLimits.from_dict(data["guard"]),
            fit=dict(data.get("fit", {})),
        )

    def save(self, path: str | Path) -> None:
        """Write the profile as JSON.

        Args:
            path: Where to write.
        """
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TextProfile:
        """Read a profile written by `save`.

        Args:
            path: The JSON file.

        Returns:
            The profile.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def bundled_profile() -> TextProfile | None:
    """Load the profile shipped with the package.

    Returns:
        The profile, or None if this build ships none.
    """
    resource = resources.files("bonafide.signals").joinpath(_BUNDLED)
    if not resource.is_file():
        return None
    return TextProfile.from_dict(json.loads(resource.read_text(encoding="utf-8")))


def active_profile() -> TextProfile | None:
    """Load the profile the text detectors should use.

    The ``BONAFIDE_TEXT_PROFILE`` environment variable overrides the bundled profile: a
    path loads that file, and ``none`` turns the neural text detectors off.

    Returns:
        The profile, or None if the detectors are turned off or no profile ships.
    """
    override = os.environ.get(PROFILE_ENV, "").strip()
    if override.lower() == "none":
        return None
    if override:
        return TextProfile.load(override)
    return bundled_profile()
