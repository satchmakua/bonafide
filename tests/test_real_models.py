"""The shipped text detectors on their real model pair, end to end.

These load the bundled profile's two models (about 1.4 GB) and read real text, so they run
only when asked (``BONAFIDE_TEST_WEIGHTS=1``) and only when the weights are already in the
Hugging Face cache. They never download.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from bonafide import detect_text
from bonafide.engine import bundled_calibration, default_registry
from bonafide.signals.profile import ModelPair, bundled_profile
from bonafide.signals.textstats import StatsStore
from bonafide.signals.zeroshot import load_scorer, score_into
from bonafide.types import Modality

pytestmark = pytest.mark.skipif(
    os.environ.get("BONAFIDE_TEST_WEIGHTS") != "1",
    reason="set BONAFIDE_TEST_WEIGHTS=1 to run the real model pair",
)

TEXT = (
    "The town council met on Tuesday to argue, again, about the bridge. Half the room wanted "
    "it repaired before the spring floods; the other half wanted to know who would pay for it, "
    "and why the last repair had lasted only three winters. Maria Ortiz, who has run the "
    "hardware store on Front Street for twenty years, stood up near the end and said she had "
    "watched trucks take the long way round since October, and that her deliveries now arrive "
    "a day late. Nobody had an answer for that. The vote was postponed until the engineers "
    "report back, which the clerk expects some time in March."
)


def _cached(pair: ModelPair) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return all(
        isinstance(try_to_load_from_cache(repo, "config.json", revision=revision), str)
        for repo, revision in (
            (pair.observer, pair.observer_revision),
            (pair.performer, pair.performer_revision),
        )
    )


def test_the_shipped_detectors_read_real_text(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    profile = bundled_profile()
    calibration = bundled_calibration(Modality.TEXT)
    assert profile is not None and calibration is not None
    if not _cached(profile.pair):
        pytest.skip("the bundled pair is not in the Hugging Face cache")

    first = detect_text(TEXT, registry=default_registry(profile=profile))
    again = detect_text(TEXT, registry=default_registry(profile=profile))
    assert first == again
    assert first.engine_version.endswith(f"+cal-{calibration.version}")
    assert first.ci[0] <= first.p_ai <= first.ci[1]
    for found in first.evidence:
        assert found.applicable and math.isfinite(found.llr)
        assert found.detail["tokens"] > profile.min_tokens

    # Statistics saved by `bonafide score` give the same evidence as scoring afresh.
    store = StatsStore(tmp_path / "stats.jsonl")
    score_into(store, load_scorer(profile.pair), [TEXT])
    saved = StatsStore(tmp_path / "stats.jsonl")
    stored = detect_text(TEXT, registry=default_registry(profile=profile, stats=saved))
    assert [e.llr for e in stored.evidence] == [e.llr for e in first.evidence]
    assert all(e.detail["compute"] == "stored" for e in stored.evidence)
