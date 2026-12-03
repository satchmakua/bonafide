"""The text profile: score links (hand-computed), serialization and selection."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from bonafide.engine import (
    bundled_calibration,
    calibration_mismatch,
    default_registry,
    fitted_signals,
)
from bonafide.signals.profile import (
    PAIRS,
    LinkTable,
    ModelPair,
    ScoreLink,
    TextProfile,
    active_profile,
    bundled_profile,
)
from bonafide.signals.textguard import GuardLimits
from bonafide.types import Modality

PAIR = ModelPair(
    name="tiny",
    observer="org/base",
    observer_revision="a" * 40,
    performer="org/instruct",
    performer_revision="b" * 40,
)


def _link(reliability: float = 1.0) -> ScoreLink:
    # At every length the evidence falls in a straight line from a score of 0.7 to one of
    # 1.1, crossing zero at 0.9, and twice as steeply at each longer length.
    return ScoreLink(
        grid=(32, 64, 128),
        tables=tuple(LinkTable(scores=(0.7, 1.1), llrs=(top, -top)) for top in (2.0, 4.0, 8.0)),
        reliability=reliability,
    )


def _profile(link: ScoreLink | None = None) -> TextProfile:
    return TextProfile(
        pair=PAIR,
        min_tokens=32,
        links={"binoculars": link or _link()},
        guard=GuardLimits(min_function_word_rate=0.2, max_mixed_script_rate=0.05),
        fit={"corpus": "unit-test"},
    )


def test_pair_id_names_both_revisions() -> None:
    assert PAIR.id == "tiny@aaaaaaaa+bbbbbbbb"
    assert ModelPair.from_dict(PAIR.to_dict()) == PAIR


def test_a_table_interpolates_between_its_breakpoints_and_stops_at_its_ends() -> None:
    table = LinkTable(scores=(0.6, 0.9, 1.05, 1.3), llrs=(5.0, 0.0, -1.5, 0.5))
    assert table.at(0.9) == 0.0
    assert table.at(0.75) == pytest.approx(2.5)  # halfway from 0.6 to 0.9
    assert table.at(1.0) == pytest.approx(-1.0)  # two thirds of the way from 0.9 to 1.05
    # Past either end the evidence stays at the end's value: it is never extrapolated.
    assert table.at(0.1) == 5.0 and table.at(9.0) == 0.5
    # A valley: scores far to either side of the human band lean AI.
    assert table.at(0.6) > 0.0 > table.at(1.05) < 0.0 < table.at(1.3)
    assert LinkTable.from_dict(table.to_dict()) == table
    assert LinkTable(scores=(1.0,), llrs=(0.3,)).at(-5.0) == 0.3  # one point: a constant


def test_link_at_a_grid_length_reads_that_table() -> None:
    link = _link()
    assert link.llr(0.9, 64) == pytest.approx(0.0)
    assert link.llr(0.8, 64) == pytest.approx(2.0)  # leans AI
    assert link.llr(1.0, 64) == pytest.approx(-2.0)  # leans human


def test_link_outside_the_grid_uses_its_nearest_end() -> None:
    link = _link()
    assert link.llr(0.8, 10) == pytest.approx(1.0)  # the 32-token table
    assert link.llr(0.8, 5000) == pytest.approx(4.0)  # the 128-token table


def test_link_between_grid_lengths_blends_in_log_length() -> None:
    link = _link()
    weight = (math.log(45) - math.log(32)) / (math.log(64) - math.log(32))
    expected = (1.0 - weight) * 1.0 + weight * 2.0  # the 32- and 64-token tables at 0.8
    assert link.llr(0.8, 45) == pytest.approx(expected)
    # Halfway in log length (the geometric mean of 64 and 128) is the plain average.
    assert link.llr(0.8, round(math.sqrt(64 * 128))) == pytest.approx(3.0, abs=0.02)


def test_link_never_extrapolates_past_the_scores_it_was_fitted_on() -> None:
    link = _link()
    assert link.llr(0.2, 64) == link.llr(0.7, 64) == 4.0
    assert link.llr(5.0, 64) == link.llr(1.1, 64) == -4.0


def test_a_malformed_link_is_rejected() -> None:
    table = LinkTable(scores=(0.0, 1.0), llrs=(1.0, -1.0))
    with pytest.raises(ValueError, match="one table per grid length"):
        ScoreLink(grid=(32, 64), tables=(table,), reliability=1.0)
    with pytest.raises(ValueError, match="ascending"):
        ScoreLink(grid=(64, 32), tables=(table, table), reliability=1.0)
    with pytest.raises(ValueError, match="reliability"):
        _link(reliability=1.5)
    with pytest.raises(ValueError, match="ascending and distinct"):
        LinkTable(scores=(1.0, 1.0), llrs=(0.0, 0.0))
    with pytest.raises(ValueError, match="one evidence value per score"):
        LinkTable(scores=(0.0, 1.0), llrs=(0.0,))
    with pytest.raises(ValueError, match="at least one"):
        LinkTable(scores=(), llrs=())


def test_a_link_can_be_reweighted_without_touching_its_tables() -> None:
    link = _link()
    lighter = link.with_reliability(0.25)
    assert lighter.reliability == 0.25 and lighter.tables == link.tables
    assert ScoreLink.from_dict(lighter.to_dict()) == lighter


def test_profile_round_trips_through_a_file(tmp_path: Path) -> None:
    profile = _profile()
    path = tmp_path / "profile.json"
    profile.save(path)
    loaded = TextProfile.load(path)
    assert loaded == profile
    assert loaded.fingerprint == profile.fingerprint


def test_fingerprint_follows_the_fit_and_ignores_its_provenance() -> None:
    base = _profile()
    renamed = TextProfile(
        pair=base.pair, min_tokens=base.min_tokens, links=base.links, guard=base.guard,
        fit={"corpus": "another name"},
    )  # fmt: skip
    assert renamed.fingerprint == base.fingerprint
    assert _profile(_link(reliability=0.5)).fingerprint != base.fingerprint
    assert len(base.fingerprint) == 12


def test_an_unknown_layout_is_refused() -> None:
    data = _profile().to_dict()
    data["format"] = 99
    with pytest.raises(ValueError, match="unsupported text profile format"):
        TextProfile.from_dict(data)


def test_the_environment_selects_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BONAFIDE_TEXT_PROFILE", "none")
    assert active_profile() is None

    path = tmp_path / "mine.json"
    _profile().save(path)
    monkeypatch.setenv("BONAFIDE_TEXT_PROFILE", str(path))
    assert active_profile() == _profile()

    monkeypatch.delenv("BONAFIDE_TEXT_PROFILE")
    assert active_profile() == bundled_profile()


def test_every_measured_pair_is_pinned_to_full_commits() -> None:
    for name, pair in PAIRS.items():
        assert pair.name == name
        for revision in (pair.observer_revision, pair.performer_revision):
            assert len(revision) == 40 and set(revision) <= set("0123456789abcdef")
        assert pair.observer != pair.performer


def test_the_bundled_profile_is_usable() -> None:
    profile = bundled_profile()
    assert profile is not None, "the package ships a fitted text profile"
    assert set(profile.links) == {"binoculars", "fast-detectgpt"}
    assert profile.pair in PAIRS.values()
    for link in profile.links.values():
        assert link.grid[0] == profile.min_tokens
        assert 0.0 <= link.reliability <= 1.0
    # At every length: a very low Binoculars score and a very high Fast-DetectGPT score
    # lean AI, and somewhere in between each detector leans human.
    for table in profile.links["binoculars"].tables:
        assert table.llrs[0] > 0.0 > min(table.llrs)
    for table in profile.links["fast-detectgpt"].tables:
        assert table.llrs[-1] > 0.0 > min(table.llrs)


def test_the_bundled_calibration_fits_the_bundled_profile() -> None:
    profile = bundled_profile()
    calibration = bundled_calibration(Modality.TEXT)
    assert profile is not None and calibration is not None
    # Registering the detectors loads no model; only reading a text would.
    registry = default_registry(profile=profile)
    assert calibration_mismatch(calibration, Modality.TEXT, registry) is None
    assert calibration.fit_prior == 0.5
    assert calibration.meta["signals"] == fitted_signals(registry, Modality.TEXT)
