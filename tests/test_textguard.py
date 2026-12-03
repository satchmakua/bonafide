"""The out-of-distribution guard: invisible characters, look-alike letters, non-English text."""

from __future__ import annotations

from bonafide.signals.textguard import GuardLimits, inspect

LIMITS = GuardLimits(min_function_word_rate=0.2, max_mixed_script_rate=0.05)

ZERO_WIDTH_SPACE = chr(0x200B)
CYRILLIC_A = chr(0x0430)  # looks exactly like a Latin "a"

ENGLISH = (
    "The council met on Tuesday and agreed that the old bridge would be closed for repairs "
    "until the end of the month, which was not what most of the traders had hoped for."
)


def test_plain_english_is_inside_the_limits() -> None:
    report = inspect(ENGLISH)
    assert report.text == ENGLISH and report.zero_width_removed == 0
    assert report.mixed_script_words == 0
    assert report.function_word_rate > 0.4
    assert report.outside(LIMITS) is None


def test_zero_width_characters_are_removed_and_counted() -> None:
    attacked = ZERO_WIDTH_SPACE.join(ENGLISH)  # one between every pair of characters
    report = inspect(attacked)
    assert report.text == ENGLISH
    assert report.zero_width_removed == len(ENGLISH) - 1
    assert report.outside(LIMITS) is None  # cleaned, it is ordinary English again


def test_look_alike_letters_are_caught_as_mixed_alphabet_words() -> None:
    attacked = ENGLISH.replace("a", CYRILLIC_A)
    report = inspect(attacked)
    assert report.mixed_script_words > 5
    reason = report.outside(LIMITS)
    assert reason is not None and "mix alphabets" in reason


def test_a_word_wholly_in_another_alphabet_is_not_mixed() -> None:
    moscow = "".join(chr(code) for code in (0x041C, 0x043E, 0x0441, 0x043A, 0x0432, 0x0430))
    report = inspect(f"The train to {moscow} left on time and the station was quiet.")
    assert report.mixed_script_words == 0


def test_text_in_another_language_is_below_the_function_word_floor() -> None:
    spanish = (
        "El consejo se reunio el martes y decidio cerrar el viejo puente durante las obras, "
        "algo que muchos comerciantes del barrio no esperaban en absoluto."
    )
    report = inspect(spanish)
    assert report.function_word_rate < 0.1
    reason = report.outside(LIMITS)
    assert reason is not None and "common English words" in reason


def test_rates_of_an_empty_text_are_zero() -> None:
    report = inspect("")
    assert report.words == 0
    assert report.function_word_rate == 0.0 and report.mixed_script_rate == 0.0


def test_limits_round_trip() -> None:
    assert GuardLimits.from_dict(LIMITS.to_dict()) == LIMITS
