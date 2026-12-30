import math

import pytest

from lyrical.align.spans import CharTiming, char_timings, extend_ends, shift_starts

IDS = {"w": 1, "o": 2, "m": 3, "e": 4, "n": 5}
BLANK = 0


def grid(path: list[int], tokens: list[int], probs: list[float]) -> list[list[float]]:

    rows = []
    for j, p in zip(path, probs, strict=True):
        row = [math.log(0.01)] * 6
        row[tokens[j] if j >= 0 else BLANK] = math.log(p)
        rows.append(row)
    return rows


def assert_timings(actual: list[CharTiming], expected: list[tuple[float, float, float]]) -> None:

    assert len(actual) == len(expected)
    for timing, (start, end, confidence) in zip(actual, expected, strict=True):
        assert timing.start == pytest.approx(start)
        assert timing.end == pytest.approx(end)
        assert timing.confidence == pytest.approx(confidence)


def test_docstring_example() -> None:

    tokens = [IDS[x] for x in "women"]
    path = [-1, 0, 0, 1, -1, 2, 3, 4, 4, -1]
    probs = [0.5, 0.9, 0.6, 0.9, 0.5, 0.5, 0.7, 0.8, 0.6, 0.5]
    timings = char_timings(path, [0, 0, 1, 1, 1], tokens, grid(path, tokens, probs), 0.02)
    assert_timings(timings, [(0.02, 0.08, 0.8), (0.10, 0.18, 0.65)])


def test_blank_inside_a_char_stretches_span_but_not_confidence() -> None:

    tokens = [IDS[x] for x in "wo"]
    path = [0, -1, -1, 1]
    probs = [0.8, 0.1, 0.1, 0.4]
    timings = char_timings(path, [0, 0], tokens, grid(path, tokens, probs), 0.02)
    assert_timings(timings, [(0.0, 0.08, 0.6)])


def test_chars_touching_with_no_gap() -> None:

    tokens = [IDS[x] for x in "oe"]
    path = [0, 0, 1]
    probs = [1.0, 1.0, 0.5]
    timings = char_timings(path, [0, 1], tokens, grid(path, tokens, probs), 0.5)
    assert_timings(timings, [(0.0, 1.0, 1.0), (1.0, 1.5, 0.5)])
    assert timings[0].end == timings[1].start


F = 0.02
LOUD = -20.0
QUIET = -80.0


def frame_times(start: int, end: int, confidence: float = 0.9) -> CharTiming:

    return CharTiming(start * F, end * F, confidence)


def assert_ends(actual: list[CharTiming], expected_end_frames: list[int]) -> None:

    assert [t.end for t in actual] == pytest.approx([f * F for f in expected_end_frames])


def test_held_note_runs_to_the_next_start() -> None:

    timings = [frame_times(0, 2), frame_times(6, 8)]
    energy = [LOUD] * 10

    assert_ends(extend_ends(timings, energy, F, -30.0), [6, 10])


def test_end_stops_at_the_first_quiet_frame_before_a_pause() -> None:

    timings = [frame_times(0, 2), frame_times(8, 9)]
    energy = [LOUD] * 4 + [QUIET] * 4 + [LOUD] * 2

    assert_ends(extend_ends(timings, energy, F, -30.0), [4, 10])


def test_last_char_extends_until_the_vocals_go_quiet() -> None:

    timings = [frame_times(0, 2)]
    energy = [LOUD] * 6 + [QUIET] * 2 + [LOUD] * 2

    assert_ends(extend_ends(timings, energy, F, -30.0), [6])


def test_quiet_right_after_the_letters_keeps_the_end() -> None:

    timings = [frame_times(0, 2), frame_times(5, 6)]
    energy = [LOUD, LOUD, QUIET, QUIET, QUIET, LOUD, LOUD]

    assert_ends(extend_ends(timings, energy, F, -30.0), [2, 7])


def test_threshold_is_relative_to_the_median() -> None:

    timings = [frame_times(0, 1)]
    energy = [-20.0, -20.0, -45.0, -20.0, -5.0]

    assert_ends(extend_ends(timings, energy, F, -30.0), [5])
    assert_ends(extend_ends(timings, energy, F, -20.0), [2])


def test_frame_numbers_survive_float_rounding() -> None:

    timings = [frame_times(0, 2), frame_times(29, 30)]

    assert_ends(extend_ends(timings, [LOUD] * 31, F, -30.0), [29, 31])


def test_starts_and_confidence_never_change() -> None:

    timings = [frame_times(0, 2, 0.9), frame_times(6, 8, 0.7)]
    result = extend_ends(timings, [LOUD] * 10, F, -30.0)

    assert [(t.start, t.confidence) for t in result] == [(t.start, t.confidence) for t in timings]


def test_extend_ends_of_nothing_is_nothing() -> None:

    assert extend_ends([], [], F, -30.0) == []


def test_shift_starts_moves_only_starts_earlier() -> None:

    timings = [CharTiming(0.5, 0.6, 0.9), CharTiming(1.0, 1.2, 0.7)]
    shifted = shift_starts(timings, 0.03)

    assert [t.start for t in shifted] == pytest.approx([0.47, 0.97])
    assert [(t.end, t.confidence) for t in shifted] == [(0.6, 0.9), (1.2, 0.7)]


def test_shift_starts_never_goes_below_zero() -> None:

    assert shift_starts([CharTiming(0.01, 0.1, 0.9)], 0.03) == [CharTiming(0.0, 0.1, 0.9)]


def test_shift_starts_of_nothing_is_nothing() -> None:

    assert shift_starts([], 0.03) == []


def test_shifted_starts_become_the_previous_ends() -> None:

    timings = shift_starts([frame_times(0, 2), frame_times(6, 8)], 0.04)

    assert_ends(extend_ends(timings, [LOUD] * 10, F, -30.0), [4, 10])
    assert timings[1].start == pytest.approx(4 * F)


def test_off_grid_start_never_overlaps_the_previous_end() -> None:

    timings = shift_starts([frame_times(0, 2), frame_times(9, 11)], 0.03)
    result = extend_ends(timings, [LOUD] * 20, F, -30.0)

    assert result[0].end == pytest.approx(result[1].start)
    assert result[1].start == pytest.approx(0.15)
