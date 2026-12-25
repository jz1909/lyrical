import math

import pytest

from lyrical.align.spans import CharTiming, char_timings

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
