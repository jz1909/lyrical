import pytest

from lyrical.subtitle.schedule import (
    DOT_S,
    DOTS,
    GAP_S,
    LEAD_S,
    Countdown,
    LineSlot,
    countdowns,
    dot_steps,
    gaps,
    schedule,
)

INTRO = 10.0


def section(start: float, count: int, length: float = 2.0, breath: float = 0.5) -> list:

    return [
        (start + i * (length + breath), start + i * (length + breath) + length)
        for i in range(count)
    ]


def test_gaps_measure_from_song_start_then_previous_end() -> None:

    assert gaps([(3.0, 5.0), (5.5, 7.0)]) == [3.0, 0.5]


def test_slots_alternate_top_and_bottom() -> None:

    assert [s.slot for s in schedule(section(INTRO, 5))] == [0, 1, 0, 1, 0]


def test_first_two_lines_appear_together_before_singing() -> None:

    slots = schedule(section(INTRO, 3))
    assert slots[0].show == slots[1].show == INTRO - LEAD_S


def test_later_line_appears_when_the_line_two_before_ends() -> None:

    spans = section(INTRO, 4)
    slots = schedule(spans)
    assert slots[2].show == spans[0][1]
    assert slots[3].show == spans[1][1]


def test_line_hides_at_its_own_end() -> None:

    spans = section(INTRO, 3)
    assert [s.hide for s in schedule(spans)] == [end for _, end in spans]


def test_long_gap_starts_a_new_section_at_the_top() -> None:

    first = section(INTRO, 3)
    restart = first[-1][1] + GAP_S + 3.0
    slots = schedule(first + section(restart, 2))
    assert [s.slot for s in slots] == [0, 1, 0, 0, 1]
    assert slots[3] == LineSlot(slot=0, show=restart - LEAD_S, hide=restart + 2.0)
    assert slots[3].show > slots[2].hide


def test_short_gap_keeps_the_section_going() -> None:

    first = section(INTRO, 3)
    spans = first + section(first[-1][1] + GAP_S - 0.5, 1)
    assert [s.slot for s in schedule(spans)] == [0, 1, 0, 1]
    assert countdowns(spans) == [Countdown(INTRO - LEAD_S, INTRO)]


def test_short_intro_clamps_to_zero_without_countdown() -> None:

    spans = section(1.0, 2)
    assert schedule(spans)[0].show == 0.0
    assert countdowns(spans) == []


def test_countdown_before_long_intro_and_interlude() -> None:

    first = section(INTRO, 2)
    restart = first[-1][1] + 12.0
    starts = [c.end for c in countdowns(first + section(restart, 2))]
    assert starts == [INTRO, restart]


def test_dots_count_down_and_last_leaves_when_singing_starts() -> None:

    steps = dot_steps(Countdown(INTRO - LEAD_S, INTRO))
    assert [dots for _, _, dots in steps] == list(range(DOTS, 0, -1))
    assert steps[0][0] == INTRO - LEAD_S
    assert steps[-1][1] == pytest.approx(INTRO)
    assert all(end - start == pytest.approx(DOT_S) for start, end, _ in steps)


def test_queued_line_never_shows_after_it_starts() -> None:

    spans = section(INTRO, 6, breath=0.0) + section(60.0, 3)
    assert all(s.show <= start for s, (start, _) in zip(schedule(spans), spans, strict=True))


def test_empty_song() -> None:

    assert schedule([]) == []
    assert countdowns([]) == []
