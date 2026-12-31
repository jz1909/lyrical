from dataclasses import dataclass

GAP_S = 5.0
DOTS = 4
DOT_S = 1.0
LEAD_S = DOTS * DOT_S
SLOTS = 2

assert LEAD_S < GAP_S, "the countdown must fit inside a gap"


@dataclass(frozen=True)
class LineSlot:
    slot: int
    show: float
    hide: float


@dataclass(frozen=True)
class Countdown:
    start: float
    end: float


def gaps(spans: list[tuple[float, float]]) -> list[float]:

    prev_ends = [0.0] + [end for _, end in spans]
    return [start - prev_end for (start, _), prev_end in zip(spans, prev_ends, strict=False)]


def schedule(spans: list[tuple[float, float]]) -> list[LineSlot]:

    slots = []
    first, section_show = 0, 0.0
    for i, ((start, end), gap) in enumerate(zip(spans, gaps(spans), strict=True)):
        if i == 0 or gap > GAP_S:
            first, section_show = i, max(0.0, start - LEAD_S)
        k = i - first
        show = section_show if k < SLOTS else spans[i - SLOTS][1]
        slots.append(LineSlot(slot=k % SLOTS, show=show, hide=end))
    return slots


def countdowns(spans: list[tuple[float, float]]) -> list[Countdown]:

    return [
        Countdown(start=start - LEAD_S, end=start)
        for (start, _), gap in zip(spans, gaps(spans), strict=True)
        if gap > GAP_S
    ]


def dot_steps(countdown: Countdown) -> list[tuple[float, float, int]]:

    return [
        (countdown.start + i * DOT_S, countdown.start + (i + 1) * DOT_S, DOTS - i)
        for i in range(DOTS)
    ]
