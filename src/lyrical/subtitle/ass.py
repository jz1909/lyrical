import pysubs2
from pypinyin.contrib.tone_convert import tone3_to_tone

from lyrical.song.model import Line, SongDocument
from lyrical.subtitle.schedule import Countdown, LineSlot, countdowns, dot_steps, schedule

WIDTH, HEIGHT = 1920, 1080
MARGIN = 80
MAX_LINE_WIDTH = WIDTH - 2 * MARGIN
FONT = "Noto Sans CJK SC"

HANZI_SIZE = 96
PINYIN_SIZE = 40
TRANSLATION_SIZE = 48
COUNTDOWN_SIZE = 48
LATIN_WIDTH = 0.55
SPACE_WIDTH = 0.5

HANZI_Y = (620, 900)
PINYIN_ABOVE = HANZI_SIZE + 12
TRANSLATION_BELOW = TRANSLATION_SIZE + 40
COUNTDOWN_Y = HANZI_Y[0] - PINYIN_ABOVE - PINYIN_SIZE - 24
DOT = "●"

WHITE = pysubs2.Color(255, 255, 255)
SUNG = pysubs2.Color(255, 200, 40)
OUTLINE = pysubs2.Color(0, 0, 0)


def make_style(size: float, primary: pysubs2.Color, secondary: pysubs2.Color) -> pysubs2.SSAStyle:

    return pysubs2.SSAStyle(
        fontname=FONT,
        fontsize=size,
        primarycolor=primary,
        secondarycolor=secondary,
        outlinecolor=OUTLINE,
        outline=3,
        shadow=0,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
    )


def char_widths(line: Line) -> list[float]:

    return [1.0 if ch.kind == "han" else LATIN_WIDTH * len(ch.c) for ch in line.chars]


def space_before(line: Line) -> list[bool]:

    spaces = []
    pos = 0
    for i, ch in enumerate(line.chars):
        found = line.text.index(ch.c, pos)
        spaces.append(i > 0 and found > pos)
        pos = found + len(ch.c)
    return spaces


def char_centers(line: Line, slot: int) -> tuple[list[float], float]:

    widths = char_widths(line)
    gaps = [SPACE_WIDTH if spaced else 0.0 for spaced in space_before(line)]
    units = sum(widths) + sum(gaps)
    size = min(HANZI_SIZE, MAX_LINE_WIDTH / units)

    x = MARGIN if slot == 0 else WIDTH - MARGIN - units * size
    centers = []
    for width, gap in zip(widths, gaps, strict=True):
        x += gap * size
        centers.append(x + width * size / 2)
        x += width * size
    return centers, size


def centiseconds(seconds: float) -> int:

    return round(seconds * 100)


def line_span(line: Line) -> tuple[float, float]:

    if line.start is None or line.end is None:
        raise ValueError(f"line {line.text!r} has no timing; run align first")
    return line.start, line.end


def line_events(line: Line, timing: LineSlot) -> list[pysubs2.SSAEvent]:

    show_ms, hide_ms = round(timing.show * 1000), round(timing.hide * 1000)
    centers, size = char_centers(line, timing.slot)
    hanzi_y = HANZI_Y[timing.slot]
    pinyin_y = hanzi_y - round(PINYIN_ABOVE * size / HANZI_SIZE)
    pinyin_size = PINYIN_SIZE * size / HANZI_SIZE
    events = []

    for ch, x in zip(line.chars, centers, strict=True):
        if ch.start is None or ch.end is None:
            raise ValueError(f"{ch.c!r} has no timing; run align first")
        delay = centiseconds(ch.start - timing.show)
        sweep = centiseconds(ch.end - ch.start)
        tags = f"{{\\pos({x:.0f},{hanzi_y})\\fs{size:.0f}\\k{delay}}}{{\\kf{sweep}}}"
        events.append(pysubs2.SSAEvent(start=show_ms, end=hide_ms, style="Hanzi", text=tags + ch.c))

        if ch.pinyin is not None:
            tags = f"{{\\pos({x:.0f},{pinyin_y})\\fs{pinyin_size:.0f}}}"
            text = tags + tone3_to_tone(ch.pinyin)
            events.append(pysubs2.SSAEvent(start=show_ms, end=hide_ms, style="Pinyin", text=text))

    if line.translation is not None:
        align, x = (1, MARGIN) if timing.slot == 0 else (3, WIDTH - MARGIN)
        y = hanzi_y + TRANSLATION_BELOW
        text = f"{{\\an{align}\\pos({x},{y})}}{line.translation}"
        events.append(pysubs2.SSAEvent(start=show_ms, end=hide_ms, style="Translation", text=text))

    return events


def countdown_events(countdown: Countdown) -> list[pysubs2.SSAEvent]:

    return [
        pysubs2.SSAEvent(
            start=round(start * 1000),
            end=round(end * 1000),
            style="Countdown",
            text=f"{{\\an1\\pos({MARGIN},{COUNTDOWN_Y})}}" + " ".join([DOT] * dots),
        )
        for start, end, dots in dot_steps(countdown)
    ]


def build_ass(doc: SongDocument) -> pysubs2.SSAFile:

    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(WIDTH)
    subs.info["PlayResY"] = str(HEIGHT)
    subs.info["WrapStyle"] = "2"
    subs.styles["Hanzi"] = make_style(HANZI_SIZE, SUNG, WHITE)
    subs.styles["Pinyin"] = make_style(PINYIN_SIZE, WHITE, WHITE)
    subs.styles["Translation"] = make_style(TRANSLATION_SIZE, WHITE, WHITE)
    subs.styles["Countdown"] = make_style(COUNTDOWN_SIZE, SUNG, SUNG)

    spans = [line_span(line) for line in doc.lines]
    for line, timing in zip(doc.lines, schedule(spans), strict=True):
        subs.events.extend(line_events(line, timing))
    for countdown in countdowns(spans):
        subs.events.extend(countdown_events(countdown))
    return subs
