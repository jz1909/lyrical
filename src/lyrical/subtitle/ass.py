import pysubs2
from pypinyin.contrib.tone_convert import tone3_to_tone

from lyrical.song.model import Line, SongDocument

WIDTH, HEIGHT = 1920, 1080
MAX_LINE_WIDTH = 1760
FONT = "Noto Sans CJK SC"

HANZI_SIZE = 96
PINYIN_SIZE = 40
TRANSLATION_SIZE = 48
LATIN_WIDTH = 0.55
SPACE_WIDTH = 0.5

HANZI_Y = 640
PINYIN_Y = HANZI_Y - HANZI_SIZE - 12
TRANSLATION_Y = HANZI_Y + TRANSLATION_SIZE + 40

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


def char_centers(line: Line) -> tuple[list[float], float]:

    widths = char_widths(line)
    gaps = [SPACE_WIDTH if spaced else 0.0 for spaced in space_before(line)]
    units = sum(widths) + sum(gaps)
    size = min(HANZI_SIZE, MAX_LINE_WIDTH / units)

    x = (WIDTH - units * size) / 2
    centers = []
    for width, gap in zip(widths, gaps, strict=True):
        x += gap * size
        centers.append(x + width * size / 2)
        x += width * size
    return centers, size


def centiseconds(seconds: float) -> int:

    return round(seconds * 100)


def line_events(line: Line) -> list[pysubs2.SSAEvent]:

    if line.start is None or line.end is None:
        raise ValueError(f"line {line.text!r} has no timing; run align first")

    start_ms, end_ms = round(line.start * 1000), round(line.end * 1000)
    centers, size = char_centers(line)
    pinyin_size = PINYIN_SIZE * size / HANZI_SIZE
    events = []

    for ch, x in zip(line.chars, centers, strict=True):
        if ch.start is None or ch.end is None:
            raise ValueError(f"{ch.c!r} has no timing; run align first")
        delay = centiseconds(ch.start - line.start)
        sweep = centiseconds(ch.end - ch.start)
        tags = f"{{\\pos({x:.0f},{HANZI_Y})\\fs{size:.0f}\\k{delay}}}{{\\kf{sweep}}}"
        events.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, style="Hanzi", text=tags + ch.c))

        if ch.pinyin is not None:
            tags = f"{{\\pos({x:.0f},{PINYIN_Y})\\fs{pinyin_size:.0f}}}"
            text = tags + tone3_to_tone(ch.pinyin)
            events.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, style="Pinyin", text=text))

    if line.translation is not None:
        text = f"{{\\pos({WIDTH // 2},{TRANSLATION_Y})}}{line.translation}"
        events.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, style="Translation", text=text))

    return events


def build_ass(doc: SongDocument) -> pysubs2.SSAFile:

    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(WIDTH)
    subs.info["PlayResY"] = str(HEIGHT)
    subs.info["WrapStyle"] = "2"
    subs.styles["Hanzi"] = make_style(HANZI_SIZE, SUNG, WHITE)
    subs.styles["Pinyin"] = make_style(PINYIN_SIZE, WHITE, WHITE)
    subs.styles["Translation"] = make_style(TRANSLATION_SIZE, WHITE, WHITE)
    for line in doc.lines:
        subs.events.extend(line_events(line))
    return subs
