from collections.abc import Callable
from pathlib import Path

import pytest

from lyrical.song.model import Audio, Char, Line, SongDocument


@pytest.fixture
def doc() -> SongDocument:
    """A small, valid, fully filled-in song document (lyrics written for tests)."""
    chars = [
        Char(c="我", kind="han", pinyin="wo3", start=1.0, end=1.3, confidence=0.9),
        Char(c="们", kind="han", pinyin="men5", start=1.3, end=1.6, confidence=0.8),
        Char(c="还", kind="han", pinyin="hai2", start=1.6, end=2.0, confidence=0.9),
        Char(c="是", kind="han", pinyin="shi4", start=2.0, end=2.4, confidence=0.7),
    ]
    line = Line(
        text="我们还是",
        chars=chars,
        translation="We still",
    )
    audio = Audio(path="song.mp3", sha256="0" * 64, duration_s=10.0, sample_rate=44100)
    return SongDocument(audio=audio, lines=[line])


Interval = tuple[float, float, str]


def tier(intervals: list[Interval]) -> list[str]:

    lines = [
        '\t\tclass = "IntervalTier"',
        '\t\tname = "None"',
        "\t\txmin = 0.0",
        f"\t\txmax = {intervals[-1][1]}",
        f"\t\tintervals: size = {len(intervals)}",
    ]
    for i, (start, end, text) in enumerate(intervals, start=1):
        lines += [
            f"\t\t\tintervals [{i}]:",
            f"\t\t\t\txmin = {start}",
            f"\t\t\t\txmax = {end}",
            f'\t\t\t\ttext = "{text}"',
        ]
    return lines


def textgrid(chars: list[Interval]) -> str:

    end = chars[-1][1]
    phones = [(0.0, end, "w")]
    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0.0",
        f"xmax = {end}",
        "tiers? <exists>",
        "size = 2",
        "item []:",
        "\titem [1]:",
        *tier(chars),
        "\titem [2]:",
        *tier(phones),
    ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def make_clip(tmp_path: Path) -> Callable[[str, str, list[Interval]], Path]:

    def make(folder: str, stem: str, intervals: list[Interval]) -> Path:

        path = tmp_path / folder / f"{stem}.TextGrid"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textgrid(intervals), encoding="utf-8")
        return path

    return make
