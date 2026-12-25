import re

import pytest

from lyrical.ingest.lyrics import split_line
from lyrical.song.model import Audio, Line, SongDocument
from lyrical.subtitle.ass import HANZI_SIZE, MAX_LINE_WIDTH, WIDTH, build_ass, char_centers


def timed_line(text: str, pinyin: list[str], start: float = 1.0, step: float = 0.5) -> Line:

    line = Line(text=text, chars=split_line(text), translation="We")
    han = iter(pinyin)
    for i, ch in enumerate(line.chars):
        ch.start, ch.end = start + i * step, start + i * step + step * 0.8
        if ch.kind == "han":
            ch.pinyin = next(han)
    return line


def song(*lines: Line) -> SongDocument:

    audio = Audio(path="song.mp3", sha256="0" * 64, duration_s=60.0, sample_rate=44100)
    return SongDocument(audio=audio, lines=list(lines))


def test_events_per_line() -> None:

    subs = build_ass(song(timed_line("我们 baby", ["wo3", "men5"])))
    styles = [e.style for e in subs.events]
    assert styles.count("Hanzi") == 3
    assert styles.count("Pinyin") == 2
    assert styles.count("Translation") == 1


def test_every_event_lasts_the_whole_line() -> None:

    subs = build_ass(song(timed_line("我们", ["wo3", "men5"], start=2.0)))
    assert {(e.start, e.end) for e in subs.events} == {(2000, 2900)}


def test_pinyin_shows_tone_marks() -> None:

    subs = build_ass(song(timed_line("我们女", ["wo3", "men5", "nü3"])))
    pinyin = [re.sub(r"\{.*?\}", "", e.text) for e in subs.events if e.style == "Pinyin"]
    assert pinyin == ["wǒ", "men", "nǚ"]


def test_karaoke_delay_and_sweep_come_from_char_times() -> None:

    subs = build_ass(song(timed_line("我们", ["wo3", "men5"], start=1.0, step=0.5)))
    hanzi = [e.text for e in subs.events if e.style == "Hanzi"]
    assert hanzi[0].endswith(r"\k0}{\kf40}我")
    assert hanzi[1].endswith(r"\k50}{\kf40}们")


def test_short_line_is_centered_at_full_size() -> None:

    centers, size = char_centers(timed_line("我们", ["wo3", "men5"]))
    assert size == HANZI_SIZE
    assert (centers[0] + centers[1]) / 2 == pytest.approx(WIDTH / 2)


def test_long_line_shrinks_to_fit() -> None:

    text = "我" * 30
    centers, size = char_centers(timed_line(text, ["wo3"] * 30))
    assert size < HANZI_SIZE
    assert centers[-1] - centers[0] + size == pytest.approx(MAX_LINE_WIDTH)


def test_space_in_lyrics_adds_a_gap() -> None:

    together, _ = char_centers(timed_line("我们", ["wo3", "men5"]))
    apart, _ = char_centers(timed_line("我 们", ["wo3", "men5"]))
    assert apart[1] - apart[0] > together[1] - together[0]


def test_unaligned_song_is_rejected() -> None:

    line = Line(text="我", chars=split_line("我"))
    with pytest.raises(ValueError, match="run align first"):
        build_ass(song(line))


def test_canvas_and_styles() -> None:

    subs = build_ass(song(timed_line("我", ["wo3"])))
    assert subs.info["PlayResX"] == "1920"
    assert subs.info["PlayResY"] == "1080"
    assert {"Hanzi", "Pinyin", "Translation"} <= set(subs.styles)
