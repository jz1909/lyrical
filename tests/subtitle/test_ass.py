import re

import pytest

from lyrical.ingest.lyrics import split_line
from lyrical.song.model import Audio, Line, SongDocument
from lyrical.subtitle.ass import HANZI_SIZE, MARGIN, MAX_LINE_WIDTH, WIDTH, build_ass, char_centers
from lyrical.subtitle.schedule import DOT_S, LEAD_S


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


def test_every_event_of_a_line_shares_its_show_and_hide() -> None:

    subs = build_ass(song(timed_line("我们", ["wo3", "men5"], start=10.0)))
    show = round((10.0 - LEAD_S) * 1000)
    assert {(e.start, e.end) for e in subs.events if e.style != "Countdown"} == {(show, 10900)}


def test_pinyin_shows_tone_marks() -> None:

    subs = build_ass(song(timed_line("我们女", ["wo3", "men5", "nü3"])))
    pinyin = [re.sub(r"\{.*?\}", "", e.text) for e in subs.events if e.style == "Pinyin"]
    assert pinyin == ["wǒ", "men", "nǚ"]


def test_karaoke_delay_counts_from_when_the_line_appears() -> None:

    subs = build_ass(song(timed_line("我们", ["wo3", "men5"], start=1.0, step=0.5)))
    hanzi = [e.text for e in subs.events if e.style == "Hanzi"]
    assert hanzi[0].endswith(r"\k100}{\kf40}我")
    assert hanzi[1].endswith(r"\k150}{\kf40}们")


def test_queued_line_sweeps_late_by_its_wait() -> None:

    first, second = timed_line("我", ["wo3"], start=10.0), timed_line("们", ["men5"], start=11.0)
    subs = build_ass(song(first, second))
    hanzi = [e.text for e in subs.events if e.style == "Hanzi"]
    wait = round((11.0 - (10.0 - LEAD_S)) * 100)
    assert hanzi[1].endswith(rf"\k{wait}}}{{\kf40}}们")


def test_countdown_before_a_long_intro() -> None:

    subs = build_ass(song(timed_line("我们", ["wo3", "men5"], start=20.0)))
    dots = [e for e in subs.events if e.style == "Countdown"]
    assert [e.text.count("●") for e in dots] == [4, 3, 2, 1]
    assert dots[-1].end == 20000
    assert dots[0].end - dots[0].start == round(DOT_S * 1000)


def test_top_slot_is_left_aligned_and_bottom_right_aligned() -> None:

    line = timed_line("我们", ["wo3", "men5"])
    top, size = char_centers(line, 0)
    bottom, _ = char_centers(line, 1)
    assert size == HANZI_SIZE
    assert top[0] - size / 2 == pytest.approx(MARGIN)
    assert bottom[-1] + size / 2 == pytest.approx(WIDTH - MARGIN)


def test_long_line_shrinks_to_fit() -> None:

    text = "我" * 30
    centers, size = char_centers(timed_line(text, ["wo3"] * 30), 0)
    assert size < HANZI_SIZE
    assert centers[-1] - centers[0] + size == pytest.approx(MAX_LINE_WIDTH)


def test_space_in_lyrics_adds_a_gap() -> None:

    together, _ = char_centers(timed_line("我们", ["wo3", "men5"]), 0)
    apart, _ = char_centers(timed_line("我 们", ["wo3", "men5"]), 0)
    assert apart[1] - apart[0] > together[1] - together[0]


def test_unaligned_song_is_rejected() -> None:

    line = Line(text="我", chars=split_line("我"))
    with pytest.raises(ValueError, match="run align first"):
        build_ass(song(line))


def test_canvas_and_styles() -> None:

    subs = build_ass(song(timed_line("我", ["wo3"])))
    assert subs.info["PlayResX"] == "1920"
    assert subs.info["PlayResY"] == "1080"
    assert {"Hanzi", "Pinyin", "Translation", "Countdown"} <= set(subs.styles)
