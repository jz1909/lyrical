from pathlib import Path

import pytest
from m4singer_clip import all_singers, load_clip, load_clips, read_char_tier

INTERVALS = [(0.0, 0.4, "<SP>"), (0.4, 0.79, "写"), (0.79, 1.1, "信"), (1.1, 1.3, "<AP>")]


def test_read_char_tier_skips_silence_and_the_second_tier(make_clip) -> None:

    path = make_clip("Bass-1#听海", "0000", INTERVALS)

    assert read_char_tier(path) == [("写", 0.4, 0.79), ("信", 0.79, 1.1)]


def test_load_clip(make_clip) -> None:

    path = make_clip("Bass-1#听海", "0000", INTERVALS)

    clip = load_clip(path)

    assert clip.name == "Bass-1#听海#0000"
    assert clip.singer == "Bass-1"
    assert clip.wav_path == path.with_suffix(".wav")
    assert clip.text == "写信"
    assert clip.starts == (0.4, 0.79)
    assert clip.ends == (0.79, 1.1)


def test_load_clips_keeps_only_the_given_singers(make_clip, tmp_path: Path) -> None:

    make_clip("Alto-1#a", "0001", INTERVALS)
    make_clip("Alto-1#a", "0000", INTERVALS)
    make_clip("Alto-10#b", "0000", INTERVALS)
    make_clip("Tenor-2#c", "0000", INTERVALS)

    clips = load_clips(tmp_path, {"Alto-1"})

    assert [c.name for c in clips] == ["Alto-1#a#0000", "Alto-1#a#0001"]


def test_load_clips_raises_when_no_singer_matches(make_clip, tmp_path: Path) -> None:

    make_clip("Alto-1#a", "0000", INTERVALS)

    with pytest.raises(ValueError, match="no clips"):
        load_clips(tmp_path, {"alto-1"})


def test_all_singers(make_clip, tmp_path: Path) -> None:

    make_clip("Alto-1#a", "0000", INTERVALS)
    make_clip("Alto-1#b", "0000", INTERVALS)
    make_clip("Tenor-2#c", "0000", INTERVALS)
    (tmp_path / "meta.json").write_text("[]")

    assert all_singers(tmp_path) == {"Alto-1", "Tenor-2"}
