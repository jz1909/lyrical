from pathlib import Path

import pytest
from m4singer_clip import EvalClip
from splits import clip_seconds, make_split, subset


def clips_with_lengths(write_wav, tmp_path: Path, seconds: list[float]) -> list[EvalClip]:

    clips = []
    for i, s in enumerate(seconds):
        wav = write_wav(tmp_path / f"{i}.wav", s, rate=8000)
        clips.append(EvalClip(str(i), "s", wav, "我", (0.0,), (s,)))
    return clips


def test_make_split_puts_everyone_else_in_train_sorted() -> None:

    split = make_split({"Tenor-2", "Alto-1", "Bass-1", "Alto-2"}, {"Bass-1", "Alto-1"})

    assert split.train == ("Alto-2", "Tenor-2")
    assert split.evals == ("Alto-1", "Bass-1")


def test_make_split_raises_on_an_unknown_eval_singer() -> None:

    with pytest.raises(ValueError, match="alto-1"):
        make_split({"Alto-1", "Tenor-1"}, {"alto-1"})


def test_clip_seconds(write_wav, tmp_path: Path) -> None:

    assert clip_seconds(write_wav(tmp_path / "a.wav", 1.5, rate=16000)) == 1.5


def test_subset_reaches_the_hours_and_stops(write_wav, tmp_path: Path) -> None:

    clips = clips_with_lengths(write_wav, tmp_path, [600.0] * 10)

    assert len(subset(clips, 1.0, seed=0)) == 6
    assert len(subset(clips, 0.9, seed=0)) == 6
    assert subset(clips, 0.0, seed=0) == []


def test_smaller_subsets_are_prefixes_of_bigger_ones(write_wav, tmp_path: Path) -> None:

    clips = clips_with_lengths(
        write_wav, tmp_path, [300.0, 120.0, 600.0, 60.0, 900.0, 240.0, 480.0]
    )

    small = subset(clips, 0.2, seed=3)
    big = subset(clips, 0.6, seed=3)

    assert big[: len(small)] == small
    assert len(big) > len(small)


def test_subset_is_seeded_and_leaves_the_input_alone(write_wav, tmp_path: Path) -> None:

    clips = clips_with_lengths(write_wav, tmp_path, [60.0] * 20)
    before = list(clips)

    first = subset(clips, 0.1, seed=7)

    assert first == subset(clips, 0.1, seed=7)
    assert clips == before
