import subprocess
from pathlib import Path

import pytest

from lyrical.ingest.lyrics import split_line
from lyrical.preview.plot import plot_alignment
from lyrical.song.io import save
from lyrical.song.model import Audio, Line, SongDocument

PNG = b"\x89PNG\r\n\x1a\n"


def tone(path: Path) -> Path:

    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-y", str(path)],
        check=True,
        capture_output=True,
    )
    return path


@pytest.fixture
def song(tmp_path: Path) -> Path:

    tone(tmp_path / "song.mp3")
    line = Line(text="我们", chars=split_line("我们"))
    for ch, start in zip(line.chars, [0.5, 1.5], strict=True):
        ch.start, ch.end = start, start + 0.6
    audio = Audio(path="song.mp3", sha256="abc", duration_s=3.0, sample_rate=44100)
    path = tmp_path / "song.json"
    save(SongDocument(audio=audio, lines=[line]), path)
    return path


def test_plot_falls_back_to_the_mix(song: Path, tmp_path: Path) -> None:

    out = plot_alignment(song, tmp_path / "cache", 0.0, 3.0, tmp_path / "plot.png")
    assert out.read_bytes()[:8] == PNG


def test_plot_uses_cached_vocals(song: Path, tmp_path: Path) -> None:

    vocals = tmp_path / "cache" / "abc" / "vocals.wav"
    vocals.parent.mkdir(parents=True)
    tone(vocals)
    (tmp_path / "song.mp3").unlink()

    out = plot_alignment(song, tmp_path / "cache", 1.0, 2.0, tmp_path / "plot.png")
    assert out.read_bytes()[:8] == PNG
