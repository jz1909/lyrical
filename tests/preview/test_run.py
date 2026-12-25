from pathlib import Path

import pytest

from lyrical.background import plain_background
from lyrical.ingest.lyrics import split_line
from lyrical.preview import run
from lyrical.preview.run import mpv_command, run_preview
from lyrical.song.io import save
from lyrical.song.model import Audio, Line, SongDocument


@pytest.fixture
def song(tmp_path: Path) -> Path:

    line = Line(text="我们", chars=split_line("我们"), translation="We")
    for ch, pinyin, start in zip(line.chars, ["wo3", "men5"], [1.0, 1.5], strict=True):
        ch.pinyin, ch.start, ch.end = pinyin, start, start + 0.4
    audio = Audio(path="song.mp3", sha256="0" * 64, duration_s=10.0, sample_rate=44100)
    path = tmp_path / "song.json"
    save(SongDocument(audio=audio, lines=[line]), path)
    return path


def test_mpv_command_plays_audio_with_looped_background_and_subtitles(tmp_path: Path) -> None:

    command = mpv_command(tmp_path / "s.ass", tmp_path / "s.mp3", tmp_path / "bg.png", 237.1)
    assert command[:2] == ["mpv", str(tmp_path / "s.mp3")]
    assert f"--external-file={tmp_path / 'bg.png'}" in command
    assert any(arg.startswith("--lavfi-complex=[vid1]loop=loop=-1") for arg in command)
    assert "--end=237.1" in command
    assert f"--sub-file={tmp_path / 's.ass'}" in command


def test_plain_background_is_a_png(tmp_path: Path) -> None:

    path = plain_background(tmp_path / "bg.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_run_preview_writes_ass_and_starts_mpv(
    song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    commands = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, check: commands.append(command))

    ass_path = run_preview(song, None)

    assert ass_path == tmp_path / "song.ass"
    assert "我" in ass_path.read_text(encoding="utf-8")
    assert (tmp_path / "song.bg.png").exists()
    assert len(commands) == 1
    assert str(tmp_path / "song.mp3") in commands[0]
