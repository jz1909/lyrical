import subprocess
from pathlib import Path

import ffmpeg
import pytest

from lyrical.ingest.lyrics import split_line
from lyrical.render import run
from lyrical.render.run import run_render
from lyrical.song.io import save
from lyrical.song.model import Audio, Line, SongDocument


def tone(path: Path, seconds: float) -> Path:

    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-y", str(path)],
        check=True,
        capture_output=True,
    )
    return path


def aligned_song(folder: Path) -> Path:

    folder.mkdir(parents=True, exist_ok=True)
    tone(folder / "song.mp3", 2)
    line = Line(text="我们", chars=split_line("我们"), translation="We")
    for ch, pinyin, start in zip(line.chars, ["wo3", "men5"], [0.2, 1.0], strict=True):
        ch.pinyin, ch.start, ch.end = pinyin, start, start + 0.6
    audio = Audio(path="song.mp3", sha256="0" * 64, duration_s=2.0, sample_rate=44100)
    path = folder / "song.json"
    save(SongDocument(audio=audio, lines=[line]), path)
    return path


def streams(path: Path) -> dict[str, dict]:

    return {s["codec_type"]: s for s in ffmpeg.probe(str(path))["streams"]}


@pytest.mark.parametrize("folder", ["plain", "a:b, c'd"])
def test_render_makes_a_1080p_h264_aac_mp4(tmp_path: Path, folder: str) -> None:

    song = aligned_song(tmp_path / folder)
    out = run_render(song, tmp_path / folder / "song.mp4", None)

    s = streams(out)
    assert s["video"]["codec_name"] == "h264"
    assert (s["video"]["width"], s["video"]["height"]) == (1920, 1080)
    assert s["audio"]["codec_name"] == "aac"
    assert float(ffmpeg.probe(str(out))["format"]["duration"]) == pytest.approx(2.0, abs=0.1)


def test_render_fills_frame_with_non_16_9_image(tmp_path: Path) -> None:

    song = aligned_song(tmp_path)
    image = tmp_path / "tall.png"
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=600x900",
            "-frames:v",
            "1",
            "-y",
            str(image),
        ],
        check=True,
        capture_output=True,
    )
    out = run_render(song, tmp_path / "song.mp4", image)
    s = streams(out)
    assert (s["video"]["width"], s["video"]["height"]) == (1920, 1080)
    assert s["video"].get("sample_aspect_ratio", "1:1") == "1:1"


def record_audio(monkeypatch: pytest.MonkeyPatch) -> list[Path]:

    used = []

    def fake_encode(ass: Path, audio: Path, image: Path, duration: float, out: Path) -> Path:

        used.append(audio)
        return out

    monkeypatch.setattr(run, "encode_video", fake_encode)
    return used


def test_render_uses_the_mix_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    used = record_audio(monkeypatch)
    song = aligned_song(tmp_path)

    run_render(song, tmp_path / "song.mp4", None, cache_dir=tmp_path / "cache")

    assert used == [tmp_path / "song.mp3"]


def test_render_instrumental_uses_the_cached_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    used = record_audio(monkeypatch)
    song = aligned_song(tmp_path)
    stem = tmp_path / "cache" / ("0" * 64) / "instrumental.wav"
    stem.parent.mkdir(parents=True)
    stem.write_bytes(b"wav")

    run_render(song, tmp_path / "song.mp4", None, instrumental=True, cache_dir=tmp_path / "cache")

    assert used == [stem]


def test_render_instrumental_without_cache_says_to_align(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    record_audio(monkeypatch)
    song = aligned_song(tmp_path)

    with pytest.raises(FileNotFoundError, match="lyrical align"):
        run_render(
            song, tmp_path / "song.mp4", None, instrumental=True, cache_dir=tmp_path / "cache"
        )
