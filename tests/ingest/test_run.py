import subprocess
from pathlib import Path

import pytest

from lyrical.ingest.run import run_ingest
from lyrical.song.io import load


@pytest.fixture
def tone(tmp_path: Path) -> Path:
    path = tmp_path / "song.mp3"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-y", str(path)],
        check=True,
        capture_output=True,
    )
    return path


def test_run_ingest(tone: Path, tmp_path: Path) -> None:
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text(
        "作詞：某某\n[00:01.00]我們還是喜歡在一起，\n你好嗎！(x2)\n", encoding="utf-8"
    )
    output = tmp_path / "out" / "song.json"

    doc = run_ingest(tone, lyrics, output)

    assert [line.text for line in doc.lines] == ["我们还是喜欢在一起", "你好吗", "你好吗"]
    assert doc.audio.path == "../song.mp3"
    assert doc.audio.duration_s == pytest.approx(3.0, abs=0.1)
    assert doc.audio.sample_rate > 0
    assert len(doc.audio.sha256) == 64
    assert doc.provenance.ingest is not None
    assert all(ch.pinyin is None and ch.start is None for line in doc.lines for ch in line.chars)
    assert load(output) == doc


def test_run_ingest_rejects_empty_lyrics(tone: Path, tmp_path: Path) -> None:
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("作词：某某\n[副歌]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No sung lines"):
        run_ingest(tone, lyrics, tmp_path / "song.json")
