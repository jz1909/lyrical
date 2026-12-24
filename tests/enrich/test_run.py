from datetime import UTC, datetime
from pathlib import Path

from lyrical.enrich.run import run_enrich
from lyrical.enrich.translate import TEMPERATURE
from lyrical.ingest.lyrics import split_line
from lyrical.song.io import load, save
from lyrical.song.model import Audio, Line, Provenance, SongDocument, StageRun


def write_ingested_song(path: Path) -> SongDocument:

    lines = [Line(text=t, chars=split_line(t)) for t in ["我们还是", "喜欢 baby"]]
    audio = Audio(path="song.mp3", sha256="0" * 64, duration_s=10.0, sample_rate=44100)
    ingest = StageRun(tool_version="0.0.1", ran_at=datetime(2026, 1, 1, tzinfo=UTC))
    doc = SongDocument(audio=audio, lines=lines, provenance=Provenance(ingest=ingest))
    save(doc, path)
    return doc


def test_run_enrich(tmp_path: Path, fake_openai) -> None:

    song_path = tmp_path / "song.json"
    ingested = write_ingested_song(song_path)
    fake_openai.reply_with(["We still", "love you baby"])

    doc = run_enrich(song_path, fake_openai, "test-model")

    assert [ch.pinyin for ch in doc.lines[0].chars] == ["wo3", "men5", "hai2", "shi4"]
    assert [ch.pinyin for ch in doc.lines[1].chars] == ["xi3", "huan1", None]
    assert [line.translation for line in doc.lines] == ["We still", "love you baby"]
    assert [line.text for line in doc.lines] == ["我们还是", "喜欢 baby"]
    assert doc.audio == ingested.audio
    assert doc.provenance.ingest == ingested.provenance.ingest
    assert doc.provenance.enrich is not None
    assert doc.provenance.enrich.params == {"model": "test-model", "temperature": TEMPERATURE}
    assert load(song_path) == doc
