import itertools
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch

from lyrical.align import core, run
from lyrical.align.run import run_align
from lyrical.audio import hash_audio_file
from lyrical.ingest.lyrics import split_line
from lyrical.song.io import load, save
from lyrical.song.model import Audio, Line, Provenance, SongDocument, StageRun


@pytest.fixture
def song(tmp_path: Path) -> Path:

    audio = tmp_path / "song.mp3"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-y", str(audio)],
        check=True,
        capture_output=True,
    )
    lines = [Line(text=t, chars=split_line(t)) for t in ["我们", "好 baby"]]
    han = [c for line in lines for c in line.chars if c.kind == "han"]
    for ch, pinyin in zip(han, ["wo3", "men5", "hao3"], strict=True):
        ch.pinyin = pinyin
    doc = SongDocument(
        audio=Audio(
            path="song.mp3", sha256=hash_audio_file(audio), duration_s=3.0, sample_rate=44100
        ),
        lines=lines,
        provenance=Provenance(ingest=StageRun(tool_version="0", ran_at=datetime.now(UTC))),
    )
    path = tmp_path / "song.json"
    save(doc, path)
    return path


def test_run_align(song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    calls = {}

    def fake_separate(
        audio_path: Path, vocals_path: Path, instrumental_path: Path, device: str
    ) -> tuple[Path, Path]:

        calls["separate"] = (audio_path, vocals_path, instrumental_path)
        return audio_path, audio_path

    def fake_emissions(model: object, waveform: torch.Tensor, device: str) -> torch.Tensor:

        frames = (waveform.shape[1] - 400) // 320 + 1
        return torch.randn(frames, 28, generator=torch.Generator().manual_seed(0)).log_softmax(-1)

    monkeypatch.setattr(run, "separate_stems", fake_separate)
    monkeypatch.setattr(run, "load_model", lambda device: None)
    monkeypatch.setattr(core, "compute_emissions", fake_emissions)

    doc = run_align(song, tmp_path / "cache", "cpu")

    sha = doc.audio.sha256
    stem_dir = tmp_path / "cache" / sha
    assert calls["separate"] == (
        tmp_path / "song.mp3",
        stem_dir / "vocals.wav",
        stem_dir / "instrumental.wav",
    )
    chars = [ch for line in doc.lines for ch in line.chars]
    spans = [(ch.start, ch.end) for ch in chars if ch.start is not None and ch.end is not None]
    assert len(spans) == len(chars)
    assert all(0 < ch.confidence <= 1 for ch in chars if ch.confidence is not None)
    assert all(start < end for start, end in spans)
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans))
    assert doc.provenance.align is not None
    assert doc.provenance.align.params == {
        "separator": "htdemucs",
        "aligner": "MMS_FA",
        "checkpoint": None,
        "device": "cpu",
    }
    assert doc.provenance.ingest is not None
    assert load(song) == doc


def test_run_align_uses_and_records_the_checkpoint(
    song: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    loaded = []
    monkeypatch.setattr(run, "separate_stems", lambda audio, vocals, inst, device: (audio, audio))
    monkeypatch.setattr(run, "load_model", lambda device: loaded.append("pretrained"))
    monkeypatch.setattr(run, "load_checkpoint", lambda path, device: loaded.append(path))
    monkeypatch.setattr(
        core,
        "compute_emissions",
        lambda model, waveform, device: torch.zeros((waveform.shape[1] - 400) // 320 + 1, 28),
    )
    checkpoint = tmp_path / "runs" / "all" / "last.pt"

    doc = run_align(song, tmp_path / "cache", "cpu", checkpoint)

    assert loaded == [checkpoint]
    assert doc.provenance.align is not None
    assert doc.provenance.align.params["checkpoint"] == str(checkpoint)
