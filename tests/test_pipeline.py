import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from openai import OpenAI

from lyrical.align import core
from lyrical.align import run as align_run
from lyrical.pipeline import run_pipeline
from lyrical.song.io import load


class FakeOpenAI:
    def __init__(self, english: list[str]) -> None:

        self.responses = self
        self.english = english

    def create(self, **kwargs: object) -> SimpleNamespace:

        translations = [{"line": i, "english": e} for i, e in enumerate(self.english, start=1)]
        return SimpleNamespace(output_text=json.dumps({"translations": translations}))


def test_run_pipeline_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    audio = tmp_path / "song.mp3"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-y", str(audio)],
        check=True,
        capture_output=True,
    )
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("我們還是\n在一起\n", encoding="utf-8")

    def fake_emissions(model: object, waveform: torch.Tensor, device: str) -> torch.Tensor:

        frames = (waveform.shape[1] - 400) // 320 + 1
        return torch.randn(frames, 28, generator=torch.Generator().manual_seed(0)).log_softmax(-1)

    monkeypatch.setattr(
        align_run, "separate_vocals", lambda audio_path, vocals_path, device: audio_path
    )
    monkeypatch.setattr(align_run, "load_model", lambda device: None)
    monkeypatch.setattr(core, "compute_emissions", fake_emissions)

    out_dir = tmp_path / "out"
    video = run_pipeline(
        audio,
        lyrics,
        out_dir,
        cast(OpenAI, FakeOpenAI(["We still", "together"])),
        "m",
        tmp_path / "cache",
        "cpu",
        None,
    )

    assert video == out_dir / "song.mp4"
    assert video.stat().st_size > 0
    doc = load(out_dir / "song.json")
    assert [line.text for line in doc.lines] == ["我们还是", "在一起"]
    assert [line.translation for line in doc.lines] == ["We still", "together"]
    assert all(ch.pinyin and ch.start is not None for line in doc.lines for ch in line.chars)
    assert doc.provenance.ingest and doc.provenance.enrich and doc.provenance.align
    assert (out_dir / "song.ass").exists()
