from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch

from lyrical.align.audio import decode_audio
from lyrical.align.core import align_chars
from lyrical.align.emissions import SAMPLE_RATE, load_checkpoint, load_model
from lyrical.align.separate import MODEL_NAME, separate_stems
from lyrical.song.io import load, save
from lyrical.song.model import SongDocument, StageRun
from lyrical.stems import stem_paths


def run_align(
    song_path: Path, cache_dir: Path, device: str, checkpoint: Path | None = None
) -> SongDocument:

    doc = load(song_path)
    audio_path = song_path.parent / doc.audio.path
    vocals_path, _ = separate_stems(audio_path, *stem_paths(cache_dir, doc.audio.sha256), device)
    waveform = torch.from_numpy(decode_audio(vocals_path, SAMPLE_RATE, 1))

    chars = [ch for line in doc.lines for ch in line.chars]
    model = load_checkpoint(checkpoint, device) if checkpoint else load_model(device)
    timings = align_chars(model, waveform, chars, device)

    for ch, timing in zip(chars, timings, strict=True):
        ch.start = timing.start
        ch.end = timing.end
        ch.confidence = timing.confidence

    doc.provenance.align = StageRun(
        tool_version=version("lyrical"),
        ran_at=datetime.now(UTC),
        params={
            "separator": MODEL_NAME,
            "aligner": "MMS_FA",
            "checkpoint": str(checkpoint) if checkpoint else None,
            "device": device,
        },
    )
    save(doc, song_path)
    return doc
