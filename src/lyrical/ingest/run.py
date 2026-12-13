import os
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from lyrical.audio import hash_audio_file, probe_metadata
from lyrical.ingest.lyrics import clean_lyrics, split_line
from lyrical.ingest.script import to_simplified
from lyrical.song.io import save
from lyrical.song.model import Audio, Line, Provenance, SongDocument, StageRun


def run_ingest(audio_path: Path, lyrics_path: Path, output_path: Path) -> SongDocument:

    probed_metadata = probe_metadata(audio_path)
    duration = probed_metadata.duration_s
    sample_rate = probed_metadata.sample_rate
    sha_hash = hash_audio_file(audio_path)

    relative_audio_path = os.path.relpath(audio_path, output_path.parent)
    new_audio = Audio(
        path=relative_audio_path, sha256=sha_hash, duration_s=duration, sample_rate=sample_rate
    )

    lines = []

    with open(lyrics_path, encoding="utf-8") as file:
        content = file.read()
        simplified_conversion = to_simplified(content)
        cleaned = clean_lyrics(simplified_conversion)

        for line in cleaned:
            new_line = Line(text=line, chars=split_line(line))
            lines.append(new_line)

    if not lines:
        raise ValueError(f"No sung lines found in {lyrics_path}")

    new_stage_run = StageRun(tool_version=version("lyrical"), ran_at=datetime.now(UTC), params={})
    new_provenance = Provenance(ingest=new_stage_run)
    new_song_doc = SongDocument(audio=new_audio, lines=lines, provenance=new_provenance)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save(new_song_doc, output_path)

    return new_song_doc
