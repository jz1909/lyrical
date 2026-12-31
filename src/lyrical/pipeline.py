from pathlib import Path

from openai import OpenAI

from lyrical.align.run import run_align
from lyrical.enrich.run import run_enrich
from lyrical.ingest.run import run_ingest
from lyrical.render.run import run_render


def run_pipeline(
    audio_path: Path,
    lyrics_path: Path,
    out_dir: Path,
    client: OpenAI,
    model: str,
    cache_dir: Path,
    device: str,
    image_path: Path | None,
    checkpoint: Path | None = None,
    instrumental: bool = False,
) -> Path:

    song_path = out_dir / f"{audio_path.stem}.json"
    run_ingest(audio_path, lyrics_path, song_path)
    run_enrich(song_path, client, model)
    run_align(song_path, cache_dir, device, checkpoint)
    return run_render(song_path, song_path.with_suffix(".mp4"), image_path, instrumental, cache_dir)
