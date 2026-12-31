from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from openai import OpenAI

from lyrical.enrich.run import run_enrich
from lyrical.ingest.run import run_ingest
from lyrical.preview.run import run_preview
from lyrical.render.run import run_render

DEFAULT_MODEL = "gpt-5.4-2026-03-05"


app = typer.Typer(no_args_is_help=True)


@app.command()
def ingest(
    audio: Path, lyrics: Path, output: Annotated[Path, typer.Option("-o", "--output")]
) -> None:
    doc = run_ingest(audio, lyrics, output)
    print(f"Wrote {output} ({len(doc.lines)} lines)")


@app.command()
def enrich(path: Path, model: Annotated[str, typer.Option("--model")] = DEFAULT_MODEL) -> None:
    client = OpenAI()
    song_doc = run_enrich(path, client, model)
    print(f"Enriched {path} ({len(song_doc.lines)} lines, {model})")


@app.command()
def align(
    song: Path,
    device: Annotated[str | None, typer.Option("--device")] = None,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path("data/cache"),
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
) -> None:
    import torch

    from lyrical.align.run import run_align

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    doc = run_align(song, cache_dir, device, checkpoint)
    print(f"Aligned {song} ({len(doc.lines)} lines, {device})")


@app.command()
def preview(song: Path, image: Annotated[Path | None, typer.Option("--image")] = None) -> None:
    ass_path = run_preview(song, image)
    print(f"Wrote {ass_path}")


@app.command()
def plot(
    song: Path,
    start: Annotated[float, typer.Option("--start")],
    end: Annotated[float, typer.Option("--end")],
    output: Annotated[Path, typer.Option("-o", "--output")],
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path("data/cache"),
) -> None:
    from lyrical.preview.plot import plot_alignment

    print(f"Wrote {plot_alignment(song, cache_dir, start, end, output)}")


@app.command()
def render(
    song: Path,
    output: Annotated[Path, typer.Option("-o", "--output")],
    image: Annotated[Path | None, typer.Option("--image")] = None,
    instrumental: Annotated[bool, typer.Option("--instrumental")] = False,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path("data/cache"),
) -> None:
    print(f"Wrote {run_render(song, output, image, instrumental, cache_dir)}")


@app.command()
def run(
    audio: Path,
    lyrics: Path,
    output: Annotated[Path, typer.Option("-o", "--output")],
    image: Annotated[Path | None, typer.Option("--image")] = None,
    model: Annotated[str, typer.Option("--model")] = DEFAULT_MODEL,
    device: Annotated[str | None, typer.Option("--device")] = None,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path("data/cache"),
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    instrumental: Annotated[bool, typer.Option("--instrumental")] = False,
) -> None:
    import torch

    from lyrical.pipeline import run_pipeline

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    video = run_pipeline(
        audio,
        lyrics,
        output,
        OpenAI(),
        model,
        cache_dir,
        device,
        image,
        checkpoint=checkpoint,
        instrumental=instrumental,
    )
    print(f"Wrote {video}")


def main() -> None:
    load_dotenv()
    app()


if __name__ == "__main__":
    main()
