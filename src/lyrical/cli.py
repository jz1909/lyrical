from pathlib import Path
from typing import Annotated

import typer

from lyrical.ingest.run import run_ingest

app = typer.Typer(no_args_is_help=True)


@app.command()
def ingest(
    audio: Path, lyrics: Path, output: Annotated[Path, typer.Option("-o", "--output")]
) -> None:
    doc = run_ingest(audio, lyrics, output)
    print(f"Wrote {output} ({len(doc.lines)} lines)")


@app.command()
def enrich():
    print("Not implemented yet")


@app.command()
def align():
    print("Not implemented yet")


@app.command()
def preview():
    print("Not implemented yet")


@app.command()
def render():
    print("Not implemented yet")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
