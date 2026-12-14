from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from openai import OpenAI

from lyrical.enrich.pinyin import add_pinyin
from lyrical.enrich.translate import TEMPERATURE, add_translations
from lyrical.song.io import load, save
from lyrical.song.model import SongDocument, StageRun


def run_enrich(song_path: Path, client: OpenAI, model: str) -> SongDocument:

    curr_song_doc = load(song_path)
    for line in curr_song_doc.lines:
        add_pinyin(line)
    add_translations(client, model, curr_song_doc.lines)

    curr_song_doc.provenance.enrich = StageRun(
        tool_version=version("lyrical"),
        ran_at=datetime.now(UTC),
        params={"model": model, "temperature": TEMPERATURE},
    )

    save(curr_song_doc, song_path)
    return curr_song_doc
