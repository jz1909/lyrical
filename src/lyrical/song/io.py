import json
from pathlib import Path

from lyrical.song.model import SongDocument

SUPPORTED_VERSION = "1"


def load(path: Path) -> SongDocument:
    data = json.loads(path.read_text(encoding="utf-8"))

    version = data.get("schema_version")
    if version != SUPPORTED_VERSION:
        raise ValueError(
            f"{path}: schema_version {version!r} is not supported (expected {SUPPORTED_VERSION!r})"
        )

    return SongDocument.model_validate(data)


def save(doc: SongDocument, path: Path) -> None:
    text = doc.model_dump_json(indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
