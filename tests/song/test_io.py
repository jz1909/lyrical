import json
from pathlib import Path

import pytest

from lyrical.song.io import load, save
from lyrical.song.model import SongDocument


def test_round_trip(doc: SongDocument, tmp_path: Path) -> None:
    path = tmp_path / "song.json"
    save(doc, path)
    assert load(path) == doc


def test_traditional_script_stays_intact(doc: SongDocument, tmp_path: Path) -> None:
    """Hard rule 2: Traditional characters must survive save/load byte for byte."""
    path = tmp_path / "song.json"
    save(doc, path)

    raw = path.read_text(encoding="utf-8")
    assert "我們還是" in raw  # written as real characters, not \\u escapes
    assert "们" not in raw and "还" not in raw  # no Simplified forms crept in

    loaded = load(path)
    assert loaded.lines[0].text.encode("utf-8") == "我們還是".encode()


def test_unknown_schema_version_rejected(doc: SongDocument, tmp_path: Path) -> None:
    path = tmp_path / "song.json"
    data = json.loads(doc.model_dump_json())
    data["schema_version"] = "2"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="not supported"):
        load(path)
