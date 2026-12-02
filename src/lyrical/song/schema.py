import json
from pathlib import Path

from lyrical.song.model import SongDocument

SCHEMA_PATH = Path(__file__).parents[3] / "schemas" / "song.v1.schema.json"


def render_schema() -> str:
    schema = SongDocument.model_json_schema()
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    SCHEMA_PATH.write_text(render_schema(), encoding="utf-8")
    print(f"wrote {SCHEMA_PATH}")
