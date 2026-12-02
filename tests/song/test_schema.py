from lyrical.song.schema import SCHEMA_PATH, render_schema


def test_committed_schema_is_up_to_date() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == render_schema(), (
        "schemas/song.v1.schema.json is stale. Run: uv run python -m lyrical.song.schema"
    )
