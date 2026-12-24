from pathlib import Path

import pytest

from lyrical.align import separate
from lyrical.align.separate import separate_vocals


def test_cached_vocals_skip_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"cached")

    def fail(name: str) -> None:

        raise AssertionError("model should not load on a cache hit")

    monkeypatch.setattr(separate, "get_model", fail)
    assert separate_vocals(tmp_path / "song.mp3", vocals, "cpu") == vocals
