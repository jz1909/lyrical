import pytest

from lyrical.song.model import Audio, Char, Line, SongDocument


@pytest.fixture
def doc() -> SongDocument:
    """A small, valid, fully filled-in song document (lyrics written for tests)."""
    chars = [
        Char(c="我", kind="han", pinyin="wo3", start=1.0, end=1.3, confidence=0.9),
        Char(c="们", kind="han", pinyin="men5", start=1.3, end=1.6, confidence=0.8),
        Char(c="还", kind="han", pinyin="hai2", start=1.6, end=2.0, confidence=0.9),
        Char(c="是", kind="han", pinyin="shi4", start=2.0, end=2.4, confidence=0.7),
    ]
    line = Line(
        text="我们还是",
        chars=chars,
        translation="We still",
    )
    audio = Audio(path="song.mp3", sha256="0" * 64, duration_s=10.0, sample_rate=44100)
    return SongDocument(audio=audio, lines=[line])
