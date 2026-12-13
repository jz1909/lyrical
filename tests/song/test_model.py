import pytest
from pydantic import ValidationError

from lyrical.song.model import Char, Line, SongDocument


def han(c: str) -> Char:
    return Char(c=c, kind="han")


def test_valid_doc(doc: SongDocument) -> None:
    assert doc.lines[0].text == "我们还是"


def test_line_start_end_are_derived(doc: SongDocument) -> None:
    line = doc.lines[0]
    assert (line.start, line.end) == (1.0, 2.4)


def test_line_start_end_none_before_align() -> None:
    line = Line(text="我们", chars=[han("我"), han("们")])
    assert line.start is None and line.end is None


def test_spaces_in_text_are_ignored() -> None:
    Line(text="我愛你 baby", chars=[han("我"), han("愛"), han("你"), Char(c="baby", kind="latin")])


def test_han_char_must_be_single() -> None:
    with pytest.raises(ValidationError, match="exactly one character"):
        han("我们")


def test_start_after_end_rejected() -> None:
    with pytest.raises(ValidationError, match="after end"):
        Char(c="我", kind="han", start=2.0, end=1.0)


def test_confidence_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        Char(c="我", kind="han", confidence=1.5)


def test_chars_must_match_text() -> None:
    with pytest.raises(ValidationError, match="don't match line text"):
        Line(text="我们", chars=[han("我"), han("门")])


def test_time_past_audio_end_rejected(doc: SongDocument) -> None:
    data = doc.model_dump()
    data["lines"][0]["chars"][3]["end"] = 99.0
    with pytest.raises(ValidationError, match="past the audio's end"):
        SongDocument.model_validate(data)
