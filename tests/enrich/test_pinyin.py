import pytest

from lyrical.enrich.pinyin import add_pinyin, pinyin_for_line
from lyrical.ingest.lyrics import split_line
from lyrical.song.model import Line


def make_line(text: str) -> Line:

    return Line(text=text, chars=split_line(text))


def test_tone_numbers_with_neutral_five() -> None:

    line = make_line("我们还是喜欢在一起")
    assert pinyin_for_line(line) == [
        "wo3",
        "men5",
        "hai2",
        "shi4",
        "xi3",
        "huan1",
        "zai4",
        "yi4",
        "qi3",
    ]


def test_u_umlaut_is_kept() -> None:

    assert pinyin_for_line(make_line("女孩")) == ["nü3", "hai2"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("音乐", ["yin1", "yue4"]), ("快乐", ["kuai4", "le4"]), ("银行", ["yin2", "hang2"])],
)
def test_polyphones_resolved_by_phrase(text: str, expected: list[str]) -> None:

    assert pinyin_for_line(make_line(text)) == expected


def test_add_pinyin_fills_han_and_skips_latin_and_digits() -> None:

    line = make_line("我爱你 baby 520")
    add_pinyin(line)
    assert [(ch.c, ch.pinyin) for ch in line.chars] == [
        ("我", "wo3"),
        ("爱", "ai4"),
        ("你", "ni3"),
        ("baby", None),
        ("520", None),
    ]


def test_add_pinyin_leaves_chars_untouched() -> None:

    line = make_line("我们还是")
    add_pinyin(line)
    assert line.text == "我们还是"
    assert "".join(ch.c for ch in line.chars) == "我们还是"
    assert all(ch.start is None and ch.end is None for ch in line.chars)
