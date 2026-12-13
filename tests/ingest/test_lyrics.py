import pytest

from lyrical.ingest.lyrics import clean_lyrics, split_line

BOM = chr(0xFEFF)
FULL_WIDTH_SPACE = chr(0x3000)


def test_strips_lrc_tags_and_metadata() -> None:
    raw = "[ti:测试]\n[ar:某人]\n[00:12.34]我们还是\n[01:02.5][01:30.00]在一起"
    assert clean_lyrics(raw) == ["我们还是", "在一起"]


def test_drops_credit_lines() -> None:
    raw = "作词：某某\n作曲:某某\n编曲：某某\n我们还是"
    assert clean_lyrics(raw) == ["我们还是"]


def test_drops_section_labels() -> None:
    raw = "[副歌]\n【主歌】\n(Chorus)\n（间奏）\n我们还是"
    assert clean_lyrics(raw) == ["我们还是"]


@pytest.mark.parametrize(
    ("line", "count"),
    [("你好吗 (x2)", 2), ("你好吗（X3）", 3), ("你好吗×2", 2), ("你好吗 x2", 2)],
)
def test_expands_repeat_marks(line: str, count: int) -> None:
    assert clean_lyrics(line) == ["你好吗"] * count


def test_word_ending_in_digit_is_not_a_repeat() -> None:
    assert clean_lyrics("最大 max2") == ["最大 max2"]


def test_strips_punctuation_but_keeps_apostrophes() -> None:
    assert clean_lyrics("我爱你，再见！\nI don't know…") == ["我爱你 再见", "I don't know"]


def test_normalizes_bom_line_endings_and_spaces() -> None:
    raw = f"{BOM}我爱你{FULL_WIDTH_SPACE}baby\r\n\r\n  在一起   \r\n"
    assert clean_lyrics(raw) == ["我爱你 baby", "在一起"]


def test_split_line_kinds() -> None:
    chars = split_line("我爱你 baby don't 520")
    assert [(ch.c, ch.kind) for ch in chars] == [
        ("我", "han"),
        ("爱", "han"),
        ("你", "han"),
        ("baby", "latin"),
        ("don't", "latin"),
        ("520", "digit"),
    ]


def test_split_line_rejects_unexpected_characters() -> None:
    with pytest.raises(ValueError, match="unexpected character"):
        split_line("我爱你😀")
