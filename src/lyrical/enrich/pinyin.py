from pypinyin import Style, lazy_pinyin

from lyrical.song.model import Line


def pinyin_for_line(line: Line) -> list[str]:

    hantext = "".join(ch.c for ch in line.chars if ch.kind == "han")
    return lazy_pinyin(hantext, style=Style.TONE3, neutral_tone_with_five=True, v_to_u=True)


def add_pinyin(line: Line) -> None:

    pinyin_list = pinyin_for_line(line)
    han_chars = [ch for ch in line.chars if ch.kind == "han"]

    for char, pinyin_str in zip(han_chars, pinyin_list, strict=True):
        char.pinyin = pinyin_str
