import pytest

from lyrical.align.tokens import romanize, tokenize
from lyrical.song.model import Char

DICTIONARY = {letter: i for i, letter in enumerate("-aientousrmkldghybpwcvjzf'qx")}


def han(c: str, pinyin: str | None) -> Char:

    return Char(c=c, kind="han", pinyin=pinyin)


@pytest.mark.parametrize(
    ("ch", "expected"),
    [
        (han("我", "wo3"), "wo"),
        (han("们", "men5"), "men"),
        (han("女", "nü3"), "nu"),
        (Char(c="Baby", kind="latin"), "baby"),
        (Char(c="520", kind="digit"), "wuerling"),
    ],
)
def test_romanize(ch: Char, expected: str) -> None:

    assert romanize(ch) == expected


def test_romanize_needs_pinyin() -> None:

    with pytest.raises(ValueError, match="run enrich first"):
        romanize(han("我", None))


def test_tokenize_tracks_owner_of_each_letter() -> None:

    tokens, owners = tokenize([han("我", "wo3"), han("们", "men5")], DICTIONARY)
    assert tokens == [DICTIONARY[x] for x in "women"]
    assert owners == [0, 0, 1, 1, 1]


def test_tokenize_drops_unknown_letters() -> None:

    tokens, owners = tokenize([Char(c="café", kind="latin")], DICTIONARY)
    assert tokens == [DICTIONARY[x] for x in "caf"]
    assert owners == [0, 0, 0]


def test_tokenize_rejects_char_with_no_known_letters() -> None:

    with pytest.raises(ValueError, match="no letters"):
        tokenize([Char(c="é", kind="latin")], DICTIONARY)
