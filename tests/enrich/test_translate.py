from typing import cast

import pytest

from lyrical.enrich.translate import (
    TEMPERATURE,
    TRANSLATION_FORMAT,
    add_translations,
    build_prompt,
    translate_texts,
)
from lyrical.ingest.lyrics import split_line
from lyrical.song.model import Line


def test_build_prompt_numbers_every_line() -> None:

    messages = cast(list[dict[str, str]], build_prompt(["我们还是", "在一起"]))
    user = messages[-1]["content"]
    assert messages[0]["role"] == "system"
    assert "1. 我们还是\n2. 在一起" in user
    assert "exactly 2 entries" in user


def test_translate_texts_returns_english_in_order(fake_openai) -> None:

    fake_openai.reply_with(["We still", "together"])
    assert translate_texts(fake_openai, "test-model", ["我们还是", "在一起"]) == [
        "We still",
        "together",
    ]


def test_translate_texts_sends_one_request_with_schema(fake_openai) -> None:

    fake_openai.reply_with(["a", "b", "c"])
    translate_texts(fake_openai, "test-model", ["一", "二", "三"])
    assert len(fake_openai.calls) == 1
    call = fake_openai.calls[0]
    assert call["model"] == "test-model"
    assert call["temperature"] == TEMPERATURE
    assert call["text"] == {"format": TRANSLATION_FORMAT}
    assert call["input"] == build_prompt(["一", "二", "三"])


@pytest.mark.parametrize(
    "numbers",
    [[1, 1], [2, 1], [1, 3], [0, 1]],
    ids=["duplicate", "reordered", "skipped", "zero-based"],
)
def test_translate_texts_rejects_bad_numbering(fake_openai, numbers: list[int]) -> None:

    fake_openai.reply_with(["a", "b"], numbers)
    with pytest.raises(ValueError, match=r"expected lines 1\.\.2"):
        translate_texts(fake_openai, "test-model", ["一", "二"])


@pytest.mark.parametrize("count", [1, 3], ids=["too-few", "too-many"])
def test_translate_texts_rejects_wrong_count(fake_openai, count: int) -> None:

    fake_openai.reply_with(["x"] * count)
    with pytest.raises(ValueError, match=r"expected lines 1\.\.2"):
        translate_texts(fake_openai, "test-model", ["一", "二"])


def test_add_translations_sets_each_line_and_keeps_chinese(fake_openai) -> None:

    lines = [Line(text=t, chars=split_line(t)) for t in ["我们还是", "在一起"]]
    fake_openai.reply_with(["We still", "together"])
    add_translations(fake_openai, "test-model", lines)
    assert [line.translation for line in lines] == ["We still", "together"]
    assert [line.text for line in lines] == ["我们还是", "在一起"]
