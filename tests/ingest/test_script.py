from lyrical.ingest.script import to_simplified


def test_traditional_becomes_simplified() -> None:
    assert to_simplified("我們還是喜歡在一起") == "我们还是喜欢在一起"


def test_simplified_and_latin_unchanged() -> None:
    assert to_simplified("我们还是 baby 520") == "我们还是 baby 520"
