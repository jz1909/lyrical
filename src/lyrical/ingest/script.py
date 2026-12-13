import opencc

CONVERTER = opencc.OpenCC("t2s")


def to_simplified(text: str) -> str:

    return CONVERTER.convert(text)
