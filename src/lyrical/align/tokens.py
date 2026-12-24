from lyrical.song.model import Char

DIGIT_PINYIN = {
    "0": "ling",
    "1": "yi",
    "2": "er",
    "3": "san",
    "4": "si",
    "5": "wu",
    "6": "liu",
    "7": "qi",
    "8": "ba",
    "9": "jiu",
}


def romanize(ch: Char) -> str:

    if ch.kind == "han":
        if ch.pinyin is None:
            raise ValueError(f"{ch.c!r} has no pinyin; run enrich first")
        return ch.pinyin.rstrip("012345").replace("ü", "u")
    if ch.kind == "digit":
        return "".join(DIGIT_PINYIN[d] for d in ch.c)
    return ch.c.lower()


def tokenize(chars: list[Char], dictionary: dict[str, int]) -> tuple[list[int], list[int]]:

    tokens = []
    owners = []
    for i, ch in enumerate(chars):
        letters = [letter for letter in romanize(ch) if letter in dictionary]
        if not letters:
            raise ValueError(f"{ch.c!r} has no letters the aligner knows")
        tokens.extend(dictionary[letter] for letter in letters)
        owners.extend([i] * len(letters))
    return tokens, owners
