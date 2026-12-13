import re

from lyrical.song.model import Char

BRACKETED = re.compile(r"\[[^\]]*\]|【[^】]*】")
PAREN_LINE = re.compile(r"^[(（][^)）]*[)）]$")
CREDIT_LINE = re.compile(r"^(作词|作曲|编曲|演唱|原唱|监制|制作人|词|曲)\s*[:：]")
REPEAT_MARK = re.compile(r"\s*(?:[(（]\s*[xX×]\s*(\d+)\s*[)）]|\s[xX]\s*(\d+)|×\s*(\d+))$")
PUNCTUATION = re.compile(r"[，。！？、；：…「」『』《》〈〉“”～,.!?;:\"~—]")
TOKEN = re.compile(
    r"(?P<han>[\u3400-\u4dbf\u4e00-\u9fff])"
    r"|(?P<latin>[A-Za-z]+(?:['’][A-Za-z]+)*)"
    r"|(?P<digit>\d+)"
    r"|(?P<space>\s+)"
    r"|(?P<other>.)"
)


def clean_lyrics(raw: str) -> list[str]:

    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")

    lines = []
    for raw_line in text.split("\n"):
        line = clean_line(raw_line)
        if not line:
            continue

        line, count = split_repeat(line)
        lines.extend([line] * count)

    return lines


def clean_line(line: str) -> str:

    line = BRACKETED.sub("", line).strip()

    if CREDIT_LINE.match(line) or PAREN_LINE.match(line):
        return ""

    line = PUNCTUATION.sub(" ", line)
    return re.sub(r"\s+", " ", line).strip()


def split_repeat(line: str) -> tuple[str, int]:

    match = REPEAT_MARK.search(line)
    if match is None:
        return line, 1

    count = int(next(group for group in match.groups() if group))
    return line[: match.start()].strip(), count


def split_line(line: str) -> list[Char]:

    chars = []
    for match in TOKEN.finditer(line):
        kind = match.lastgroup
        if kind == "space":
            continue
        if kind not in ("han", "latin", "digit"):
            raise ValueError(f"unexpected character {match.group()!r} in line {line!r}")

        chars.append(Char(c=match.group(), kind=kind))

    return chars
