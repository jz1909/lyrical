import re
from dataclasses import dataclass
from pathlib import Path

INTERVAL = re.compile(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "(.*)"')
SILENCE = {"<SP>", "<AP>", ""}
GOLD_SINGERS = ("Alto-1", "Tenor-1", "Soprano-1")


@dataclass(frozen=True)
class EvalClip:
    name: str
    singer: str
    wav_path: Path
    text: str
    starts: tuple[float, ...]
    ends: tuple[float, ...]


def read_char_tier(textgrid_path: Path) -> list[tuple[str, float, float]]:

    first_tier = textgrid_path.read_text(encoding="utf-8").split("item [2]:")[0]
    return [
        (text, float(start), float(end))
        for start, end, text in INTERVAL.findall(first_tier)
        if text not in SILENCE
    ]


def singer_of(folder: Path) -> str:

    return folder.name.split("#")[0]


def all_singers(dataset_dir: Path) -> set[str]:

    return {singer_of(folder) for folder in dataset_dir.iterdir() if folder.is_dir()}


def load_clip(textgrid_path: Path) -> EvalClip:

    folder = textgrid_path.parent.name
    intervals = read_char_tier(textgrid_path)
    return EvalClip(
        name=f"{folder}#{textgrid_path.stem}",
        singer=singer_of(textgrid_path.parent),
        wav_path=textgrid_path.with_suffix(".wav"),
        text="".join(c for c, _, _ in intervals),
        starts=tuple(start for _, start, _ in intervals),
        ends=tuple(end for _, _, end in intervals),
    )


def load_clips(dataset_dir: Path, singers: set[str]) -> list[EvalClip]:

    paths = sorted(dataset_dir.glob("*/*.TextGrid"))
    clips = [load_clip(p) for p in paths if singer_of(p.parent) in singers]
    if not clips:
        raise ValueError(f"no clips for singers {sorted(singers)} in {dataset_dir}")

    return clips
