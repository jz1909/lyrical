import random
import wave
from dataclasses import dataclass
from pathlib import Path

from m4singer_clip import EvalClip


@dataclass(frozen=True)
class Split:
    train: tuple[str, ...]
    evals: tuple[str, ...]


def make_split(singers: set[str], evals: set[str]) -> Split:

    unknown = evals - singers
    if unknown:
        raise ValueError(f"unknown eval singers: {sorted(unknown)}")

    train = singers - evals
    return Split(tuple(sorted(train)), tuple(sorted(evals)))


def clip_seconds(wav_path: Path) -> float:

    with wave.open(str(wav_path), "rb") as w:
        frames = w.getnframes()
        framerate = w.getframerate()

    return frames / framerate


def subset(clips: list[EvalClip], hours: float, seed: int) -> list[EvalClip]:

    shuffled = list(clips)
    random.Random(seed).shuffle(shuffled)

    running_time = 0.0
    dataset = []
    for clip in shuffled:
        if running_time >= hours * 3600:
            break

        dataset.append(clip)
        running_time += clip_seconds(clip.wav_path)

    return dataset
