import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import typer
from m4singer_clip import GOLD_SINGERS, EvalClip, all_singers, load_clips
from run import clip_chars
from splits import make_split

from lyrical.align.audio import decode_audio
from lyrical.align.emissions import SAMPLE_RATE, labels
from lyrical.align.tokens import tokenize

PROGRESS_EVERY = 1000


@dataclass(frozen=True)
class Item:
    name: str
    audio_file: str
    num_samples: int
    tokens: tuple[int, ...]


def clip_tokens(clip: EvalClip) -> list[int]:

    tokens, _ = tokenize(clip_chars(clip), labels())
    return tokens


def cache_audio(clip: EvalClip, out_path: Path) -> int:

    if out_path.exists():
        return np.load(out_path, mmap_mode="r").shape[0]

    audio = decode_audio(clip.wav_path, SAMPLE_RATE, 1)[0]
    np.save(out_path, audio.astype(np.float16))
    return audio.shape[0]


def preprocess(clips: list[EvalClip], cache_dir: Path) -> list[Item]:

    cache_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, clip in enumerate(clips, start=1):
        audio_file = f"{clip.name}.npy"
        num_samples = cache_audio(clip, cache_dir / audio_file)
        items.append(Item(clip.name, audio_file, num_samples, tuple(clip_tokens(clip))))
        if i % PROGRESS_EVERY == 0 or i == len(clips):
            print(f"{i}/{len(clips)} clips")

    return items


def save_manifest(items: list[Item], path: Path) -> None:

    data = [dataclasses.asdict(item) for item in items]
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> list[Item]:

    data = json.loads(path.read_text(encoding="utf-8"))
    return [Item(**{**d, "tokens": tuple(d["tokens"])}) for d in data]


def main(dataset_dir: Path, cache_dir: Path = Path("data/cache/m4singer16k")) -> None:

    split = make_split(all_singers(dataset_dir), set(GOLD_SINGERS))
    clips = load_clips(dataset_dir, set(split.train))
    items = preprocess(clips, cache_dir)
    save_manifest(items, cache_dir / "manifest.json")

    hours = sum(item.num_samples for item in items) / SAMPLE_RATE / 3600
    print(f"{len(items)} clips, {hours:.1f} h, manifest at {cache_dir / 'manifest.json'}")


if __name__ == "__main__":
    typer.run(main)
