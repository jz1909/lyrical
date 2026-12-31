import time
from pathlib import Path

import torch

from lyrical.align.separate import separate_stems

SONG_DIR = Path(__file__).resolve().parents[2] / "data/songs/test-song-longest-movie"
PATH = SONG_DIR / "test-song.mp3"
OUT = SONG_DIR / "test-song-separate.wav"
OUT_INSTRUMENTAL = SONG_DIR / "test-song-instrumental.wav"


def main() -> None:

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.unlink(missing_ok=True)
    OUT_INSTRUMENTAL.unlink(missing_ok=True)
    start = time.time()
    separate_stems(PATH, OUT, OUT_INSTRUMENTAL, device)
    print(f"Wrote {OUT} in {time.time() - start:.1f}s on {device}")


if __name__ == "__main__":
    main()
