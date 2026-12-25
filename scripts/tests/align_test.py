import time
from pathlib import Path

import torch

from lyrical.align.audio import decode_audio
from lyrical.align.emissions import (
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    compute_emissions,
    labels,
    load_model,
)
from lyrical.align.spans import char_timings
from lyrical.align.tokens import tokenize
from lyrical.align.viterbi import viterbi
from lyrical.song.io import load

SONG_DIR = Path(__file__).resolve().parents[2] / "data/songs/test-song-longest-movie"
SONG = SONG_DIR / "test-song-file.json"
VOCALS = SONG_DIR / "test-song-separate.wav"


def timestamp(seconds: float) -> str:

    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def try_align(song_path: Path, vocals_path: Path) -> None:

    song_doc = load(song_path)
    chars = [ch for line in song_doc.lines for ch in line.chars]
    waveform = torch.from_numpy(decode_audio(vocals_path, SAMPLE_RATE, 1))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    model = load_model(device)
    emissions = compute_emissions(model, waveform, device).tolist()
    print(f"emissions: {len(emissions)} frames in {time.time() - start:.1f}s on {device}")

    tokens, owners = tokenize(chars, labels())
    start = time.time()
    path = viterbi(emissions, tokens)
    print(f"viterbi: {len(tokens)} tokens in {time.time() - start:.1f}s")

    timings = char_timings(path, owners, tokens, emissions, SAMPLES_PER_FRAME / SAMPLE_RATE)

    i = 0
    for line in song_doc.lines:
        line_timings = timings[i : i + len(line.chars)]
        i += len(line.chars)
        confidence = sum(t.confidence for t in line_timings) / len(line_timings)
        print(
            f"[{timestamp(line_timings[0].start)} - {timestamp(line_timings[-1].end)}] "
            f"conf {confidence:.2f}  {line.text}"
        )


if __name__ == "__main__":
    try_align(SONG, VOCALS)
