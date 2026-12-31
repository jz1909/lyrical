from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from lyrical.align.audio import decode_audio
from lyrical.song.io import load
from lyrical.stems import stem_paths

SAMPLE_RATE = 16000
MAX_FREQ = 4000
FONT = "Noto Sans CJK SC"


def plot_alignment(
    song_path: Path, cache_dir: Path, start_s: float, end_s: float, out_path: Path
) -> Path:

    doc = load(song_path)
    vocals, _ = stem_paths(cache_dir, doc.audio.sha256)
    source = vocals if vocals.exists() else song_path.parent / doc.audio.path
    audio = decode_audio(source, SAMPLE_RATE, 1)[0]
    segment = audio[int(start_s * SAMPLE_RATE) : int(end_s * SAMPLE_RATE)]

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.specgram(
        segment, Fs=SAMPLE_RATE, NFFT=512, noverlap=384, cmap="magma", xextent=(start_s, end_s)
    )
    ax.set_ylim(0, MAX_FREQ)
    ax.set_xlim(start_s, end_s)

    chars = [ch for line in doc.lines for ch in line.chars]
    for ch in chars:
        if ch.start is None or ch.end is None or ch.end < start_s or ch.start > end_s:
            continue
        ax.axvspan(ch.start, ch.end, color="cyan", alpha=0.25)
        ax.axvline(ch.start, color="cyan", linewidth=0.8)
        ax.text(
            (ch.start + ch.end) / 2,
            MAX_FREQ * 0.92,
            ch.c,
            ha="center",
            fontsize=14,
            color="white",
            family=FONT,
        )

    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(f"{source.name}  {start_s:g}–{end_s:g} s")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path
