<p align="center">
  <img src="artifacts/lyrical-banner.png" alt="lyrical: Mandarin karaoke, timed character by character" width="100%">
</p>

# lyrical

**Turn a Mandarin song and its lyrics into a karaoke video, timed character by character.**

Give lyrical an MP3 you own and a lyrics file. It produces an MP4 where every Chinese character lights up exactly when it is sung, with pinyin above and an English translation below:

```
   wǒ men   hái shì   xǐ huān   zài   yì qǐ        ← pinyin
   我  们   还  是    喜  欢    在    一  起        ← characters, highlighted as they're sung
         We still love being together               ← line translation
```

Most karaoke tools time whole lines. lyrical aligns **each character's start and end** to the actual singing, using vocal separation and a speech model.

## How it works

```
song.mp3 + lyrics.txt
   │
   ├─ ingest   clean the lyrics, convert to Simplified Chinese, split into characters
   ├─ enrich   add pinyin (pypinyin) and line translations (OpenAI)
   ├─ align    separate the vocals (Demucs), then CTC forced alignment (MMS_FA) per character
   ├─ preview  watch the karaoke live in mpv, or plot the alignment on a spectrogram
   └─ render   burn the subtitles into a 1080p H.264 MP4 (ffmpeg + libass)
```

Every stage reads and updates a single `song.json`, so you can rerun any stage without starting over.

## Getting started

**Requirements:** Python 3.11+, [uv](https://docs.astral.sh/uv/), `ffmpeg`, a CJK font, and an OpenAI API key. `mpv` is only needed for live previews. A GPU is optional; everything also runs on CPU.

```bash
git clone https://github.com/jz1909/lyrical.git
cd lyrical
uv sync

sudo apt install ffmpeg mpv fonts-noto-cjk     # Debian/Ubuntu
echo "OPENAI_API_KEY=sk-..." > .env
```

Make a karaoke video in one command:

```bash
uv run lyrical run song.mp3 lyrics.txt -o out/
# → out/song.json, out/song.ass, out/song.mp4
```

Or run the stages one at a time:

```bash
uv run lyrical ingest song.mp3 lyrics.txt -o song.json
uv run lyrical enrich song.json
uv run lyrical align song.json                  # --device cpu|cuda
uv run lyrical preview song.json                # live preview in mpv
uv run lyrical plot song.json --start 20 --end 30 -o plot.png
uv run lyrical render song.json -o song.mp4     # --image background.jpg
```

The first `align` downloads the Demucs and MMS_FA model weights (about 1.3 GB).

> lyrical never downloads or ships songs or lyrics. Use audio and lyrics you have the rights to.

## Status and roadmap

The full pipeline works end to end with **pretrained models only**. Character start times are good. **End times on long held notes are often too early.** CTC models fire on a note's first frames and then predict silence, so a sustained vowel gets cut short.

Next up:

- **Evaluation harness:** a hand-labeled gold set of songs and metrics (start/end error, % within 50/100/200 ms) to measure the baseline honestly.
- **Fine-tuning for singing:** adapt the aligner on Mandarin singing datasets and compare it against the baseline, with a focus on fixing early ends on held notes.
- **Hardening:** CPU and CUDA Docker images, CI, and published benchmark results.

Later: automatic lyric transcription, instrumental (vocals-removed) output, and a web-based timing editor.
