<p align="center">
  <img src="artifacts/lyrical-banner.png" alt="lyrical: Mandarin karaoke, timed character by character" width="100%">
</p>

# lyrical

**Turn a Mandarin song and its lyrics into a KTV-style karaoke video, timed character by character.**

You give lyrical an MP3 and a plain-text lyrics file. You get back an MP4 where each Chinese character fills with color while it is being sung. Pinyin sits above each character and an English translation sits under the line. The layout is the familiar KTV one: two lines on screen, the next line queued before you need it, and a dot countdown when singing comes back after an instrumental break.

Off-the-shelf aligners are built for speech, and singing breaks them: notes are held for seconds and vowels get stretched. To adapt one to sung Mandarin, I fine-tuned Meta's pretrained [MMS](https://github.com/facebookresearch/fairseq/tree/main/examples/mms) aligner (a 315M-parameter wav2vec2 model) on 27 hours of Mandarin singing. I paired it with a custom Viterbi decoder over toneless pinyin, and added energy-based rules for held notes, where CTC models consistently end characters too early. I measured each change against the untrained baseline on singers held out from training. Average end-time error fell from 238 ms to 48 ms, and both starts and ends now land within about 50 ms.

```
  ● ● ● ●                                   ← countdown before a section
  wǒ men  hái shì  xǐ huān  zài  yì qǐ      ← top line (left-aligned)
  我 们   还 是   喜 欢   在   一 起         ← the sweep follows the singer, char by char
  We still love being together
                     yǒng yuǎn  bú  fēn lí   ← bottom line, queued (right-aligned)
                     永 远    不  分 离
                     Never apart
```

Pass `--instrumental` and the video uses the song with the vocals removed, so you can sing over it yourself.

## Demo

<table>
  <tr>
    <td width="50%"><video src="https://github.com/user-attachments/assets/d8565b75-eebf-40f0-90e4-de514325952c" controls width="100%"></video></td>
    <td width="50%"><video src="https://github.com/user-attachments/assets/75b7e69f-82eb-47ef-9548-2384499cfdea" controls width="100%"></video></td>
  </tr>
  <tr>
    <td align="center"><b>KTV version</b> (instrumental, for singing along)</td>
    <td align="center"><b>With vocals</b> (same clip, to check the timing against the singer)</td>
  </tr>
  <tr>
    <td colspan="2"><video src="https://github.com/user-attachments/assets/421ba20f-9cfe-4d7e-9923-98bd632c7778" controls width="100%"></video></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><b>More variation in note length</b>: quick syllables next to long held notes, to show how closely each character's start and end follow the singing</td>
  </tr>
</table>

## How it works

```
song.mp3 + lyrics.txt
   │
   ├─ ingest   Traditional → Simplified (OpenCC), strip annotations, split into characters
   ├─ enrich   pinyin (pypinyin), poetic line translations (OpenAI)
   ├─ align    Demucs → vocals + instrumental
   │           MMS_FA (wav2vec2, CTC) → per-frame letter probabilities, every 20 ms
   │           Viterbi over toneless pinyin → a span per character
   │           end rules + start shift → start, end, confidence
   ├─ preview  ASS subtitles over the audio in mpv
   └─ render   ASS + background + audio → H.264/AAC MP4 (ffmpeg + libass)
```

## Getting started

**You need:** Python 3.11+, [uv](https://docs.astral.sh/uv/), `ffmpeg`, a CJK font, and an OpenAI API key (for the line translations). `mpv` is only needed for live previews. A GPU makes alignment faster but is not required: everything runs on CPU.

```bash
git clone https://github.com/jz1909/lyrical.git
cd lyrical
uv sync

sudo apt install ffmpeg mpv fonts-noto-cjk     # Debian/Ubuntu
echo "OPENAI_API_KEY=sk-..." > .env
```

The first alignment downloads the Demucs and MMS_FA weights (about 1.3 GB).

> lyrical never downloads or ships songs or lyrics. Use audio and lyrics you have the rights to.

## Usage

The whole pipeline in one command:

```bash
uv run lyrical run song.mp3 lyrics.txt -o out/
# → out/song.json, out/song.ass, out/song.mp4

uv run lyrical run song.mp3 lyrics.txt -o out/ --instrumental --image cover.jpg
```

The lyrics file is one sung line per line. It may be Traditional or Simplified: it is converted to Simplified on the way in. Section labels like `[副歌]`, repeat marks like `(x2)`, LRC timestamps and credit lines are cleaned out.

| Option | Default | What it does |
|---|---|---|
| `-o, --output` | required | Output folder |
| `--instrumental` | off | Use the vocals-removed track as the video's audio |
| `--image` | plain background | Background image (cropped to fill 1920×1080) |
| `--checkpoint` | pretrained MMS_FA | Fine-tuned aligner weights (see [experiments](#experiments)) |
| `--device` | `cuda` if available | `cpu` or `cuda` |
| `--model` | `gpt-5.4-2026-03-05` | OpenAI model for translations |
| `--cache-dir` | `data/cache` | Where separated vocals and instrumentals are cached |

Every stage reads and updates one `song.json`. That means you can run stages one at a time, fix something by hand, and rerun just the stage you need:

```bash
uv run lyrical ingest  song.mp3 lyrics.txt -o song.json   # clean lyrics, split into characters
uv run lyrical enrich  song.json                          # pinyin + translations
uv run lyrical align   song.json                          # per-character start/end times
uv run lyrical preview song.json                          # watch it live in mpv, no rendering
uv run lyrical plot    song.json --start 20 --end 30 -o plot.png   # spectrogram + char boxes
uv run lyrical render  song.json -o song.mp4 --instrumental
```

`scripts/karaoke.sh AUDIO LYRICS [IMAGE]` does all of it and writes the outputs next to the audio file (`INSTRUMENTAL=1` and `CHECKPOINT=path` are read from the environment).

