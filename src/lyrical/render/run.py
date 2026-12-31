import shutil
import tempfile
from pathlib import Path

import ffmpeg

from lyrical.background import plain_background
from lyrical.song.io import load
from lyrical.stems import stem_paths
from lyrical.subtitle.ass import HEIGHT, WIDTH, build_ass

FPS = 30
CRF = 20
AUDIO_BITRATE = "192k"


def encode_video(
    ass_path: Path, audio_path: Path, image_path: Path, duration_s: float, out_path: Path
) -> Path:

    with tempfile.TemporaryDirectory() as tmp:
        safe_ass = Path(tmp) / "subs.ass"
        shutil.copy(ass_path, safe_ass)
        video = (
            ffmpeg.input(str(image_path), loop=1, framerate=FPS)
            .filter("scale", WIDTH, HEIGHT, force_original_aspect_ratio="increase")
            .filter("crop", WIDTH, HEIGHT)
            .filter("setsar", 1)
            .filter("subtitles", str(safe_ass))
        )
        audio = ffmpeg.input(str(audio_path)).audio
        (
            ffmpeg.output(
                video,
                audio,
                str(out_path),
                vcodec="libx264",
                tune="stillimage",
                crf=CRF,
                pix_fmt="yuv420p",
                acodec="aac",
                audio_bitrate=AUDIO_BITRATE,
                t=duration_s,
                movflags="+faststart",
            )
            .overwrite_output()
            .run(quiet=True)
        )

    return out_path


def run_render(
    song_path: Path,
    out_path: Path,
    image_path: Path | None,
    instrumental: bool = False,
    cache_dir: Path = Path("data/cache"),
) -> Path:

    doc = load(song_path)
    audio_path = song_path.parent / doc.audio.path
    if instrumental:
        _, audio_path = stem_paths(cache_dir, doc.audio.sha256)
        if not audio_path.exists():
            raise FileNotFoundError(f"no instrumental at {audio_path}: run `lyrical align` first")

    ass_path = song_path.with_suffix(".ass")
    build_ass(doc).save(str(ass_path))
    image_path = image_path or plain_background(song_path.with_suffix(".bg.png"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return encode_video(ass_path, audio_path, image_path, doc.audio.duration_s, out_path)
