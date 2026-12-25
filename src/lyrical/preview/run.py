import subprocess
from pathlib import Path

from lyrical.background import plain_background
from lyrical.song.io import load
from lyrical.subtitle.ass import build_ass

FPS = 30


def mpv_command(ass_path: Path, audio_path: Path, image_path: Path, duration_s: float) -> list[str]:

    return [
        "mpv",
        str(audio_path),
        f"--external-file={image_path}",
        f"--lavfi-complex=[vid1]loop=loop=-1:size=1,fps={FPS}[vo];[aid1]anull[ao]",
        f"--end={duration_s}",
        f"--sub-file={ass_path}",
        "--sub-ass-override=no",
    ]


def run_preview(song_path: Path, image_path: Path | None) -> Path:

    doc = load(song_path)
    ass_path = song_path.with_suffix(".ass")
    build_ass(doc).save(str(ass_path))
    image_path = image_path or plain_background(song_path.with_suffix(".bg.png"))
    audio_path = song_path.parent / doc.audio.path
    subprocess.run(mpv_command(ass_path, audio_path, image_path, doc.audio.duration_s), check=True)
    return ass_path
