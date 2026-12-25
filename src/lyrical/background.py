from pathlib import Path

import ffmpeg

from lyrical.subtitle.ass import HEIGHT, WIDTH

BACKGROUND_COLOR = "0x202030"


def plain_background(path: Path) -> Path:

    (
        ffmpeg.input(f"color=c={BACKGROUND_COLOR}:s={WIDTH}x{HEIGHT}", f="lavfi")
        .output(str(path), vframes=1)
        .overwrite_output()
        .run(quiet=True)
    )
    return path
