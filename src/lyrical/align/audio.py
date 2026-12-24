from pathlib import Path

import ffmpeg
import numpy as np


def decode_audio(path: Path, sample_rate: int, channels: int) -> np.ndarray:

    out, _ = (
        ffmpeg.input(str(path))
        .output("pipe:", format="f32le", acodec="pcm_f32le", ac=channels, ar=sample_rate)
        .run(capture_stdout=True, capture_stderr=True)
    )
    return np.frombuffer(out, dtype=np.float32).reshape(-1, channels).T.copy()
