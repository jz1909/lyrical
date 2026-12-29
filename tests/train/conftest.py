import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

WavWriter = Callable[..., Path]


def write_wav_file(path: Path, seconds: float, rate: int = 44100) -> Path:

    t = np.arange(int(seconds * rate)) / rate
    samples = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return path


@pytest.fixture
def write_wav() -> WavWriter:

    return write_wav_file
