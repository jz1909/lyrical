import subprocess
from pathlib import Path

import ffmpeg
import numpy as np
import pytest

from lyrical.align.audio import decode_audio


@pytest.fixture
def stereo_tone(tmp_path: Path) -> Path:

    path = tmp_path / "tone.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=44100",
            "-ac",
            "2",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.mark.parametrize(("sample_rate", "channels"), [(16000, 1), (44100, 2)])
def test_decode_audio_shape(stereo_tone: Path, sample_rate: int, channels: int) -> None:

    audio = decode_audio(stereo_tone, sample_rate, channels)
    assert audio.dtype == np.float32
    assert audio.shape[0] == channels
    assert audio.shape[1] == pytest.approx(2 * sample_rate, rel=0.05)
    assert np.abs(audio).max() <= 1.0
    assert audio.flags.writeable


def test_decode_audio_missing_file(tmp_path: Path) -> None:

    with pytest.raises(ffmpeg.Error):
        decode_audio(tmp_path / "missing.mp3", 16000, 1)
