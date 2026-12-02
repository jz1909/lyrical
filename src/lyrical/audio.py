import hashlib
from dataclasses import dataclass

import ffmpeg

HASH_READ_SIZE = 65536


@dataclass(frozen=True)
class AudioProbe:
    duration_s: float
    sample_rate: int


def hash_audio_file(file_path) -> str:

    hasher = hashlib.sha256()

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(HASH_READ_SIZE)
            if not chunk:
                break
            hasher.update(chunk)

    return hasher.hexdigest()


def probe_metadata(path) -> AudioProbe:

    info = ffmpeg.probe(path)

    duration = float(info["format"]["duration"])

    sample_rate = None

    for stream in info["streams"]:
        if stream["codec_type"] == "audio":
            sample_rate = int(stream["sample_rate"])

    if sample_rate is None:
        raise ValueError(f"No audio stream found in {path}")

    return AudioProbe(duration_s=duration, sample_rate=sample_rate)
