from pathlib import Path

VOCALS = "vocals.wav"
INSTRUMENTAL = "instrumental.wav"


def stem_paths(cache_dir: Path, sha256: str) -> tuple[Path, Path]:

    stem_dir = cache_dir / sha256
    return stem_dir / VOCALS, stem_dir / INSTRUMENTAL
