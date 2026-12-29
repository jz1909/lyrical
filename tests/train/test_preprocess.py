from pathlib import Path

import numpy as np
import preprocess
import pytest
from m4singer_clip import EvalClip
from preprocess import Item, cache_audio, clip_tokens, load_manifest, save_manifest

from lyrical.align.emissions import labels


def clip(write_wav, tmp_path: Path, name: str = "Alto-2#a#0000", text: str = "我们") -> EvalClip:

    wav = write_wav(tmp_path / "wav" / f"{name}.wav", 1.0)
    starts = tuple(i / len(text) for i in range(len(text)))
    ends = tuple((i + 1) / len(text) for i in range(len(text)))
    return EvalClip(name, "Alto-2", wav, text, starts, ends)


def test_clip_tokens_spell_toneless_pinyin(write_wav, tmp_path: Path) -> None:

    d = labels()

    assert clip_tokens(clip(write_wav, tmp_path)) == [d[c] for c in "women"]


def test_cache_audio_writes_16k_float16(write_wav, tmp_path: Path) -> None:

    out = tmp_path / "cache" / "a.npy"
    out.parent.mkdir()

    num_samples = cache_audio(clip(write_wav, tmp_path), out)

    audio = np.load(out)
    assert audio.dtype == np.float16
    assert num_samples == audio.shape[0] == 16000


def test_cache_audio_skips_clips_already_cached(
    write_wav, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    out = tmp_path / "a.npy"
    np.save(out, np.zeros(1234, dtype=np.float16))

    def no_decode(*args: object) -> None:

        raise AssertionError("should not decode a cached clip")

    monkeypatch.setattr(preprocess, "decode_audio", no_decode)

    assert cache_audio(clip(write_wav, tmp_path), out) == 1234


def test_preprocess_and_manifest_round_trip(write_wav, tmp_path: Path) -> None:

    clips = [
        clip(write_wav, tmp_path, "Alto-2#a#0000", "我们"),
        clip(write_wav, tmp_path, "Alto-2#a#0001", "好"),
    ]
    cache_dir = tmp_path / "cache"

    items = preprocess.preprocess(clips, cache_dir)
    save_manifest(items, cache_dir / "manifest.json")

    assert [i.audio_file for i in items] == ["Alto-2#a#0000.npy", "Alto-2#a#0001.npy"]
    assert all((cache_dir / i.audio_file).exists() for i in items)
    assert load_manifest(cache_dir / "manifest.json") == items
    assert isinstance(items[0], Item)
