from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lyrical.align import separate
from lyrical.align.separate import separate_stems

SOURCES = ["drums", "bass", "other", "vocals"]


def fail(name: str) -> None:

    raise AssertionError("model loaded")


def test_cached_stems_skip_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    vocals, instrumental = tmp_path / "vocals.wav", tmp_path / "instrumental.wav"
    vocals.write_bytes(b"cached")
    instrumental.write_bytes(b"cached")
    monkeypatch.setattr(separate, "get_model", fail)

    assert separate_stems(tmp_path / "song.mp3", vocals, instrumental, "cpu") == (
        vocals,
        instrumental,
    )


def test_cached_vocals_alone_are_not_a_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"cached")
    monkeypatch.setattr(separate, "get_model", fail)

    with pytest.raises(AssertionError, match="model loaded"):
        separate_stems(tmp_path / "song.mp3", vocals, tmp_path / "instrumental.wav", "cpu")


def test_instrumental_is_the_sum_of_the_other_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    mix = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
    stems = torch.tensor([[[1.0, 1, 1, 1]], [[2.0, 2, 2, 2]], [[3.0, 3, 3, 3]], [[5.0, 5, 5, 5]]])
    model = SimpleNamespace(samplerate=100, audio_channels=1, sources=SOURCES, eval=lambda: None)
    saved = {}
    monkeypatch.setattr(separate, "get_model", lambda name: model)
    monkeypatch.setattr(separate, "decode_audio", lambda path, rate, channels: mix)
    monkeypatch.setattr(separate, "apply_model", lambda model, x, device: stems[None])
    monkeypatch.setattr(
        separate, "save_audio", lambda wav, path, rate, **kwargs: saved.update({path.name: wav})
    )

    separate_stems(tmp_path / "song.mp3", tmp_path / "v.wav", tmp_path / "i.wav", "cpu")

    ref = torch.from_numpy(mix).mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    torch.testing.assert_close(saved["v.wav"], stems[3] * std + mean)
    torch.testing.assert_close(saved["i.wav"], (stems[:3] * std + mean).sum(0))
