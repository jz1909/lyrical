from pathlib import Path

import numpy as np
import pytest
import torch
from dataset import ClipDataset, normalize
from preprocess import Item


def test_normalize_gives_zero_mean_unit_std() -> None:

    waveform = torch.randn(16000, generator=torch.Generator().manual_seed(0)) * 0.05 + 0.2

    out = normalize(waveform)

    assert out.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert out.std().item() == pytest.approx(1.0, abs=1e-4)


def test_normalize_keeps_a_silent_clip_finite() -> None:

    assert torch.equal(normalize(torch.zeros(100)), torch.zeros(100))


def test_dataset_loads_one_clip(tmp_path: Path) -> None:

    audio = (np.random.default_rng(0).standard_normal(800) * 0.1).astype(np.float16)
    np.save(tmp_path / "a.npy", audio)
    np.save(tmp_path / "b.npy", audio[:400])
    items = [Item("a", "a.npy", 800, (3, 1, 4)), Item("b", "b.npy", 400, (1,))]
    dataset = ClipDataset(items, tmp_path)

    waveform, tokens = dataset[0]

    assert len(dataset) == 2
    assert waveform.dtype == torch.float32
    assert waveform.shape == (800,)
    assert waveform.mean().item() == pytest.approx(0.0, abs=1e-4)
    assert tokens.dtype == torch.long
    assert tokens.tolist() == [3, 1, 4]
    assert dataset[1][0].shape == (400,)
