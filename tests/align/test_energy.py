import math

import pytest
import torch

from lyrical.align.energy import frame_energy_db


def test_one_value_per_model_frame() -> None:

    vocals = torch.randn(1, 48000)

    assert len(frame_energy_db(vocals)) == (48000 - 400) // 320 + 1


def test_sine_level_in_db() -> None:

    t = torch.arange(16000) / 16000
    vocals = (0.5 * torch.sin(2 * math.pi * 400 * t)).unsqueeze(0)

    expected = 20 * math.log10(0.5 / math.sqrt(2))
    assert frame_energy_db(vocals) == pytest.approx([expected] * 49, abs=0.01)


def test_silence_is_very_quiet_but_finite() -> None:

    energy = frame_energy_db(torch.zeros(1, 16000))

    assert all(math.isfinite(db) and db < -150 for db in energy)


def test_quiet_frames_are_lower_than_loud_ones() -> None:

    vocals = torch.cat([torch.randn(1, 8000), torch.zeros(1, 8000)], dim=1)
    energy = frame_energy_db(vocals)

    assert energy[0] > -10
    assert energy[-1] < -150
