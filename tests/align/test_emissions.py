import pytest
import torch

from lyrical.align import emissions
from lyrical.align.emissions import SAMPLES_PER_FRAME, compute_emissions


class FakeModel(torch.nn.Module):
    """Frames like wav2vec2 (400-sample window, 320 stride); each frame reports its first sample."""

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, None]:

        frames = (waveform.shape[1] - 400) // SAMPLES_PER_FRAME + 1
        return waveform[:, : frames * SAMPLES_PER_FRAME : SAMPLES_PER_FRAME, None], None


@pytest.mark.parametrize("seconds", [0.5, 1.0, 3.0, 3.7])
def test_chunks_stitch_like_one_pass(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:

    monkeypatch.setattr(emissions, "CHUNK_S", 1)
    monkeypatch.setattr(emissions, "CONTEXT_S", 1)
    waveform = torch.arange(int(seconds * 16000), dtype=torch.float32)[None]
    model = FakeModel()

    stitched = compute_emissions(model, waveform, "cpu")
    one_pass, _ = model(waveform)

    assert torch.equal(stitched, one_pass[0])
