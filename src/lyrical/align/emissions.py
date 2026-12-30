from pathlib import Path

import torch
from torchaudio.models import Wav2Vec2Model
from torchaudio.pipelines import MMS_FA

SAMPLE_RATE = int(MMS_FA.sample_rate)
SAMPLES_PER_FRAME = 320
CHUNK_S = 30
CONTEXT_S = 2


def load_model(device: str) -> torch.nn.Module:

    return MMS_FA.get_model(with_star=False).to(device).eval()


def load_checkpoint(path: Path, device: str) -> torch.nn.Module:

    wrapper = load_model(device)
    assert isinstance(wrapper.model, Wav2Vec2Model)
    wrapper.model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return wrapper.eval()


def labels() -> dict[str, int]:

    return MMS_FA.get_dict(star=None)


def compute_emissions(model: torch.nn.Module, waveform: torch.Tensor, device: str) -> torch.Tensor:

    chunk = CHUNK_S * SAMPLE_RATE
    context = CONTEXT_S * SAMPLE_RATE
    total = waveform.shape[1]
    pieces = []
    for start in range(0, total, chunk):
        left = max(0, start - context)
        right = min(total, start + chunk + context)
        with torch.inference_mode():
            emission, _ = model(waveform[:, left:right].to(device))
        skip = (start - left) // SAMPLES_PER_FRAME
        keep = -(-min(chunk, total - start) // SAMPLES_PER_FRAME)
        pieces.append(emission[0, skip : skip + keep].cpu())
    return torch.cat(pieces)
