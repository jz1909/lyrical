from pathlib import Path

import torch
from torchaudio.models import Wav2Vec2Model

from lyrical.align.emissions import load_model


def freeze_cnn(model: Wav2Vec2Model) -> None:

    model.feature_extractor.requires_grad_(False)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:

    total_param = 0
    active_param = 0

    for p in model.parameters():
        if p.requires_grad:
            active_param += p.numel()
        total_param += p.numel()

    return (active_param, total_param)


def load_for_training(device: str) -> Wav2Vec2Model:

    model = load_model(device).model
    assert isinstance(model, Wav2Vec2Model)
    freeze_cnn(model)
    model.train()
    return model


def forward_log_probs(
    model: Wav2Vec2Model, waveforms: torch.Tensor, wave_lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    with torch.autocast(waveforms.device.type, dtype=torch.bfloat16):
        logits, frame_lengths = model(waveforms, wave_lengths)
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    return log_probs, frame_lengths


def save_checkpoint(model: Wav2Vec2Model, path: Path) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(path: Path, device: str) -> torch.nn.Module:

    model_wrapper = load_model(device)
    assert isinstance(model_wrapper.model, Wav2Vec2Model)
    model_wrapper.model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

    return model_wrapper.eval()
