from pathlib import Path

import torch
from demucs.apply import apply_model
from demucs.audio import save_audio
from demucs.pretrained import get_model

from lyrical.align.audio import decode_audio

MODEL_NAME = "htdemucs"


def separate_vocals(audio_path: Path, vocals_path: Path, device: str) -> Path:

    if vocals_path.exists():
        return vocals_path

    model = get_model(MODEL_NAME)
    model.eval()
    mix = torch.from_numpy(decode_audio(audio_path, model.samplerate, model.audio_channels))

    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        stems = apply_model(model, ((mix - mean) / std)[None], device=device)[0]
    vocals = stems[model.sources.index("vocals")] * std + mean

    vocals_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(vocals.cpu(), vocals_path, model.samplerate, as_float=True, clip="none")
    return vocals_path
