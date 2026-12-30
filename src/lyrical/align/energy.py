import torch

from lyrical.align.emissions import SAMPLES_PER_FRAME

WINDOW = 400
EPSILON = 1e-10


def frame_energy_db(vocals: torch.Tensor) -> list[float]:

    frames = vocals[0].unfold(-1, WINDOW, SAMPLES_PER_FRAME)
    rms = frames.pow(2).mean(dim=-1).sqrt()
    return (20 * torch.log10(rms + EPSILON)).tolist()
