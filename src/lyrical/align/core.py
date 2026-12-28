import torch

from lyrical.align.emissions import SAMPLE_RATE, SAMPLES_PER_FRAME, compute_emissions, labels
from lyrical.align.spans import CharTiming, char_timings
from lyrical.align.tokens import tokenize
from lyrical.align.viterbi import viterbi
from lyrical.song.model import Char


def align_chars(
    model: torch.nn.Module, vocals: torch.Tensor, chars: list[Char], device: str
) -> list[CharTiming]:

    emissions = compute_emissions(model, vocals, device).tolist()
    tokens, owners = tokenize(chars, labels())
    path = viterbi(emissions, tokens)
    return char_timings(path, owners, tokens, emissions, SAMPLES_PER_FRAME / SAMPLE_RATE)
