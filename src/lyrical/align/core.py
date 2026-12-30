import torch

from lyrical.align.emissions import SAMPLE_RATE, SAMPLES_PER_FRAME, compute_emissions, labels
from lyrical.align.energy import frame_energy_db
from lyrical.align.spans import CharTiming, char_timings, extend_ends, shift_starts
from lyrical.align.tokens import tokenize
from lyrical.align.viterbi import viterbi
from lyrical.song.model import Char

QUIET_DB = -25.0
START_SHIFT_S = 0.030


def align_chars(
    model: torch.nn.Module, vocals: torch.Tensor, chars: list[Char], device: str
) -> list[CharTiming]:

    emissions = compute_emissions(model, vocals, device).tolist()
    tokens, owners = tokenize(chars, labels())
    path = viterbi(emissions, tokens)
    frame_s = SAMPLES_PER_FRAME / SAMPLE_RATE
    timings = char_timings(path, owners, tokens, emissions, frame_s)
    timings = shift_starts(timings, START_SHIFT_S)
    timings = extend_ends(timings, frame_energy_db(vocals), frame_s, QUIET_DB)
    return timings
