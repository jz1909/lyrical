import random
from dataclasses import dataclass

import torch
from preprocess import Item

from lyrical.align.emissions import SAMPLE_RATE


@dataclass(frozen=True)
class Batch:
    waveforms: torch.Tensor
    wave_lengths: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor

    def to(self, device: str) -> "Batch":

        return Batch(
            self.waveforms.to(device),
            self.wave_lengths.to(device),
            self.targets.to(device),
            self.target_lengths.to(device),
        )


def make_batches(items: list[Item], max_seconds: float, seed: int) -> list[list[int]]:

    sorted_range = sorted(range(len(items)), key=lambda i: items[i].num_samples)
    result = []
    local_batch = []
    for i in sorted_range:
        curr_seconds = items[i].num_samples / SAMPLE_RATE
        padded_seconds = (len(local_batch) + 1) * curr_seconds
        if local_batch and padded_seconds > max_seconds:
            result.append(local_batch)
            local_batch = []

        local_batch.append(i)

    if local_batch:
        result.append(local_batch)

    random.Random(seed).shuffle(result)
    return result


def collate(examples: list[tuple[torch.Tensor, torch.Tensor]]) -> Batch:

    waveforms = torch.nn.utils.rnn.pad_sequence([w for w, _ in examples], batch_first=True)
    wave_lengths = torch.tensor([len(w) for w, _ in examples])
    targets = torch.cat([t for _, t in examples])
    target_lengths = torch.tensor([len(t) for _, t in examples])

    return Batch(waveforms, wave_lengths, targets, target_lengths)
