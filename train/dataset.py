from pathlib import Path

import numpy as np
import torch
from preprocess import Item
from torch.utils.data import Dataset

EPSILON = 1e-7


def normalize(waveform: torch.Tensor) -> torch.Tensor:

    return (waveform - waveform.mean()) / (waveform.std() + EPSILON)


class ClipDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, items: list[Item], cache_dir: Path) -> None:

        self.items = items
        self.cache_dir = cache_dir

    def __len__(self) -> int:

        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:

        item = self.items[index]
        audio = np.load(self.cache_dir / item.audio_file)
        waveform = normalize(torch.from_numpy(audio).float())
        tokens = torch.tensor(item.tokens, dtype=torch.long)
        return waveform, tokens
