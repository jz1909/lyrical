from pathlib import Path

import torch
import typer
from batching import collate, make_batches
from dataset import ClipDataset
from preprocess import load_manifest
from torch.utils.data import DataLoader
from torchaudio.models import Wav2Vec2Model

from lyrical.align.emissions import load_model


def main(
    cache_dir: Path = Path("data/cache/m4singer16k"),
    max_seconds: float = 60.0,
    device: str = "cuda",
) -> None:

    items = load_manifest(cache_dir / "manifest.json")
    batches = make_batches(items, max_seconds, seed=0)
    longest = max(batches, key=lambda b: max(items[i].num_samples for i in b))
    loader = DataLoader(ClipDataset(items, cache_dir), batch_sampler=[longest], collate_fn=collate)
    batch = next(iter(loader))

    inner = load_model(device).model
    assert isinstance(inner, Wav2Vec2Model)
    inner.train()
    inner.feature_extractor.requires_grad_(False)

    with torch.autocast(device, dtype=torch.bfloat16):
        logits, frame_lengths = inner(batch.waveforms.to(device), batch.wave_lengths.to(device))
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    ctc = torch.nn.CTCLoss(blank=0)
    loss = ctc(log_probs.transpose(0, 1), batch.targets, frame_lengths, batch.target_lengths)
    loss.backward()

    print(f"batches per epoch: {len(batches)}")
    waves, targets = batch.wave_lengths, batch.target_lengths
    print(f"batch: {len(waves)} clips, samples min/max {waves.min().item()}/{waves.max().item()}")
    print(f"log_probs (B, T, C): {tuple(log_probs.shape)}")
    print(f"frames min/max: {frame_lengths.min().item()}/{frame_lengths.max().item()}")
    print(f"targets min/max length: {targets.min().item()}/{targets.max().item()}")
    print(f"loss: {loss.item():.4f}  finite: {torch.isfinite(loss).item()}")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    typer.run(main)
