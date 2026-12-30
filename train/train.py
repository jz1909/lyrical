import dataclasses
import itertools
import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import typer
from batching import Batch, collate, make_batches
from dataset import ClipDataset
from model import count_parameters, forward_log_probs, load_for_training, save_checkpoint
from preprocess import Item, load_manifest
from torch.nn.functional import ctc_loss
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.utils.data import DataLoader
from torchaudio.models import Wav2Vec2Model

from lyrical.align.emissions import SAMPLE_RATE

LOG_EVERY = 50


@dataclass(frozen=True)
class Config:
    hours: float | None
    steps: int
    lr: float
    warmup_steps: int
    max_seconds: float
    seed: int


def pick_items(items: list[Item], hours: float | None, seed: int) -> list[Item]:

    if hours is None:
        return list(items)

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    picked = []
    running_seconds = 0.0
    for item in shuffled:
        if running_seconds >= hours * 3600:
            break

        picked.append(item)
        running_seconds += item.num_samples / SAMPLE_RATE

    return picked


def batch_stream(dataset: ClipDataset, max_seconds: float) -> Iterator[Batch]:

    for epoch in itertools.count():
        batches_idxs = make_batches(dataset.items, max_seconds, seed=epoch)
        loader = DataLoader(dataset, batch_sampler=batches_idxs, collate_fn=collate)

        yield from loader


def lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:

    if step < warmup_steps:
        return step / warmup_steps

    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def train_step(
    model: Wav2Vec2Model,
    batch: Batch,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    device: str,
) -> float | None:

    batch = batch.to(device)
    log_probs, frame_lengths = forward_log_probs(model, batch.waveforms, batch.wave_lengths)
    loss = ctc_loss(
        log_probs.transpose(0, 1),
        batch.targets,
        frame_lengths,
        batch.target_lengths,
        blank=0,
    )

    if not torch.isfinite(loss):
        optimizer.zero_grad()
        return None

    loss.backward()
    clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return loss.item()


def train(config: Config, cache_dir: Path, out_dir: Path, device: str) -> None:

    items = load_manifest(cache_dir / "manifest.json")
    curr_items = pick_items(items, config.hours, seed=config.seed)
    hours = sum(item.num_samples for item in curr_items) / SAMPLE_RATE / 3600
    print(f"{len(curr_items)} clips, {hours:.2f} h")

    dataset = ClipDataset(curr_items, cache_dir=cache_dir)
    model = load_for_training(device)
    trainable, total = count_parameters(model)
    print(f"training {trainable / 1e6:.1f} M of {total / 1e6:.1f} M parameters")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=config.lr)
    scheduler = LambdaLR(optimizer, lambda s: lr_scale(s, config.warmup_steps, config.steps))

    losses = []
    skipped = 0
    window = []
    batches = batch_stream(dataset, config.max_seconds)
    for step, batch in zip(range(1, config.steps + 1), batches, strict=False):
        loss = train_step(model, batch, optimizer, scheduler, device)
        if loss is None:
            skipped += 1
        else:
            losses.append({"step": step, "loss": loss})
            window.append(loss)

        if step % LOG_EVERY == 0:
            average = sum(window) / len(window) if window else float("nan")
            print(f"step {step}/{config.steps}  loss {average:.4f}  skipped {skipped}")
            window = []

    out_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, out_dir / "last.pt")
    config_json = json.dumps(dataclasses.asdict(config), indent=2)
    (out_dir / "config.json").write_text(config_json + "\n")
    losses_json = json.dumps({"skipped": skipped, "losses": losses})
    (out_dir / "losses.json").write_text(losses_json + "\n")
    print(f"saved to {out_dir}")


def main(
    out_dir: Path,
    hours: float | None = None,
    steps: int = 3000,
    lr: float = 3e-5,
    warmup_steps: int = 300,
    max_seconds: float = 60.0,
    seed: int = 0,
    cache_dir: Path = Path("data/cache/m4singer16k"),
    device: str = "cuda",
) -> None:

    config = Config(hours, steps, lr, warmup_steps, max_seconds, seed)
    train(config, cache_dir, out_dir, device)


if __name__ == "__main__":
    typer.run(main)
