import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import torch
import typer
from m4singer_clip import GOLD_SINGERS, EvalClip, all_singers, load_clips
from metric import ClipErrors, Scores, clip_errors, summarize
from model import load_checkpoint

from lyrical.align.audio import decode_audio
from lyrical.align.core import align_chars
from lyrical.align.emissions import SAMPLE_RATE, load_model
from lyrical.enrich.pinyin import add_pinyin
from lyrical.ingest.lyrics import split_line
from lyrical.song.model import Char, Line

PROGRESS_EVERY = 100


def clip_chars(clip: EvalClip) -> list[Char]:

    clip_line = Line(text=clip.text, chars=split_line(clip.text))
    if len(clip_line.chars) != len(clip.starts):
        raise ValueError(
            f"{clip.name}: {len(clip_line.chars)} chars but {len(clip.starts)} gold intervals"
        )

    add_pinyin(clip_line)
    return clip_line.chars


def eval_clip(model: torch.nn.Module, clip: EvalClip, device: str) -> ClipErrors:

    vocals = torch.from_numpy(decode_audio(clip.wav_path, SAMPLE_RATE, 1))
    predicted = align_chars(model, vocals, clip_chars(clip), device)
    return clip_errors(predicted, clip)


def run_eval(
    model: torch.nn.Module, clips: list[EvalClip], device: str
) -> tuple[Scores, list[ClipErrors]]:

    clip_error_list = []
    for i, clip in enumerate(clips, start=1):
        clip_error_list.append(eval_clip(model, clip, device))
        if i % PROGRESS_EVERY == 0 or i == len(clips):
            print(f"{i}/{len(clips)} clips")

    return summarize(clip_error_list), clip_error_list


def save_report(scores: Scores, params: dict[str, object], out_path: Path) -> None:

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"params": params, "scores": dataclasses.asdict(scores)}
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(
    dataset_dir: Path,
    out: Annotated[Path, typer.Option("-o", "--output")],
    singers: Annotated[list[str] | None, typer.Option("--singer")] = None,
    all_: Annotated[bool, typer.Option("--all")] = False,
    device: str = "cuda",
    limit: int | None = None,
    checkpoint: Path | None = None,
) -> None:

    if all_ and singers:
        raise typer.BadParameter("use either --all or --singer, not both")

    chosen = all_singers(dataset_dir) if all_ else set(singers or GOLD_SINGERS)
    clips = load_clips(dataset_dir, chosen)[:limit]
    model = load_checkpoint(checkpoint, device) if checkpoint else load_model(device)
    scores, _ = run_eval(model, clips, device)

    params = {
        "dataset": "m4singer",
        "model": "MMS_FA",
        "checkpoint": str(checkpoint) if checkpoint else None,
        "singers": sorted(chosen),
        "clips": len(clips),
        "device": device,
        "ran_at": datetime.now(UTC).isoformat(),
    }
    save_report(scores, params, out)
    print(json.dumps(dataclasses.asdict(scores), indent=2))


if __name__ == "__main__":
    typer.run(main)
