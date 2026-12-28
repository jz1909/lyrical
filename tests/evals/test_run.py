import json
import subprocess
from pathlib import Path

import pytest
import run
import torch
from m4singer_clip import EvalClip, load_clip
from metric import summarize

from lyrical.align import core


def fake_emissions(model: object, waveform: torch.Tensor, device: str) -> torch.Tensor:

    frames = (waveform.shape[1] - 400) // 320 + 1
    return torch.randn(frames, 28, generator=torch.Generator().manual_seed(0)).log_softmax(-1)


def test_clip_chars_adds_pinyin() -> None:

    clip = EvalClip("x", "s", Path("x.wav"), "我们", (0.0, 0.5), (0.5, 1.0))

    chars = run.clip_chars(clip)

    assert [(ch.c, ch.pinyin) for ch in chars] == [("我", "wo3"), ("们", "men5")]


def test_clip_chars_raises_when_chars_and_gold_disagree() -> None:

    clip = EvalClip("x", "s", Path("x.wav"), "ok", (0.0, 0.5), (0.5, 1.0))

    with pytest.raises(ValueError, match="1 chars but 2 gold intervals"):
        run.clip_chars(clip)


def test_run_eval_and_save_report(
    make_clip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    path = make_clip("Alto-1#a", "0000", [(0.0, 0.3, "<SP>"), (0.3, 1.0, "我"), (1.0, 2.0, "们")])
    wav = str(path.with_suffix(".wav"))
    tone = ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5", "-ac", "1", "-y", wav]
    subprocess.run(tone, check=True, capture_output=True)
    monkeypatch.setattr(core, "compute_emissions", fake_emissions)
    clip = load_clip(path)

    scores, errors = run.run_eval(torch.nn.Identity(), [clip, clip], "cpu")

    assert len(errors) == 2
    assert scores == summarize(errors)
    assert scores.chars == 4

    out = tmp_path / "eval" / "report.json"
    run.save_report(scores, {"model": "fake"}, out)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["params"] == {"model": "fake"}
    assert report["scores"]["chars"] == 4
