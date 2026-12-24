import math

import pytest
import torch
import torchaudio.functional as F

from lyrical.align.viterbi import viterbi


def log_grid(probs: list[list[float]]) -> list[list[float]]:

    return [[math.log(p) for p in row] for row in probs]


def score(emissions: list[list[float]], tokens: list[int], path: list[int]) -> float:

    return sum(row[tokens[j] if j >= 0 else 0] for row, j in zip(emissions, path, strict=True))


def test_example_1() -> None:

    probs = [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.7, 0.2, 0.1], [0.3, 0.1, 0.6], [0.8, 0.1, 0.1]]
    assert viterbi(log_grid(probs), [1, 2]) == [-1, 0, -1, 1, -1]


def test_example_2_repeat_needs_blank() -> None:

    probs = [[0.1, 0.9], [0.2, 0.8], [0.1, 0.9]]
    assert viterbi(log_grid(probs), [1, 1]) == [0, -1, 1]


def test_non_zero_blank() -> None:

    probs = [[0.3, 0.1, 0.6], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1]]
    assert viterbi(log_grid(probs), [0, 1], blank=2) == [-1, 0, -1, 1]


def test_every_frame_one_token() -> None:

    probs = [[0.1, 0.9, 0.0001], [0.1, 0.0001, 0.9]]
    assert viterbi(log_grid(probs), [1, 2]) == [0, 1]


@pytest.mark.parametrize("seed", range(20))
def test_matches_torchaudio(seed: int) -> None:

    generator = torch.Generator().manual_seed(seed)
    frames, labels, length = 40, 5, 8
    emissions = torch.randn(frames, labels, generator=generator).log_softmax(-1)
    tokens = torch.randint(1, labels, (length,), generator=generator).tolist()
    tokens[3] = tokens[2]

    path = viterbi(emissions.tolist(), tokens)
    expected, _ = F.forced_align(
        emissions[None], torch.tensor([tokens], dtype=torch.int32), blank=0
    )

    assert len(path) == frames
    assert [tokens[j] if j >= 0 else 0 for j in path] == expected[0].tolist()
    best = sum(emissions[t, c].item() for t, c in enumerate(expected[0].tolist()))
    assert score(emissions.tolist(), tokens, path) == pytest.approx(best, abs=1e-4)
