import torch
from batching import collate, make_batches
from preprocess import Item

from lyrical.align.emissions import SAMPLE_RATE


def items_of(seconds: list[float]) -> list[Item]:

    return [Item(str(i), f"{i}.npy", int(s * SAMPLE_RATE), (1,)) for i, s in enumerate(seconds)]


def padded_seconds(items: list[Item], batch: list[int]) -> float:

    return len(batch) * max(items[i].num_samples for i in batch) / SAMPLE_RATE


def test_short_clips_share_a_batch_and_long_ones_split() -> None:

    items = items_of([2.0, 5.0, 3.0, 2.0, 5.0])

    batches = make_batches(items, max_seconds=10, seed=0)

    assert sorted(map(sorted, batches)) == [[0, 2, 3], [1, 4]]


def test_every_clip_is_used_once_and_budgets_hold() -> None:

    seconds = [1.0 + (i * 37 % 11) for i in range(50)]
    items = items_of(seconds)

    batches = make_batches(items, max_seconds=30, seed=1)

    assert sorted(i for batch in batches for i in batch) == list(range(50))
    assert all(len(b) == 1 or padded_seconds(items, b) <= 30 for b in batches)


def test_edge_cases() -> None:

    assert make_batches([], max_seconds=10, seed=0) == []
    assert make_batches(items_of([3.0]), max_seconds=10, seed=0) == [[0]]
    assert make_batches(items_of([30.0]), max_seconds=10, seed=0) == [[0]]


def test_same_seed_same_batches() -> None:

    items = items_of([1.0 + (i % 7) for i in range(40)])

    assert make_batches(items, 12, seed=5) == make_batches(items, 12, seed=5)


def test_collate_pads_and_records_lengths() -> None:

    examples = [
        (torch.ones(3), torch.tensor([1, 2])),
        (torch.ones(5), torch.tensor([3])),
    ]

    batch = collate(examples)

    assert batch.waveforms.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch.wave_lengths.tolist() == [3, 5]
    assert batch.targets.tolist() == [1, 2, 3]
    assert batch.target_lengths.tolist() == [2, 1]


def test_batch_order_is_shuffled_not_short_to_long() -> None:

    items = items_of([float(s) for s in range(1, 21)])

    batches = make_batches(items, max_seconds=20, seed=0)
    longest = [max(items[i].num_samples for i in batch) for batch in batches]

    assert longest != sorted(longest)
    assert make_batches(items, max_seconds=20, seed=1) != batches
