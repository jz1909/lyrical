from pathlib import Path

import pytest
from m4singer_clip import EvalClip
from metric import ClipErrors, clip_errors, is_gross_failure, summarize, within

from lyrical.align.spans import CharTiming

CLIP = EvalClip(
    name="x", singer="s", wav_path=Path("x.wav"), text="我们", starts=(1.0, 2.0), ends=(1.5, 3.0)
)
PREDICTED = [CharTiming(1.05, 1.3, 0.9), CharTiming(1.9, 2.7, 0.9)]


def test_clip_errors_are_predicted_minus_true_in_ms() -> None:

    errors = clip_errors(PREDICTED, CLIP)

    assert errors.starts == [50.0, -100.0]
    assert errors.ends == [-200.0, -300.0]


def test_clip_errors_raises_on_a_char_count_mismatch() -> None:

    with pytest.raises(ValueError):
        clip_errors(PREDICTED[:1], CLIP)


def test_within_counts_both_signs_and_includes_the_threshold() -> None:

    assert within([50.0, -50.0, 51.0, -120.0], 50) == 0.5


def test_within_is_not_fooled_by_float_noise() -> None:

    errors = clip_errors([CharTiming(1.05, 1.5, 1), CharTiming(2.0, 3.0, 1)], CLIP)

    assert within(errors.starts, 50) == 1.0


def test_gross_failure_uses_the_mean_not_the_sum() -> None:

    assert not is_gross_failure(ClipErrors(starts=[60.0] * 20, ends=[0.0] * 20))
    assert is_gross_failure(ClipErrors(starts=[-3000.0, 2000.0], ends=[0.0, 0.0]))


def test_summarize() -> None:

    far = ClipErrors(starts=[3000.0, 3000.0], ends=[3000.0, 3000.0])
    scores = summarize([clip_errors(PREDICTED, CLIP), far])

    assert scores.clips == 2
    assert scores.chars == 4
    assert scores.start_mean_ms == pytest.approx((50 + 100 + 3000 + 3000) / 4)
    assert scores.start_median_ms == pytest.approx((100 + 3000) / 2)
    assert scores.start_bias_ms == pytest.approx((50 - 100 + 3000 + 3000) / 4)
    assert scores.end_bias_ms == pytest.approx((-200 - 300 + 3000 + 3000) / 4)
    assert scores.start_within == {50: 0.25, 100: 0.5, 200: 0.5}
    assert scores.end_within == {50: 0.0, 100: 0.0, 200: 0.25}
    assert scores.gross_failure_rate == 0.5
