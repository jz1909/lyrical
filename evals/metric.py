from dataclasses import dataclass
from statistics import mean, median

from m4singer_clip import EvalClip

from lyrical.align.spans import CharTiming

THRESHOLDS_MS = (50, 100, 200)
GROSS_FAILURE_MS = 1000


@dataclass(frozen=True)
class ClipErrors:
    starts: list[float]
    ends: list[float]


@dataclass(frozen=True)
class Scores:
    clips: int
    chars: int
    start_mean_ms: float
    start_median_ms: float
    start_bias_ms: float
    end_mean_ms: float
    end_median_ms: float
    end_bias_ms: float
    start_within: dict[int, float]
    end_within: dict[int, float]
    gross_failure_rate: float


def clip_errors(predicted: list[CharTiming], clip: EvalClip) -> ClipErrors:

    predict_start = []
    predict_end = []

    for predict in predicted:
        predict_start.append(predict.start)
        predict_end.append(predict.end)

    start_errors = []
    end_errors = []

    for x_start, y_start in zip(predict_start, clip.starts, strict=True):
        start_errors.append(round((x_start - y_start) * 1000, 3))

    for x_end, y_end in zip(predict_end, clip.ends, strict=True):
        end_errors.append(round((x_end - y_end) * 1000, 3))

    new_clip_error = ClipErrors(start_errors, end_errors)

    return new_clip_error


def within(errors: list[float], threshold_ms: int) -> float:

    num_within = 0
    for error in errors:
        if abs(error) <= threshold_ms:
            num_within += 1

    return num_within / len(errors)


def is_gross_failure(errors: ClipErrors) -> bool:

    mean_error = mean(abs(start_error) for start_error in errors.starts)
    return mean_error > GROSS_FAILURE_MS


def summarize(all_errors: list[ClipErrors]) -> Scores:

    clips = len(all_errors)
    start_errors = [start for error in all_errors for start in error.starts]
    abs_start_errors = [abs(x) for x in start_errors]
    chars = len(start_errors)

    start_mean_ms = mean(abs_start_errors)
    start_median_ms = median(abs_start_errors)
    start_bias_ms = mean(start_errors)

    end_errors = [end for error in all_errors for end in error.ends]
    abs_end_errors = [abs(x) for x in end_errors]

    end_mean_ms = mean(abs_end_errors)
    end_median_ms = median(abs_end_errors)
    end_bias_ms = mean(end_errors)

    start_within = {}
    end_within = {}
    for threshold in THRESHOLDS_MS:
        start_within[threshold] = within(start_errors, threshold)
        end_within[threshold] = within(end_errors, threshold)

    failure_cnt = 0
    for error in all_errors:
        if is_gross_failure(error):
            failure_cnt += 1
    gross_failure_rate = failure_cnt / clips

    return Scores(
        clips=clips,
        chars=chars,
        start_mean_ms=start_mean_ms,
        start_median_ms=start_median_ms,
        start_bias_ms=start_bias_ms,
        end_mean_ms=end_mean_ms,
        end_median_ms=end_median_ms,
        end_bias_ms=end_bias_ms,
        start_within=start_within,
        end_within=end_within,
        gross_failure_rate=gross_failure_rate,
    )
