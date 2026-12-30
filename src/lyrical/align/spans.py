import math
from dataclasses import dataclass, replace
from statistics import median


@dataclass(frozen=True)
class CharTiming:
    start: float
    end: float
    confidence: float


def char_timings(
    path: list[int],
    owners: list[int],
    tokens: list[int],
    emissions: list[list[float]],
    frame_s: float,
) -> list[CharTiming]:

    result = []

    curr_start = 0
    curr_start_s = 0.0
    curr_last = 0
    curr_end_s = 0.0
    running_confidence_sum = 0
    prev_char_owner = None
    curr_char_len = 0

    for i, index in enumerate(path):
        if index == -1:
            continue

        char_owner = owners[index]

        if char_owner == prev_char_owner:
            curr_char_len += 1
            running_confidence_sum += math.exp(emissions[i][tokens[index]])

        else:
            # push the prev first
            if prev_char_owner is not None:
                prev_char_confidence_mean = running_confidence_sum / curr_char_len
                curr_end_s = (curr_last + 1) * frame_s
                new_chartiming = CharTiming(
                    start=curr_start_s, end=curr_end_s, confidence=prev_char_confidence_mean
                )
                result.append(new_chartiming)

            curr_char_len = 1
            running_confidence_sum = math.exp(emissions[i][tokens[index]])
            curr_start = i
            curr_start_s = curr_start * frame_s
            prev_char_owner = char_owner

        curr_last = i

    prev_char_confidence_mean = running_confidence_sum / curr_char_len
    curr_end_s = (curr_last + 1) * frame_s
    last_chartiming = CharTiming(
        start=curr_start_s, end=curr_end_s, confidence=prev_char_confidence_mean
    )
    result.append(last_chartiming)

    return result


def extend_ends(
    timings: list[CharTiming], energy_db: list[float], frame_s: float, quiet_db: float
) -> list[CharTiming]:

    if not timings:
        return []

    threshold = median(energy_db) + quiet_db
    next_starts = [t.start for t in timings[1:]] + [math.inf]
    limits = [round(t.start / frame_s) for t in timings[1:]] + [len(energy_db)]

    result = []
    for timing, limit, next_start in zip(timings, limits, next_starts, strict=True):
        end_frame = limit
        for i in range(round(timing.end / frame_s), limit):
            if energy_db[i] < threshold:
                end_frame = i
                break

        result.append(replace(timing, end=min(end_frame * frame_s, next_start)))

    return result


def shift_starts(timings: list[CharTiming], shift_s: float) -> list[CharTiming]:

    return [replace(t, start=max(0.0, t.start - shift_s)) for t in timings]
