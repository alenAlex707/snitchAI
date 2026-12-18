"""Find complete finger-curl movements in a Stage 2 feature trace."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


DEFAULT_MIN_DROP_DEG = 15.0
MIN_TIP_RADIUS_CHANGE = 0.2  # In units of palm length.


@dataclass(frozen=True)
class AngleSample:
    frame_index: int
    timestamp_ms: int
    index_deg: float
    middle_deg: float
    index_radius: float | None = None
    middle_radius: float | None = None


@dataclass(frozen=True)
class CurlSegment:
    start_ms: int
    end_ms: int
    index_drop_deg: float
    middle_drop_deg: float


def _has_curl_evidence(start: AngleSample, bent: AngleSample, min_drop_deg: float) -> bool:
    if min_drop_deg == 0:
        return True

    for drop, before, after in (
        (start.index_deg - bent.index_deg, start.index_radius, bent.index_radius),
        (start.middle_deg - bent.middle_deg, start.middle_radius, bent.middle_radius),
    ):
        if drop >= min_drop_deg:
            # Older angle-only traces lack the extra geometric evidence.
            if before is None or after is None or abs(after - before) >= MIN_TIP_RADIUS_CHANGE:
                return True
    return False


def _has_reopened(
    start: AngleSample, bent: AngleSample, previous: AngleSample, sample: AngleSample,
    min_drop_deg: float,
) -> bool:
    if min_drop_deg == 0:
        return False

    for initial, closed, before, now in (
        (start.index_deg, bent.index_deg, previous.index_deg, sample.index_deg),
        (start.middle_deg, bent.middle_deg, previous.middle_deg, sample.middle_deg),
    ):
        bend = initial - closed
        recovery = max(min_drop_deg, bend / 2)
        if bend >= min_drop_deg and min(before, now) - closed >= recovery:
            return True
    return False


def segment_curls(
    samples: Iterable[AngleSample | None],
    min_speed_deg_s: float,
    quiet_ms: int,
    *,
    min_drop_deg: float = DEFAULT_MIN_DROP_DEG,
) -> Iterator[CurlSegment]:
    """Find curls separated by a reopening, with a quiet interval as a fallback end."""
    previous = start = last_moving = None
    held_curl = None
    for sample in samples:
        prior, previous = previous, sample
        if (
            sample is None or prior is None
            or sample.frame_index != prior.frame_index + 1
        ):
            # A tracking gap gives no evidence about when the curl ended.
            start = last_moving = held_curl = None
            continue

        if held_curl is not None:
            if _has_reopened(*held_curl, prior, sample, min_drop_deg):
                held_curl = None
            continue

        elapsed_ms = sample.timestamp_ms - prior.timestamp_ms
        largest_drop = max(prior.index_deg - sample.index_deg, prior.middle_deg - sample.middle_deg)
        moving = 1000 * largest_drop >= min_speed_deg_s * elapsed_ms

        if start is not None and last_moving is not None:
            reopened = _has_reopened(start, last_moving, prior, sample, min_drop_deg)
            settled = not moving and sample.timestamp_ms - last_moving.timestamp_ms >= quiet_ms
            if reopened or settled:
                index_drop = start.index_deg - last_moving.index_deg
                middle_drop = start.middle_deg - last_moving.middle_deg
                if min_drop_deg == 0 or max(index_drop, middle_drop) >= min_drop_deg:
                    if not reopened and min_drop_deg > 0:
                        # Settling can finish a curl while the finger is still bent.
                        held_curl = (start, last_moving)
                    if _has_curl_evidence(start, last_moving, min_drop_deg):
                        yield CurlSegment(
                            start_ms=start.timestamp_ms,
                            end_ms=last_moving.timestamp_ms,
                            index_drop_deg=index_drop,
                            middle_drop_deg=middle_drop,
                        )
                start = last_moving = None
                continue

        if moving:
            if start is None:
                start = prior
            last_moving = sample
