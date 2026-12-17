"""Find complete finger-curl movements in a Stage 2 feature trace."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


DEFAULT_MIN_DROP_DEG = 15.0


@dataclass(frozen=True)
class AngleSample:
    frame_index: int
    timestamp_ms: int
    index_deg: float
    middle_deg: float


@dataclass(frozen=True)
class CurlSegment:
    start_ms: int
    end_ms: int
    index_drop_deg: float
    middle_drop_deg: float


def segment_curls(
    samples: Iterable[AngleSample | None],
    min_speed_deg_s: float,
    quiet_ms: int,
    *,
    min_drop_deg: float = DEFAULT_MIN_DROP_DEG,
) -> Iterator[CurlSegment]:
    """Yield completed movements with enough net bend in either finger."""
    previous = start = last_moving = None
    for sample in samples:
        if (
            sample is None or previous is None
            or sample.frame_index != previous.frame_index + 1
        ):
            # A tracking gap gives no evidence about when the curl ended.
            start = last_moving = None
        else:
            elapsed_ms = sample.timestamp_ms - previous.timestamp_ms
            largest_drop = max(
                previous.index_deg - sample.index_deg,
                previous.middle_deg - sample.middle_deg,
            )
            if 1000 * largest_drop >= min_speed_deg_s * elapsed_ms:
                if start is None:
                    start = previous
                last_moving = sample
            elif (
                start is not None and last_moving is not None
                and sample.timestamp_ms - last_moving.timestamp_ms >= quiet_ms
            ):
                index_drop = start.index_deg - last_moving.index_deg
                middle_drop = start.middle_deg - last_moving.middle_deg
                if min_drop_deg == 0 or max(index_drop, middle_drop) >= min_drop_deg:
                    yield CurlSegment(
                        start_ms=start.timestamp_ms,
                        end_ms=last_moving.timestamp_ms,
                        index_drop_deg=index_drop,
                        middle_drop_deg=middle_drop,
                    )
                start = last_moving = None
        previous = sample
