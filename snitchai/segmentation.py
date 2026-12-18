"""Find complete finger-curl movements in a Stage 2 feature trace."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


DEFAULT_MIN_DROP_DEG = 15.0
MIN_TIP_RADIUS_CHANGE = 0.2  # In units of palm length.
OPENING_RADIUS_TOLERANCE = 0.15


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


def _angle_curls(
    samples: Iterable[AngleSample | None],
    min_speed_deg_s: float,
    quiet_ms: int,
    *,
    min_drop_deg: float = DEFAULT_MIN_DROP_DEG,
) -> Iterator[CurlSegment]:
    """Find angle-driven curls separated by reopening or a quiet interval."""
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


def _radius_curls(
    samples: list[AngleSample], radii: list[float], angles: list[float],
    min_speed_deg_s: float, min_drop_deg: float,
) -> Iterator[tuple[float, CurlSegment]]:
    """Find finger contractions supported by wrist-to-tip distance and angle."""
    peak = 0
    low = None
    opening_supported = False
    contracted_frames = reopened_frames = 0

    def confirmed_curl() -> tuple[float, CurlSegment] | None:
        if low is None or not opening_supported or contracted_frames < 2:
            return None
        contraction = radii[peak] - radii[low]
        # A projected angle can change very little when a finger bends out of
        # the image plane. Distance provides the additional evidence here.
        if angles[peak] < 90 or angles[peak] - angles[low] < min_drop_deg * 2 / 3:
            return None
        if not any(
            1000 * (angles[i - 1] - angles[i])
            >= min_speed_deg_s * (samples[i].timestamp_ms - samples[i - 1].timestamp_ms)
            for i in range(peak + 1, low + 1)
        ):
            return None

        start, bent = samples[peak], samples[low]
        return contraction, CurlSegment(
            start.timestamp_ms, bent.timestamp_ms,
            start.index_deg - bent.index_deg, start.middle_deg - bent.middle_deg,
        )

    for i in range(1, len(samples)):
        drop = radii[peak] - radii[i]
        if low is None:
            if drop <= 0:
                peak = i
                opening_supported = radii[i] - radii[i - 1] <= OPENING_RADIUS_TOLERANCE
            elif drop <= OPENING_RADIUS_TOLERANCE:
                opening_supported = True
            elif drop >= MIN_TIP_RADIUS_CHANGE:
                low = i
                contracted_frames = 1
                if radii[peak] - radii[i - 1] >= MIN_TIP_RADIUS_CHANGE / 2:
                    contracted_frames += 1
            continue

        if radii[i] < radii[low]:
            low = i
        if drop >= MIN_TIP_RADIUS_CHANGE / 2:
            contracted_frames += 1

        recovery = max(MIN_TIP_RADIUS_CHANGE / 2, (radii[peak] - radii[low]) / 2)
        if radii[i] - radii[low] >= recovery:
            reopened_frames += 1
        else:
            reopened_frames = 0

        if reopened_frames >= 2:
            candidate = confirmed_curl()
            if candidate is not None:
                yield candidate
            peak = max((i - 1, i), key=radii.__getitem__)
            opening_supported = abs(radii[i] - radii[i - 1]) <= OPENING_RADIUS_TOLERANCE
            low = None
            contracted_frames = reopened_frames = 0

    # Losing the hand can end a confirmed contraction. Require an observation
    # after the deepest bend so a cut-off, still-closing motion is not counted.
    if low is not None and low < len(samples) - 1:
        candidate = confirmed_curl()
        if candidate is not None:
            yield candidate


def _tracked_curls(
    samples: list[AngleSample], min_speed_deg_s: float, quiet_ms: int, min_drop_deg: float,
) -> Iterator[CurlSegment]:
    segments = list(_angle_curls(samples, min_speed_deg_s, quiet_ms, min_drop_deg=min_drop_deg))
    index_radii = [s.index_radius for s in samples if s.index_radius is not None]
    middle_radii = [s.middle_radius for s in samples if s.middle_radius is not None]
    if not samples or len(index_radii) != len(samples) or len(middle_radii) != len(samples):
        yield from segments
        return

    first = samples[0]
    if segments and first.frame_index > 0:
        initial = segments[0]
        # Tracking reacquisition can briefly distort an entering hand. A
        # short initial bend needs a second observation of the opening pose.
        if initial.start_ms == first.timestamp_ms and initial.end_ms - initial.start_ms < quiet_ms:
            opening_supported = any(
                drop >= min_drop_deg and abs(radii[1] - radii[0]) <= OPENING_RADIUS_TOLERANCE
                for drop, radii in (
                    (initial.index_drop_deg, index_radii),
                    (initial.middle_drop_deg, middle_radii),
                )
            )
            if not opening_supported:
                segments.pop(0)

    candidates = []
    for radii, angles in (
        (index_radii, [s.index_deg for s in samples]),
        (middle_radii, [s.middle_deg for s in samples]),
    ):
        candidates.extend(_radius_curls(samples, radii, angles, min_speed_deg_s, min_drop_deg))

    # Retain the established angle-based events. When radial contractions of
    # multiple fingers overlap, the strongest provides one additional event.
    for _, candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        if not any(
            segment.start_ms <= candidate.end_ms and candidate.start_ms <= segment.end_ms
            for segment in segments
        ):
            segments.append(candidate)
    yield from sorted(segments, key=lambda segment: segment.start_ms)


def segment_curls(
    samples: Iterable[AngleSample | None],
    min_speed_deg_s: float,
    quiet_ms: int,
    *,
    min_drop_deg: float = DEFAULT_MIN_DROP_DEG,
) -> Iterator[CurlSegment]:
    """Combine angle and fingertip contractions within continuous tracking runs."""
    if min_drop_deg == 0:
        yield from _angle_curls(samples, min_speed_deg_s, quiet_ms, min_drop_deg=min_drop_deg)
        return

    tracked = []
    for sample in samples:
        if sample is None or (tracked and sample.frame_index != tracked[-1].frame_index + 1):
            if tracked:
                yield from _tracked_curls(tracked, min_speed_deg_s, quiet_ms, min_drop_deg)
                tracked = []
        if sample is not None:
            tracked.append(sample)
    if tracked:
        yield from _tracked_curls(tracked, min_speed_deg_s, quiet_ms, min_drop_deg)
