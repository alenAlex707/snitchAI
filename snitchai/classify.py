"""Segment a feature trace and classify its complete open-air finger curls."""

import argparse
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from snitchai.segmentation import DEFAULT_MIN_DROP_DEG, AngleSample, segment_curls


DEFAULT_MIN_SPEED_DEG_S = 80.0
DEFAULT_QUIET_MS = 200


def read_angle_samples(trace: Path) -> Iterator[AngleSample | None]:
    previous_frame = previous_ms = -1
    with trace.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                frame = json.loads(line)
                frame_index, timestamp_ms = frame["frame_index"], frame["timestamp_ms"]
                if not (
                    type(frame_index) is int and frame_index > previous_frame
                    and type(timestamp_ms) is int and timestamp_ms > previous_ms
                ):
                    raise ValueError("Frame indices and timestamps must be increasing integers.")
                features = frame["features"]
                sample = None
                if features is not None:
                    angles = features["pip_deg"]
                    index_deg, middle_deg = angles["index"], angles["middle"]
                    if index_deg is not None and middle_deg is not None:
                        if not (0 <= index_deg <= 180 and 0 <= middle_deg <= 180):
                            raise ValueError("Joint angles must be between 0 and 180 degrees.")
                        index_radius = middle_radius = None
                        if "fingertip_xy" in features:
                            tips = features["fingertip_xy"]
                            index_x, index_y = tips["index"]
                            middle_x, middle_y = tips["middle"]
                            index_radius = math.hypot(index_x, index_y)
                            middle_radius = math.hypot(middle_x, middle_y)
                            if not (math.isfinite(index_radius) and math.isfinite(middle_radius)):
                                raise ValueError("Fingertip distances must be finite.")
                        sample = AngleSample(
                            frame_index, timestamp_ms, index_deg, middle_deg,
                            index_radius, middle_radius,
                        )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{trace}:{line_number}: {error}") from error
            yield sample
            previous_frame, previous_ms = frame_index, timestamp_ms


def fit_centroids(examples: Path) -> dict[str, tuple[float, float]]:
    """Average the two angle drops independently for each labeled gesture."""
    rows = json.loads(examples.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Training examples must be a JSON array.")
    grouped = defaultdict(list)
    for number, row in enumerate(rows, start=1):
        try:
            label = row["label"]
            index_drop, middle_drop = row["index_drop_deg"], row["middle_drop_deg"]
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Each example needs a nonempty string label.")
            if not (-180 <= index_drop <= 180 and -180 <= middle_drop <= 180):
                raise ValueError("Angle drops must be between -180 and 180 degrees.")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{examples}, example {number}: {error}") from error
        grouped[label].append((index_drop, middle_drop))
    if len(grouped) < 2:
        raise ValueError("Provide labeled examples for at least two gestures.")
    return {
        label: (fmean(index for index, _ in pairs), fmean(middle for _, middle in pairs))
        for label, pairs in grouped.items()
    }


def classify_trace(
    trace: Path, examples: Path, output: Path, min_speed_deg_s: float, quiet_ms: int,
    *, min_drop_deg: float = DEFAULT_MIN_DROP_DEG,
) -> int:
    if output.resolve() in (trace.resolve(), examples.resolve()):
        raise ValueError("Choose an output path distinct from the inputs.")
    if not math.isfinite(min_speed_deg_s) or min_speed_deg_s <= 0 or quiet_ms <= 0:
        raise ValueError("Motion speed and quiet interval must be positive.")
    if not 0 <= min_drop_deg <= 180:
        raise ValueError("Minimum curl angle drop must be between 0 and 180 degrees.")

    centroids = fit_centroids(examples)
    segments = segment_curls(read_angle_samples(trace), min_speed_deg_s, quiet_ms, min_drop_deg=min_drop_deg)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged_output = Path(staging) / output.name
        count = 0
        with staged_output.open("w", encoding="utf-8") as target:
            for count, segment in enumerate(segments, start=1):
                distances = {
                    label: abs(segment.index_drop_deg - index) + abs(segment.middle_drop_deg - middle)
                    for label, (index, middle) in sorted(centroids.items())
                }
                record = asdict(segment)
                record["label"] = min(distances, key=distances.__getitem__)
                record["distances_deg"] = distances
                target.write(json.dumps(record, allow_nan=False) + "\n")
        staged_output.replace(output)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Stage 2 feature JSONL trace")
    parser.add_argument("--examples", type=Path, required=True, help="Labeled training examples (JSON)")
    parser.add_argument("--output", type=Path, required=True, help="Output predictions (JSONL)")
    parser.add_argument("--min-speed-deg-s", type=float, default=DEFAULT_MIN_SPEED_DEG_S)
    parser.add_argument("--quiet-ms", type=int, default=DEFAULT_QUIET_MS)
    parser.add_argument(
        "--min-drop-deg", type=float, default=DEFAULT_MIN_DROP_DEG,
        help="Angle-based minimum bend; tip-confirmed contractions need two-thirds of this (0 uses speed only)",
    )
    args = parser.parse_args()
    try:
        count = classify_trace(
            args.trace, args.examples, args.output, args.min_speed_deg_s, args.quiet_ms,
            min_drop_deg=args.min_drop_deg,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Classified {count} complete gestures in {args.output}")


if __name__ == "__main__":
    main()
