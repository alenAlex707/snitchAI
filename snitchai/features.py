"""Compute 2D features from a Stage 1 landmark trace."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


# MediaPipe landmark indices in MCP, PIP, DIP, fingertip order.
FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def joint_angle_deg(a, b, c):
    """Return the image-plane angle ABC when both segments have length."""
    ux, uy = a[0] - b[0], a[1] - b[1]
    vx, vy = c[0] - b[0], c[1] - b[1]
    if (ux, uy) == (0, 0) or (vx, vy) == (0, 0):
        return None

    dot = ux * vx + uy * vy
    cross = ux * vy - uy * vx
    return math.degrees(math.atan2(abs(cross), dot))


def hand_features(landmarks, width_px, height_px):
    if landmarks is None:
        return None
    if len(landmarks) != 21 or width_px <= 0 or height_px <= 0:
        raise ValueError("Expected 21 landmarks and positive frame dimensions.")

    points = [(x * width_px, y * height_px) for x, y, _ in landmarks]
    wrist_x, wrist_y = points[0]
    palm_length = math.dist(points[0], points[9])
    if palm_length == 0:
        return None

    fingertip_xy = {}
    pip_deg = {}
    for finger, (mcp, pip, dip, tip) in FINGERS.items():
        tip_x, tip_y = points[tip]
        fingertip_xy[finger] = [
            (tip_x - wrist_x) / palm_length,
            (tip_y - wrist_y) / palm_length,
        ]
        pip_deg[finger] = joint_angle_deg(points[mcp], points[pip], points[dip])

    return {"fingertip_xy": fingertip_xy, "pip_deg": pip_deg}


def extract_features(trace: Path, output: Path) -> int:
    if trace.resolve() == output.resolve():
        raise ValueError("Choose a separate output path for the feature trace.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged_output = Path(staging) / output.name
        with trace.open(encoding="utf-8") as source, staged_output.open(
            "w", encoding="utf-8"
        ) as target:
            rows = 0
            for rows, line in enumerate(source, start=1):
                try:
                    frame = json.loads(line)
                    record = {
                        "frame_index": frame["frame_index"],
                        "timestamp_ms": frame["timestamp_ms"],
                        "features": hand_features(
                            frame["landmarks"], frame["width_px"], frame["height_px"]
                        ),
                    }
                    encoded = json.dumps(record, allow_nan=False)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{trace}:{rows}: {error}") from error
                target.write(encoded + "\n")

        if rows == 0:
            raise ValueError(f"No frame records in {trace}.")
        staged_output.replace(output)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Stage 1 JSONL trace")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    args = parser.parse_args()
    try:
        rows = extract_features(args.trace, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {rows} frames to {args.output}")


if __name__ == "__main__":
    main()
