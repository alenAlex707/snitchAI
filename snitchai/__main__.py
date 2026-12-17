"""Rank open-air gesture sequences from a recorded video."""

import argparse
from pathlib import Path

from snitchai.pipeline import run_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Constant-frame-rate video of open-air gestures")
    parser.add_argument("--output", type=Path, help="Ranked JSON path (default: runs/<video>-sequences.json)")
    parser.add_argument(
        "--examples", type=Path, default=Path("experiments/dexter1-training.json"),
        help="Stage 4 training examples JSON",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/hand_landmarker.task"),
        help="MediaPipe model bundle",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Maximum number of candidates")
    parser.add_argument("--transition-penalties", type=Path, help="Optional Stage 5 transition penalties JSON")
    args = parser.parse_args()
    output = args.output or Path("runs") / f"{args.video.stem}-sequences.json"
    try:
        candidates = run_video(
            args.video, output, examples=args.examples, model=args.model,
            top_k=args.top_k, penalties=args.transition_penalties,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    for rank, candidate in enumerate(candidates, start=1):
        gestures = " -> ".join(candidate["gestures"])
        print(f"{rank}. {gestures} (cost {candidate['cost']:.2f})")
    if not candidates:
        print("No complete gestures detected.")
    print(f"Saved ranked sequences to {output}")


if __name__ == "__main__":
    main()
