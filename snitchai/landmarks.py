"""Extract one hand's landmarks per frame of a constant-frame-rate clip."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mediapipe as mp


def extract_landmarks(video: Path, model: Path, output: Path) -> int:
    """Write a JSON Lines trace and return the number of decoded frames."""
    if output.resolve() in (video.resolve(), model.resolve()):
        raise ValueError("Choose an output path distinct from the video and model.")

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 0 < fps <= 1000:
            raise ValueError("Video needs a valid frame rate of at most 1000 fps.")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        frame_index = 0
        with TemporaryDirectory(dir=output.parent) as staging:
            staged_output = Path(staging) / output.name
            with (
                mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker,
                staged_output.open("w", encoding="utf-8") as trace,
            ):
                while True:
                    success, frame = capture.read()
                    if not success:
                        break
                    height, width = frame.shape[:2]
                    timestamp_ms = round(1000 * (frame_index / fps))
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    hands = landmarker.detect_for_video(image, timestamp_ms).hand_landmarks

                    landmarks = None
                    if hands:
                        landmarks = [[point.x, point.y, point.z] for point in hands[0]]
                    record = {
                        "frame_index": frame_index,
                        "timestamp_ms": timestamp_ms,
                        "width_px": width,
                        "height_px": height,
                        "landmarks": landmarks,
                    }
                    trace.write(json.dumps(record, allow_nan=False) + "\n")
                    frame_index += 1

            if frame_index == 0:
                raise ValueError(f"No frames could be decoded from {video}.")
            staged_output.replace(output)
        return frame_index
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input gesture clip")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    args = parser.parse_args()
    try:
        frames = extract_landmarks(args.video, args.model, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {frames} frames to {args.output}")


if __name__ == "__main__":
    main()
