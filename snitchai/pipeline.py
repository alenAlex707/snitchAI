"""Run landmark extraction, segmentation, classification, and ranking on one clip."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from snitchai.classify import DEFAULT_MIN_SPEED_DEG_S, DEFAULT_QUIET_MS, classify_trace
from snitchai.decode import decode_trace
from snitchai.features import extract_features


def run_video(
    video: Path, output: Path, *, examples: Path, model: Path,
    top_k: int = 3, penalties: Path | None = None,
) -> list[dict]:
    """Write and return the ranked gesture candidates for a video."""
    if top_k <= 0:
        raise ValueError("The number of ranked sequences must be positive.")

    inputs = {"video": video, "training examples": examples, "model": model}
    if penalties is not None:
        inputs["transition penalties"] = penalties
    if output.resolve() in {path.resolve() for path in inputs.values()}:
        raise ValueError("Choose an output path distinct from the inputs.")
    for label, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")

    from snitchai.landmarks import extract_landmarks

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        workspace = Path(staging)
        landmarks = workspace / "landmarks.jsonl"
        features = workspace / "features.jsonl"
        predictions = workspace / "predictions.jsonl"
        ranked = workspace / "ranked.json"
        extract_landmarks(video, model, landmarks)
        extract_features(landmarks, features)
        classify_trace(features, examples, predictions, DEFAULT_MIN_SPEED_DEG_S, DEFAULT_QUIET_MS)
        decode_trace(predictions, ranked, top_k, penalties)
        candidates = json.loads(ranked.read_text(encoding="utf-8"))
        ranked.replace(output)
        return candidates
