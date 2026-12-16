"""Measure gesture-sequence accuracy on a manifest of held-out clips."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Clip:
    clip_id: str
    session: str
    expected: tuple[str, ...]
    source: Path


@dataclass(frozen=True)
class ClipResult:
    clip_id: str
    session: str
    expected: tuple[str, ...]
    top1: tuple[str, ...] | None
    rank: int | None
    candidates: int
    top1_edits: int


def gesture_sequence(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(
        isinstance(label, str) and label.strip() for label in value
    ):
        raise ValueError("Expected a nonempty list of gesture labels in order.")
    return tuple(value)


def read_manifest(manifest: Path, source_key: str) -> list[Clip]:
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("The evaluation manifest must contain at least one clip.")

    clips = []
    seen_ids = set()
    seen_sources = set()
    for number, row in enumerate(rows, start=1):
        try:
            clip_id, session, source = row["id"], row["session"], row[source_key]
            if not all(isinstance(value, str) and value.strip() for value in (clip_id, session, source)):
                raise ValueError(f"The id, session, and {source_key} must be nonempty strings.")
            source = (manifest.parent / source).resolve()
            if clip_id in seen_ids or source in seen_sources:
                raise ValueError("Each clip id and input path must appear only once.")
            expected = gesture_sequence(row["expected"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{manifest}, clip {number}: {error}") from error
        clips.append(Clip(clip_id, session, expected, source))
        seen_ids.add(clip_id)
        seen_sources.add(source)
    return clips


def read_ranking(path: Path) -> list[tuple[str, ...]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("A Stage 5 ranking must be a JSON array.")
    ranking = [gesture_sequence(row["gestures"]) for row in rows]
    if len(set(ranking)) != len(ranking):
        raise ValueError("A ranking must contain distinct gesture sequences.")
    return ranking


def edit_count(expected: Sequence[str], predicted: Sequence[str]) -> int:
    """Count the fewest gesture insertions, deletions, and substitutions."""
    previous = list(range(len(predicted) + 1))
    for expected_index, expected_label in enumerate(expected, start=1):
        current = [expected_index]
        for predicted_index, predicted_label in enumerate(predicted, start=1):
            current.append(min(
                previous[predicted_index] + 1,
                current[predicted_index - 1] + 1,
                previous[predicted_index - 1] + (expected_label != predicted_label),
            ))
        previous = current
    return previous[-1]


def score_clip(clip: Clip, ranking: list[tuple[str, ...]]) -> ClipResult:
    rank = next((rank for rank, candidate in enumerate(ranking, start=1) if candidate == clip.expected), None)
    top1 = ranking[0] if ranking else None
    return ClipResult(
        clip.clip_id, clip.session, clip.expected, top1, rank, len(ranking),
        edit_count(clip.expected, top1 or ()),
    )


def summarize(results: list[ClipResult], top_k: list[int]) -> dict:
    top_k_scores = {}
    for k in top_k:
        correct = sum(result.rank is not None and result.rank <= k for result in results)
        top_k_scores[str(k)] = {"correct": correct, "accuracy": correct / len(results)}
    edits = sum(result.top1_edits for result in results)
    expected_gestures = sum(len(result.expected) for result in results)
    return {
        "clips": len(results),
        "clips_without_candidates": sum(result.candidates == 0 for result in results),
        "top_k": top_k_scores,
        "top1_gesture_edits": edits,
        "expected_gestures": expected_gestures,
        "top1_gesture_error_rate": edits / expected_gestures,
    }


def rank_video(
    video: Path, workspace: Path, examples: Path, model: Path, top_k: int, penalties: Path | None
) -> list[tuple[str, ...]]:
    from snitchai.classify import DEFAULT_MIN_SPEED_DEG_S, DEFAULT_QUIET_MS, classify_trace
    from snitchai.decode import decode_trace
    from snitchai.features import extract_features
    from snitchai.landmarks import extract_landmarks

    landmarks = workspace / "landmarks.jsonl"
    features = workspace / "features.jsonl"
    predictions = workspace / "predictions.jsonl"
    ranked = workspace / "ranked.json"
    extract_landmarks(video, model, landmarks)
    extract_features(landmarks, features)
    classify_trace(features, examples, predictions, DEFAULT_MIN_SPEED_DEG_S, DEFAULT_QUIET_MS)
    decode_trace(predictions, ranked, top_k, penalties)
    return read_ranking(ranked)


def evaluate_manifest(
    manifest: Path, output: Path, top_k: list[int],
    *, examples: Path | None = None, model: Path | None = None, penalties: Path | None = None,
) -> dict:
    top_k = sorted(set(top_k))
    if not top_k or top_k[0] <= 0:
        raise ValueError("Each k must be positive.")
    if (examples is None) != (model is None) or (examples is None and penalties is not None):
        raise ValueError("Video evaluation needs both --examples and --model. Penalties apply in video mode.")
    clips = read_manifest(manifest, "video" if examples is not None else "ranked")
    inputs = (manifest, examples, model, penalties, *(clip.source for clip in clips))
    if output.resolve() in {path.resolve() for path in inputs if path is not None}:
        raise ValueError("Choose a report path distinct from the inputs.")

    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    by_session = defaultdict(list)
    with TemporaryDirectory(dir=output.parent) as staging:
        workspace = Path(staging)
        for clip in clips:
            try:
                if examples is not None and model is not None:
                    ranking = rank_video(clip.source, workspace, examples, model, top_k[-1], penalties)
                else:
                    ranking = read_ranking(clip.source)
            except (KeyError, TypeError, OSError, RuntimeError, ValueError) as error:
                raise ValueError(f"Clip {clip.clip_id} ({clip.source}): {error}") from error
            result = score_clip(clip, ranking)
            results.append(result)
            by_session[clip.session].append(result)

        report = {
            "overall": summarize(results, top_k),
            "by_session": {session: summarize(items, top_k) for session, items in sorted(by_session.items())},
            "clips": [asdict(result) for result in results],
        }
        staged_report = workspace / "report.json"
        with staged_report.open("w", encoding="utf-8") as target:
            json.dump(report, target, indent=2, allow_nan=False)
            target.write("\n")
        staged_report.replace(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Held-out clip manifest JSON")
    parser.add_argument("--output", type=Path, required=True, help="Evaluation report JSON")
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3], help="Requested k values")
    parser.add_argument("--examples", type=Path, help="Stage 4 training examples for video mode")
    parser.add_argument("--model", type=Path, help="MediaPipe model bundle for video mode")
    parser.add_argument("--transition-penalties", type=Path, help="Optional transition penalties for video mode")
    args = parser.parse_args()
    try:
        report = evaluate_manifest(
            args.manifest, args.output, args.top_k,
            examples=args.examples, model=args.model, penalties=args.transition_penalties,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    total = report["overall"]["clips"]
    for k, score in report["overall"]["top_k"].items():
        print(f"Top-{k}: {score['correct']}/{total} ({score['accuracy']:.1%})")
    print(f"Wrote evaluation report to {args.output}")


if __name__ == "__main__":
    main()
