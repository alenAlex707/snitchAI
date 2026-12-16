"""Rank sequences of open-air gestures from Stage 4 classification distances."""

import argparse
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from heapq import nsmallest
from itertools import chain
import json
from pathlib import Path
from sys import float_info
from tempfile import TemporaryDirectory


@dataclass(frozen=True, order=True)
class RankedSequence:
    cost: float
    gestures: tuple[str, ...]


def rank_sequences(
    costs_by_segment: Iterable[dict[str, float]],
    transition_penalties: dict[tuple[str, str], float],
    top_k: int,
) -> list[RankedSequence]:
    """Keep the best prefixes for each possible final gesture."""
    if top_k <= 0:
        raise ValueError("The number of sequences must be positive.")

    prefixes = {}
    for costs in costs_by_segment:
        if not prefixes:
            if any(first not in costs or second not in costs for first, second in transition_penalties):
                raise ValueError("Transition penalties must use gesture labels from the prediction trace.")
            prefixes = {label: [RankedSequence(cost, (label,))] for label, cost in costs.items()}
            continue

        next_prefixes = {}
        for label, cost in costs.items():
            # Future transitions depend only on the last gesture, so a more
            # expensive prefix with the same ending cannot overtake these.
            extensions = (
                RankedSequence(
                    prefix.cost + cost + transition_penalties.get((previous, label), 0),
                    (*prefix.gestures, label),
                )
                for previous, candidates in prefixes.items()
                for prefix in candidates
            )
            next_prefixes[label] = nsmallest(top_k, extensions)
        prefixes = next_prefixes

    return nsmallest(top_k, chain.from_iterable(prefixes.values()))


def is_cost(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= float_info.max


def read_distances(predictions: Path) -> Iterator[dict[str, float]]:
    previous_end = 0
    labels = None
    with predictions.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                prediction = json.loads(line)
                start, end = prediction["start_ms"], prediction["end_ms"]
                if not (type(start) is int and type(end) is int and previous_end <= start < end):
                    raise ValueError("Expected ordered, non-overlapping segments with integer timestamps.")
                costs = prediction["distances_deg"]
                if not isinstance(costs, dict) or not costs or not all(
                    label.strip() and is_cost(cost) for label, cost in costs.items()
                ):
                    raise ValueError("Expected a nonempty map of gesture labels to finite nonnegative distances.")
                if labels is None:
                    labels = costs.keys()
                elif labels != costs.keys():
                    raise ValueError("Every segment must have the same set of gesture labels.")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{predictions}:{number}: {error}") from error
            yield costs
            previous_end = end


def read_transition_penalties(path: Path | None) -> dict[tuple[str, str], float]:
    if path is None:
        return {}

    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, dict):
        raise ValueError("Transition penalties must be a JSON object keyed by the previous gesture.")
    penalties = {}
    for previous, next_gestures in rows.items():
        if not previous.strip() or not isinstance(next_gestures, dict):
            raise ValueError("Each previous gesture must map to an object keyed by the next gesture.")
        for following, penalty in next_gestures.items():
            if not following.strip() or not is_cost(penalty):
                raise ValueError("Each next gesture needs a name and a finite nonnegative penalty.")
            penalties[previous, following] = penalty
    return penalties


def decode_trace(
    predictions: Path, output: Path, top_k: int, penalties_path: Path | None = None
) -> int:
    inputs = [path.resolve() for path in (predictions, penalties_path) if path is not None]
    if output.resolve() in inputs:
        raise ValueError("Choose an output path distinct from the inputs.")

    penalties = read_transition_penalties(penalties_path)
    ranked = rank_sequences(read_distances(predictions), penalties, top_k)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged_output = Path(staging) / output.name
        with staged_output.open("w", encoding="utf-8") as target:
            json.dump([asdict(sequence) for sequence in ranked], target, indent=2, allow_nan=False)
            target.write("\n")
        staged_output.replace(output)
    return len(ranked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Stage 4 predictions JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Ranked sequences JSON")
    parser.add_argument("--top-k", type=int, default=3, help="Maximum number of ranked sequences")
    parser.add_argument("--transition-penalties", type=Path, help="Optional gesture transition penalties JSON")
    args = parser.parse_args()
    try:
        count = decode_trace(args.predictions, args.output, args.top_k, args.transition_penalties)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {count} ranked sequences to {args.output}")


if __name__ == "__main__":
    main()
