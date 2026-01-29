"""Compute training throughput (tokens/s) from TensorBoard-exported scalar JSON.

Assumptions
- Each JSON file is a list of [wall_time, step, value].
- Throughput is computed as:
    tokens_per_s = (delta_steps * batch_size * seq_len * world_size) / delta_wall_time_seconds

Notes
- This uses only the time span covered by the JSON file (first -> last point).
- It does not modify any source data.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ThroughputResult:
    name: str
    path: Path
    duration_s: float
    delta_steps: int
    tokens: int
    tokens_per_s: float


def _load_wall_time_and_steps(json_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Empty or invalid json: {json_path}")

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected Nx3 list in {json_path}, got shape {arr.shape}")

    wall_time = arr[:, 0]
    steps = arr[:, 1].astype(np.int64)

    # Sort and de-duplicate by step to avoid inflating step deltas.
    order = np.argsort(steps)
    wall_time = wall_time[order]
    steps = steps[order]
    _, idx = np.unique(steps, return_index=True)
    return wall_time[idx], steps[idx]


def compute_tokens_per_s(
    *,
    json_path: Path,
    name: str,
    batch_size: int,
    seq_len: int,
    world_size: int,
) -> ThroughputResult:
    wall_time, steps = _load_wall_time_and_steps(json_path)
    if steps.size < 2:
        raise ValueError(f"Not enough points to compute throughput: {json_path}")

    duration_s = float(wall_time[-1] - wall_time[0])
    delta_steps = int(steps[-1] - steps[0])
    if duration_s <= 0 or delta_steps <= 0:
        raise ValueError(
            f"Non-positive duration/step delta for {json_path}: duration_s={duration_s}, delta_steps={delta_steps}"
        )

    tokens = int(delta_steps) * int(batch_size) * int(seq_len) * int(world_size)
    tokens_per_s = tokens / duration_s

    return ThroughputResult(
        name=name,
        path=json_path,
        duration_s=duration_s,
        delta_steps=delta_steps,
        tokens=tokens,
        tokens_per_s=tokens_per_s,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute throughput (tokens/s) from scalar JSON")
    ap.add_argument("json", nargs="+", help="One or more scalar JSON files")
    ap.add_argument("--name", action="append", default=[], help="Optional display name(s), same order as json")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--world-size", type=int, default=1, help="Total data-parallel world size")

    args = ap.parse_args()

    json_paths = [Path(p) for p in args.json]
    names = list(args.name)
    if names and len(names) != len(json_paths):
        raise SystemExit("--name count must match number of json files")

    if not names:
        names = [p.stem for p in json_paths]

    results: list[ThroughputResult] = []
    for name, path in zip(names, json_paths):
        r = compute_tokens_per_s(
            json_path=path,
            name=name,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            world_size=args.world_size,
        )
        results.append(r)

    # Print a compact table.
    print(
        "name\tduration(min)\tdelta_steps\ttokens\ttokens/s"
    )
    for r in results:
        print(
            f"{r.name}\t{r.duration_s/60:.2f}\t{r.delta_steps}\t{r.tokens}\t{r.tokens_per_s:,.2f}"
        )


if __name__ == "__main__":
    main()
