import argparse
import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CleanMeta:
    method: str
    window: int
    n_sigma: float
    replaced: int
    total: int


def hampel_filter(values: np.ndarray, window: int = 7, n_sigma: float = 3.0):
    """Return (cleaned_values, replaced_mask) using a Hampel filter.

    - window: half-window size on each side.
    - n_sigma: threshold in MAD units.

    Notes:
      Hampel identifies spikes by comparing each point to the local median.
      It replaces detected outliers with the local median.
    """
    x = values.astype(np.float64, copy=True)
    n = x.size
    replaced = np.zeros(n, dtype=bool)

    # Robust scale factor: MAD -> std
    k = 1.4826

    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        w = x[lo:hi]
        med = np.median(w)
        mad = np.median(np.abs(w - med))
        if mad == 0:
            continue
        thresh = n_sigma * k * mad
        if abs(x[i] - med) > thresh:
            x[i] = med
            replaced[i] = True

    return x, replaced


def load_events(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected Nx3 list [wall_time, step, value] in {path}")
    return arr


def save_cleaned(path_in: str, arr_in: np.ndarray, cleaned_values: np.ndarray, mask: np.ndarray, meta: CleanMeta):
    out_arr = arr_in.copy()
    out_arr[:, 2] = cleaned_values

    base = os.path.basename(path_in)
    name, ext = os.path.splitext(base)
    out_path = os.path.join(os.path.dirname(path_in), f"cleaned_{name}{ext}")

    payload = {
        "__meta__": {
            "source": base,
            "method": meta.method,
            "window": meta.window,
            "n_sigma": meta.n_sigma,
            "total_points": meta.total,
            "replaced_points": meta.replaced,
            "replaced_ratio": meta.replaced / meta.total if meta.total else 0.0,
            "note": (
                "This is a derived file. Original data is kept unchanged. "
                "Values flagged as spikes by a robust Hampel filter were replaced "
                "with the local median."
            ),
        },
        "data": out_arr.tolist(),
        "replaced_indices": np.flatnonzero(mask).astype(int).tolist(),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return out_path


def main():
    p = argparse.ArgumentParser(
        description="Create cleaned_*.json derived files (keeps originals untouched)"
    )
    p.add_argument("inputs", nargs="+", help="Input JSON files (Nx3: [wall_time, step, value])")
    p.add_argument("--window", type=int, default=7, help="Hampel half-window size")
    p.add_argument("--n-sigma", type=float, default=3.0, help="Outlier threshold in MAD units")
    args = p.parse_args()

    for path in args.inputs:
        arr = load_events(path)
        vals = arr[:, 2]
        cleaned, mask = hampel_filter(vals, window=args.window, n_sigma=args.n_sigma)
        meta = CleanMeta(
            method="hampel",
            window=args.window,
            n_sigma=args.n_sigma,
            replaced=int(mask.sum()),
            total=int(mask.size),
        )
        out_path = save_cleaned(path, arr, cleaned, mask, meta)
        print(f"✓ wrote {out_path} (replaced {meta.replaced}/{meta.total})")


if __name__ == "__main__":
    main()
