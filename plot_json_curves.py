import json
import os
from dataclasses import dataclass
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# ---- Style ----
# ICML-like typography: serif (Times/STIX) + STIX math.
# Note: Matplotlib will pick the first available font on the system.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "STIXGeneral",
            "STIX Two Text",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        # Even larger font sizes for all elements
        "axes.titlesize": 34,
        "axes.titleweight": "bold",
        "axes.labelsize": 28,
        "axes.labelweight": "bold",
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "legend.fontsize": 22,
    }
)

# Keep a clean ICML-ish background.
sns.set_theme(style="whitegrid", context="talk")
sns.set_palette("colorblind")


@dataclass(frozen=True)
class Series:
    name: str
    steps: np.ndarray
    values: np.ndarray
    wall_time: np.ndarray


def _load_series(json_path: str, name: str | None = None) -> Series:
    """Load a JSON list of [wall_time, step, value] into arrays."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Empty or invalid json: {json_path}")

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected Nx3 list in {json_path}, got shape {arr.shape}")

    wall_time = arr[:, 0]
    steps = arr[:, 1].astype(np.int64)
    values = arr[:, 2]

    order = np.lexsort((wall_time, steps))
    base = os.path.basename(json_path)
    return Series(
        name=(name or os.path.splitext(base)[0]),
        steps=steps[order],
        values=values[order],
        wall_time=wall_time[order],
    )


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    window = min(window, x.size)
    kernel = np.ones(window, dtype=np.float64) / window
    # pad to keep same length
    pad = window // 2
    xpad = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.convolve(xpad, kernel, mode="valid")


def tb_exponential_smoothing(y: np.ndarray, smoothing: float = 0.6) -> np.ndarray:
    """TensorBoard-style exponential smoothing (smoothing=0: no smooth, 0.6 typical)."""
    if smoothing <= 0.0:
        return y.copy()
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = smoothing * out[i - 1] + (1 - smoothing) * y[i]
    return out


def _common_step_range(series_list: list[Series]) -> tuple[int, int] | None:
    """Return (min_step, max_step) for the intersection across all series."""
    mins: list[int] = []
    maxs: list[int] = []
    for s in series_list:
        if s.steps.size == 0:
            return None
        mins.append(int(s.steps.min()))
        maxs.append(int(s.steps.max()))

    lo = max(mins)
    hi = min(maxs)
    if lo > hi:
        return None
    return lo, hi


def _crop_to_step_range(s: Series, lo: int, hi: int) -> Series:
    mask = (s.steps >= lo) & (s.steps <= hi)
    return Series(name=s.name, steps=s.steps[mask], values=s.values[mask], wall_time=s.wall_time[mask])


def plot_series(
    series_list: Iterable[Series],
    *,
    x_mode: str = "steps",  # "steps" | "time"
    smooth_window: int = 9,
    show_points: bool = False,
    save_path: str = "json_curves.png",
    title: str | None = None,
    crop_common_steps: bool = True,
    annotate_end: bool | None = None,
):
    series_list = list(series_list)
    if not series_list:
        raise ValueError("No series to plot")

    # Default: annotate end only for time plots
    if annotate_end is None:
        annotate_end = (x_mode == "time")

    # Crop to overlapping step range first (useful for both step/time x-axes)
    if crop_common_steps:
        r = _common_step_range(series_list)
        if r is not None:
            lo, hi = r
            series_list = [_crop_to_step_range(s, lo, hi) for s in series_list]
            if title is None:
                title = f"TensorBoard Scalars (common steps: {lo}–{hi})"

    fig, ax = plt.subplots(figsize=(12.5, 7.5), dpi=200)

    # Collect end points for end markers
    end_points: list[tuple[float, float, str, str]] = []  # (x_end, y_end, name, color)

    for s in series_list:
        if x_mode == "time":
            x = (s.wall_time - s.wall_time[0]) / 60.0  # minutes
            xlabel = "Relative Time (min)"
        else:
            x = s.steps
            xlabel = "Step"

        y = s.values
        ys = tb_exponential_smoothing(y, smoothing=0.4)  # TensorBoard-style smoothing

        (line,) = ax.plot(x, ys, label=s.name, linewidth=2.8, alpha=0.95)

        if show_points:
            ax.scatter(x, y, s=10, alpha=0.12, color=line.get_color())

        if annotate_end and x.size:
            end_points.append((float(x[-1]), float(ys[-1]), s.name, line.get_color()))

    # End markers: vertical line at each curve end + label above the line.
    if annotate_end and end_points:
        # Sort by x for deterministic behavior
        end_points.sort(key=lambda t: (t[0], t[1]))

        xmin, xmax = ax.get_xlim()
        x_span = xmax - xmin if xmax > xmin else 1.0

        ymin, ymax = ax.get_ylim()
        y_span = ymax - ymin if ymax > ymin else 1.0

        # Use the actual curve start as the left boundary for fills.
        # For time plots, series are normalized so starts at 0.
        # For step plots, use the common-crop lower bound (min end_points x is still end).
        if x_mode == "time":
            fill_start_x = 0.0
        else:
            # If cropped to common steps, fill should start at the minimum visible x.
            fill_start_x = float(min(s.steps.min() for s in series_list))

        # Identify special endpoints by name
        lsgd_x: float | None = None
        lsgd_color: str | None = None
        ours_x: float | None = None
        ours_color: str | None = None
        baseline_x: float | None = None
        baseline_color: str | None = None

        for x_end, _y_end, name, color in end_points:
            lname = name.lower()
            if lsgd_x is None and "lsgd" in lname:
                lsgd_x = x_end
                lsgd_color = color
            if ours_x is None and ("ours" in lname or "our" in lname):
                ours_x = x_end
                ours_color = color
            if baseline_x is None and ("baseline" in lname or "ddp" in lname):
                baseline_x = x_end
                baseline_color = color

        # Segmented fills:
        # [start, ours_x] -> ours
        # [ours_x, lsgd_x] -> lsgd
        # [lsgd_x, baseline_x] -> baseline
        # Only apply segments that have valid boundaries.
        fill_alpha = 0.07
        if ours_x is not None and ours_color is not None:
            ax.axvspan(
                fill_start_x,
                ours_x,
                color=ours_color,
                alpha=fill_alpha,
                lw=0,
                zorder=0,
            )

        if (
            ours_x is not None
            and lsgd_x is not None
            and lsgd_color is not None
            and lsgd_x > ours_x
        ):
            ax.axvspan(
                ours_x,
                lsgd_x,
                color=lsgd_color,
                alpha=fill_alpha,
                lw=0,
                zorder=0,
            )

        if (
            lsgd_x is not None
            and baseline_x is not None
            and baseline_color is not None
            and baseline_x > lsgd_x
        ):
            ax.axvspan(
                lsgd_x,
                baseline_x,
                color=baseline_color,
                alpha=fill_alpha,
                lw=0,
                zorder=0,
            )

        # Place labels near their own curve end y (with small nudges to avoid overlap).
        y_positions: list[float] = []
        min_dy = 0.05 * y_span

        for x_end, y_end, name, color in end_points:
            lname = name.lower()

            # Vertical marker at the end step/time.
            ax.vlines(
                x_end,
                ymin,
                ymax,
                colors=color,
                linewidth=2.0,
                alpha=0.95,
                zorder=4,
            )

            # End dot on the curve.
            ax.scatter(
                [x_end],
                [y_end],
                s=55,
                zorder=6,
                color=color,
                edgecolor="white",
                linewidth=1.0,
            )

            # Label x placement: LSGD to the right, others to the left
            if "lsgd" in lname:
                x_txt = x_end + 0.012 * x_span
                ha = "left"
            else:
                x_txt = x_end - 0.012 * x_span
                ha = "right"

            y_txt = float(y_end)
            # Special: Baseline DDP with 1F1B 和 Ours method label抬高到曲线上方
            is_baseline = x_mode == "time" and name.strip().lower().startswith("baseline ddp with 1f1b")
            is_ours = x_mode == "time" and name.strip().lower().startswith("ours method")
            if is_baseline or is_ours:
                y_txt = min(ymax - 0.02 * y_span, y_end + 0.12 * y_span)
                # 禁止nudge往下推，只允许往上推
                for yp in y_positions:
                    if y_txt - yp < 0.08 * y_span:
                        y_txt = yp + 0.08 * y_span
            else:
                y_txt = min(max(y_txt, ymin + 0.08 * y_span), ymax - 0.04 * y_span)
                for yp in y_positions:
                    if abs(yp - y_txt) < min_dy:
                        y_txt = yp - min_dy
            y_positions.append(y_txt)

            # Wrap label if too long (e.g., >28 chars)
            label = f"{name}  ({x_end:.1f} min)" if x_mode == "time" else name
            if len(label) > 28:
                # Try to break at the first parenthesis or after 22 chars
                # if '(' in label:
                #     idx = label.index('(')
                #     label = label[:idx].rstrip() + '\n' + label[idx:]
                # else:
                label = label[:22] + '\n' + label[22:]
            txt_artist = ax.text(
                x_txt,
                y_txt,
                label,
                va="center",
                ha=ha,
                fontsize=19,
                fontweight="bold",
                color=color,
                zorder=7,
            )

            try:
                import matplotlib.patheffects as pe

                txt_artist.set_path_effects(
                    [
                        pe.withStroke(linewidth=3.5, foreground="white", alpha=0.95),
                        pe.Normal(),
                    ]
                )
            except Exception:
                pass

    ax.set_xlabel(xlabel, fontfamily="serif", fontsize=28, fontweight="bold")
    ax.set_ylabel("Training Loss", fontfamily="serif", fontsize=28, fontweight="bold")
    ax.set_title("", fontfamily="serif", fontsize=34, fontweight="bold")

    # Force tick labels to use the serif font as well (some seaborn styles override).
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily("serif")
        tick.set_fontsize(24)

    # Use legend only when not annotating ends (annotations already act like a legend)
    if not annotate_end:
        leg = ax.legend(loc="best", frameon=True, fontsize=22)
        for t in leg.get_texts():
            t.set_fontfamily("serif")
            t.set_fontsize(22)

    # Beautify
    ax.grid(True, alpha=0.25)
    for spine in ax.spines.values():
        spine.set_alpha(0.7)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return save_path


def main():
    json_dir = os.path.join(os.path.dirname(__file__), "5e-4")
    paths = {
        "Baseline DDP with 1F1B": os.path.join(json_dir, "run-4nodes_ddp_5e-4_tb_scalars-tag-Loss_train.json"),
        "LSGD (4 local steps) with 1F1B": os.path.join(json_dir, "run-4nodes_lsgd_5e-4_4_tb_scalars-tag-Loss_train.json"),
        "Ours method": os.path.join(json_dir, "run-4nodes_True_5e-4_16_tb_scalars-tag-Loss_train.json"),
    }

    series = [
        _load_series(p, name=name)
        for name, p in paths.items()
    ]

    out1 = plot_series(
        series,
        x_mode="steps",
        crop_common_steps=True,
        smooth_window=11,
        show_points=False,
        save_path="json_curves_by_steps.png",
        title="Comparison by Steps (common range, smoothed)",
    )
    out2 = plot_series(
        series,
        x_mode="time",
        crop_common_steps=True,
        smooth_window=11,
        show_points=False,
        save_path="json_curves_by_time.png",
        title="Comparison by Time (common steps, smoothed)",
        annotate_end=True,
    )

    print(f"✓ Saved: {out1}")
    print(f"✓ Saved: {out2}")
    
def main_ablation():
    json_dir = os.path.join(os.path.dirname(__file__), "5e-4")
    paths = {
        "without error feedback & gradient scaling": os.path.join(json_dir, "4nodes_True_5e-4_with_nothing_only_comm_tb_scalars.json"),
        "without error feedback": os.path.join(json_dir, "4nodes_True_5e-4_without_error_feedback_tb_scalars.json"),
        "without gradient scaling": os.path.join(json_dir, "4nodes_True_5e-4_without_gradient_scale_tb_scalars.json"),
        "ours method": os.path.join(json_dir, "run-4nodes_True_5e-4_16_tb_scalars-tag-Loss_train.json"),
    }

    series = [
        _load_series(p, name=name)
        for name, p in paths.items()
    ]

    out1 = plot_series(
        series,
        x_mode="steps",
        crop_common_steps=True,
        smooth_window=11,
        show_points=False,
        save_path="json_curves_by_steps_ablation.png",
        title="",
    )
    # out2 = plot_series(
    #     series,
    #     x_mode="time",
    #     crop_common_steps=True,
    #     smooth_window=11,
    #     show_points=False,
    #     save_path="json_curves_by_time.png",
    #     title="Comparison by Time (common steps, smoothed)",
    #     annotate_end=True,
    # )

    print(f"✓ Saved: {out1}")
    # print(f"✓ Saved: {out2}")


if __name__ == "__main__":
    main()
    # main_ablation()
