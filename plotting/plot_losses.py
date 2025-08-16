#!/usr/bin/env python3
"""
Plot training loss vs steps for multiple runs with different noise multipliers.

Usage:
  python plot_losses_by_noise.py <data_dir> [-o OUTPUT] [--title TITLE]
                                 [--smooth {none,ma,strong}] [--smooth-window N]

Behavior updates:
- Legend label for baseline is exactly "baseline" (no value).
- For σ > 0.3, the script looks for a final epsilon value in the CSV and appends it
  to the legend label as "(ε=...)" if found.

Smoothing:
- none   : no smoothing
- ma     : simple moving average with window N (default auto)
- strong : rolling median (N) then moving average (2N+1)  [DEFAULT]
"""
import argparse
import glob
import json
import os
import re
from typing import Optional, Tuple, List

import matplotlib
matplotlib.use("Agg")  # headless PDF export
import matplotlib.pyplot as plt
import pandas as pd

# ---------- Larger text for papers ----------
plt.rcParams.update({
    "axes.titlesize": 18,
    "axes.labelsize": 17,
    "legend.fontsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "figure.dpi": 150
})


def find_xy(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Return (x_steps, y_loss) from a CSV dataframe with flexible column names."""
    step_candidates = ["step", "Step", "global_step", "gstep", "train_step", "iteration", "iter", "batch"]
    loss_candidates = ["loss", "Loss", "train_loss", "train/loss", "objective", "objective_loss"]

    step_col = next((c for c in step_candidates if c in df.columns), None)
    loss_col = next((c for c in loss_candidates if c in df.columns), None)

    if step_col is None:
        x = pd.Series(range(1, len(df) + 1), name="step")
    else:
        x = df[step_col]

    if loss_col is None:
        loss_cols = [c for c in df.columns if "loss" in c.lower()]
        if loss_cols:
            y = df[loss_cols[0]]
        else:
            raise ValueError(f"Could not find a loss column in columns: {list(df.columns)}")
    else:
        y = df[loss_col]

    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    mask = x.notna() & y.notna()
    return x[mask].reset_index(drop=True), y[mask].reset_index(drop=True)


def parse_noise_from_name(path: str) -> Optional[float]:
    """Parse the trailing decimal number before '.csv' as the noise multiplier."""
    fname = os.path.basename(path)
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)\.csv$', fname)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def maybe_read_baseline(data_dir: str) -> Optional[Tuple[float, Optional[int]]]:
    """Return (baseline_avg_loss, num_batches?) if any *.json has that key."""
    for jp in glob.glob(os.path.join(data_dir, "*.json")):
        try:
            with open(jp, "r") as f:
                obj = json.load(f)
            if isinstance(obj, dict) and "baseline_avg_loss" in obj:
                val = float(obj["baseline_avg_loss"])
                num_batches = obj.get("num_batches")
                if num_batches is not None:
                    try:
                        num_batches = int(num_batches)
                    except Exception:
                        num_batches = None
                return val, num_batches
        except Exception:
            continue
    return None


def make_odd(n: int) -> int:
    return int(n) if int(n) % 2 == 1 else int(n) + 1


def choose_window(length: int, explicit: Optional[int]) -> int:
    if explicit is not None and explicit > 1:
        return make_odd(explicit)
    # auto window: ~1% of series, min 5, max 201
    auto = max(5, round(0.01 * length))
    auto = min(auto, 201)
    return make_odd(auto)


def smooth_series(y: pd.Series, mode: str, window_n: Optional[int]) -> pd.Series:
    if mode == "none":
        return y
    n = choose_window(len(y), window_n)

    if mode == "ma":
        return y.rolling(window=n, min_periods=max(2, n // 3), center=True).mean().bfill().ffill()

    if mode == "strong":
        med = y.rolling(window=n, min_periods=max(2, n // 3), center=True).median()
        # second pass: MA with a wider window but not absurdly large on short series
        wide = min(2 * n + 1, max(len(y) // 5 * 2 + 1, n))
        sm = med.rolling(window=wide, center=True, min_periods=max(2, n // 3)).mean()
        return sm.bfill().ffill()

    raise ValueError(f"Unknown smoothing mode: {mode}")


def find_final_epsilon(df: pd.DataFrame) -> Optional[float]:
    """
    Try to find a final epsilon value from the CSV.
    Looks for common epsilon column names; falls back to any column containing 'eps' or 'epsilon'.
    Returns the last non-NaN numeric value if found.
    """
    # Common explicit names first
    candidates = [
        "epsilon", "eps", "privacy_epsilon", "epsilon_rdp", "rdp_epsilon",
        "final_epsilon", "epsilon_final"
    ]
    for c in candidates:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(vals):
                return float(vals.iloc[-1])

    # Fallback: any column containing these substrings
    regex_hits = [c for c in df.columns if re.search(r'eps|epsilon', c, flags=re.IGNORECASE)]
    for c in regex_hits:
        vals = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(vals):
            return float(vals.iloc[-1])

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", help="Directory containing CSV runs and optional baseline JSON")
    ap.add_argument("-o", "--output", default=None, help="Output PDF path (default: <data_dir>/loss_vs_steps_by_noise.pdf)")
    ap.add_argument("--title", default=None, help="Optional plot title (default: data_dir name)")
    ap.add_argument("--smooth", choices=["none", "ma", "strong"], default="strong",
                    help="Smoothing mode (default: strong)")
    ap.add_argument("--smooth-window", type=int, default=None,
                    help="Base window N for smoothing (odd). If omitted, auto (≈1%% of series).")
    args = ap.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_dir):
        raise SystemExit(f"Not a directory: {data_dir}")

    csv_paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    # curves: (sigma, x_series, y_series, final_eps_or_None)
    curves: List[Tuple[float, pd.Series, pd.Series, Optional[float]]] = []

    for cp in csv_paths:
        sigma = parse_noise_from_name(cp)
        if sigma is None:
            continue
        try:
            df = pd.read_csv(cp)
        except Exception as e:
            print(f"[warn] Failed to read {cp}: {e}")
            continue
        try:
            x, y = find_xy(df)
        except Exception as e:
            print(f"[warn] Skipping {cp}: {e}")
            continue

        # Find final epsilon (if any)
        eps_final = find_final_epsilon(df)

        # Apply smoothing and keep step indexing simple (1..N) for visual clarity
        y_sm = smooth_series(y, args.smooth, args.smooth_window)
        x_sm = pd.Series(range(1, len(y_sm) + 1), name="step")
        curves.append((sigma, x_sm, y_sm, eps_final))

    if not curves:
        raise SystemExit("No usable CSV files with trailing noise multipliers found. "
                         "Make sure filenames end with e.g. *_0.1.csv")

    # Sort legend by sigma
    curves.sort(key=lambda t: t[0])

    baseline = maybe_read_baseline(data_dir)  # (avg_loss, num_batches)
    baseline_loss = baseline[0] if baseline else None
    baseline_len = baseline[1] if baseline and baseline[1] is not None else None

    plt.figure(figsize=(9.5, 5.5))  # slightly larger canvas

    max_x = 0
    for sigma, x_series, y_series, eps_final in curves:
        if len(x_series):
            max_x = max(max_x, int(x_series.max()))
        # Build legend label
        label = f"σ={sigma:g}"
        if sigma > 0.3 and eps_final is not None:
            label += f" (ε={eps_final:.2f})"
        plt.plot(x_series, y_series, linewidth=2.0, label=label)

    if baseline_loss is not None:
        x_end = baseline_len if (baseline_len and baseline_len > 0) else max_x if max_x > 0 else 1
        # Legend label is exactly "baseline" (no numeric value)
        plt.hlines(baseline_loss, xmin=1, xmax=x_end, linestyles="dashed",
                   linewidth=1.6, label="baseline")

    plt.xlabel("Training steps")
    ylabel = "Loss" if args.smooth == "none" else "Loss (smoothed)"
    plt.ylabel(ylabel)
    title = args.title if args.title else os.path.basename(data_dir.rstrip(os.sep)) or data_dir
    plt.title(f"Loss vs Steps by Noise Multiplier — {title}")
    plt.legend()
    plt.grid(True, linewidth=0.4, alpha=0.6)

    out_pdf = args.output if args.output else os.path.join(data_dir, "loss_vs_steps_by_noise.pdf")
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf")
    print(f"[ok] Wrote {out_pdf}  (smoothing={args.smooth}, window={args.smooth_window or 'auto'})")


if __name__ == "__main__":
    main()
