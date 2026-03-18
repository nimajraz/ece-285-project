#!/usr/bin/env python3
"""
Plot REAL PSML data (no models) and save figures to results/.

Usage:
  python3 scripts/plot_real_data.py
  python3 scripts/plot_real_data.py --data-dir /path/to/data
"""
import os
import sys
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
sys.path.insert(0, SRC_DIR)

from config import DATA_DIR, RESULTS_DIR, HOLDOUT_ISO
from data_processing import prepare_data, denormalize_data
from config import discover_data_files
from metrics import compute_autocorrelation


def _sample_rows(arr, n, seed=42):
    rng = np.random.default_rng(seed)
    n = min(n, len(arr))
    idx = rng.choice(len(arr), n, replace=False)
    return idx


def plot_real_summary(real_norm, norm_params, out_dir):
    """
    real_norm: (N, 24) normalized trajectories in [0,1]
    """
    os.makedirs(out_dir, exist_ok=True)
    hours = np.arange(24)

    # Mean profile (normalized)
    fig, ax = plt.subplots(figsize=(9, 5))
    mean = real_norm.mean(axis=0)
    std = real_norm.std(axis=0)
    ax.plot(hours, mean, color="#2166ac", linewidth=2.5, label="Real (normalized)")
    ax.fill_between(hours, mean - std, mean + std, alpha=0.12, color="#2166ac")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Normalized Load")
    ax.set_title("Real PSML: Mean Daily Profile (±1σ)")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 24, 3))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "real_mean_profile.png"), dpi=150)
    plt.close()

    # Histogram (normalized)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(real_norm.flatten(), bins=60, density=True, alpha=0.8, color="#2166ac")
    ax.set_xlabel("Normalized Load")
    ax.set_ylabel("Density")
    ax.set_title("Real PSML: Marginal Distribution (normalized)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "real_distribution.png"), dpi=150)
    plt.close()

    # ACF (normalized)
    fig, ax = plt.subplots(figsize=(8, 5))
    max_lag = 12
    lags = np.arange(max_lag)
    acf = compute_autocorrelation(real_norm, max_lag=max_lag)
    ax.plot(lags, acf, color="#2166ac", marker="o", markersize=4)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Real PSML: Autocorrelation (normalized)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "real_autocorrelation.png"), dpi=150)
    plt.close()

    # A few random sample trajectories (normalized + kW)
    idx = _sample_rows(real_norm, n=24, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for i in idx[:12]:
        axes[0].plot(hours, real_norm[i], alpha=0.7, linewidth=1.2)
    axes[0].set_title("Random real days (normalized)")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Normalized Load")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(range(0, 24, 6))

    real_kw = denormalize_data(real_norm[idx], norm_params["x_min"], norm_params["x_max"])
    for j in range(min(12, len(real_kw))):
        axes[1].plot(hours, real_kw[j], alpha=0.7, linewidth=1.2)
    axes[1].set_title("Random real days (kW)")
    axes[1].set_xlabel("Hour")
    axes[1].set_ylabel("Load (kW)")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(range(0, 24, 6))

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "real_sample_days.png"), dpi=150)
    plt.close()


def plot_real_by_season(test_traj, test_cat, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    hours = np.arange(24)
    season_names = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for s_val, s_name, pos in [(1, "Winter", (0, 0)), (2, "Spring", (0, 1)), (3, "Summer", (1, 0)), (4, "Fall", (1, 1))]:
        ax = axes[pos[0]][pos[1]]
        mask = test_cat[:, 1] == s_val
        if mask.sum() < 10:
            ax.set_title(f"{s_name} (insufficient data)")
            continue
        d = test_traj[mask]
        mean = d.mean(axis=0)
        std = d.std(axis=0)
        ax.plot(hours, mean, color="#2166ac", linewidth=2.5)
        ax.fill_between(hours, mean - std, mean + std, alpha=0.12, color="#2166ac")
        ax.set_title(s_name, fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 23)
        if pos[0] == 1:
            ax.set_xlabel("Hour of Day", fontsize=11)
        if pos[1] == 0:
            ax.set_ylabel("Normalized Load", fontsize=11)
    fig.suptitle("Real PSML: Per-season mean profile (±1σ)", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "real_per_season_profiles.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot real PSML data summary figures.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing PSML zone CSV files.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "holdout"],
                        help="Which split to plot (default: test).")
    parser.add_argument("--max-zones", type=int, default=6,
                        help="Limit number of zone CSVs to load (speed). Use 0 for all zones.")
    args = parser.parse_args()

    data_dir = args.data_dir or DATA_DIR
    print(f"Loading PSML from: {data_dir}", flush=True)

    data_files = discover_data_files(data_dir)
    if not data_files:
        raise SystemExit(f"No zone CSV files found in {data_dir}. Run: python3 download_data.py")

    if args.max_zones and args.max_zones > 0:
        data_files = data_files[:args.max_zones]
        print(f"Using first {len(data_files)} zone files for a quick plot.", flush=True)
    else:
        print(f"Using all {len(data_files)} zone files.", flush=True)

    print("Preparing data (this can take a few minutes)...", flush=True)
    loaders, splits, norm_params, _ = prepare_data(
        data_dir=data_dir,
        data_files=data_files,
        batch_size=128,
        holdout_iso=HOLDOUT_ISO,
    )

    if args.split not in splits:
        raise SystemExit(f"Split '{args.split}' not found. Available: {list(splits.keys())}")

    traj = splits[args.split]["trajectories"]
    cat = splits[args.split]["cat_contexts"]

    out_dir = RESULTS_DIR
    print(f"Saving figures to: {out_dir}", flush=True)
    plot_real_summary(traj, norm_params, out_dir)
    plot_real_by_season(traj, cat, out_dir)
    print("Done. Created: real_mean_profile.png, real_distribution.png, real_autocorrelation.png, real_sample_days.png, real_per_season_profiles.png")


if __name__ == "__main__":
    main()

