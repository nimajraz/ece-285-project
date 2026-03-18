#!/usr/bin/env python3
"""
Generate 4-model figures from existing checkpoints:
  - results/autocorrelation_4models.png
  - results/distribution_4models.png   (marginal distribution)
  - results/variance_4models.png       (hourly std across samples)
  - results/daily_profile_4models.png  (mean ± std daily profile)

Uses Real + LLM+WA + DDPM + GAN (no LLM base; only llm_best.pt is saved).
Run from project root:
  python3 scripts/plot_autocorrelation_4models.py
  python3 scripts/plot_autocorrelation_4models.py --synthetic
"""
import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
sys.path.insert(0, SRC_DIR)

from config import (
    DATA_DIR, RESULTS_DIR, CHECKPOINTS_DIR,
    discover_data_files, NUM_GENERATE, NUM_BINS, ABLATION_MODES,
)
from tokenizer import LoadTokenizer
from llm_model import LoadLLM
from gan_model import ConditionalGAN
from diffusion_model import ConditionalDDPM
from metrics import compute_autocorrelation
from train import generate_llm_samples, generate_gan_samples, generate_ddpm_samples, set_seed
from data_processing import LoadTrajectoryDataset, prepare_data


def create_dataloaders(splits, batch_size=128):
    from torch.utils.data import DataLoader
    loaders = {}
    for name, data in splits.items():
        dataset = LoadTrajectoryDataset(
            data["trajectories"], data["cat_contexts"], data["cont_contexts"]
        )
        loaders[name] = DataLoader(
            dataset, batch_size=batch_size,
            shuffle=(name == "train"), num_workers=0
        )
    return loaders


def main():
    parser = argparse.ArgumentParser(description="Plot ACF (Real + 3 models) from checkpoints.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--synthetic-days", type=int, default=2000)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Data
    data_dir = args.data_dir or DATA_DIR
    use_real = not args.synthetic and len(discover_data_files(data_dir)) > 0

    if use_real:
        print("Loading real PSML data...")
        loaders, splits, norm_params, _ = prepare_data(data_dir=data_dir, batch_size=128)
    else:
        print("Generating synthetic data...")
        sys.path.insert(0, PROJECT_DIR)
        from run_weather_attn_ablation import generate_synthetic_psml_data
        splits, _ = generate_synthetic_psml_data(n_days=args.synthetic_days)
        loaders = create_dataloaders(splits)

    tokenizer = LoadTokenizer(num_bins=NUM_BINS)
    test_data = splits["test"]
    n_gen = min(NUM_GENERATE, len(test_data["trajectories"]))
    real_eval = test_data["trajectories"][:n_gen]
    cat_eval = test_data["cat_contexts"][:n_gen]
    cont_eval = test_data["cont_contexts"][:n_gen]
    print(f"Evaluation set: {n_gen} samples")

    # Load models from checkpoints
    ckpt_dir = CHECKPOINTS_DIR
    if not os.path.isdir(ckpt_dir):
        print(f"ERROR: Checkpoints dir not found: {ckpt_dir}")
        sys.exit(1)

    llm_path = os.path.join(ckpt_dir, "llm_best.pt")
    gan_path = os.path.join(ckpt_dir, "gan_final.pt")
    ddpm_path = os.path.join(ckpt_dir, "ddpm_best.pt")
    for p, name in [(llm_path, "LLM"), (gan_path, "GAN"), (ddpm_path, "DDPM")]:
        if not os.path.isfile(p):
            print(f"ERROR: Missing checkpoint: {p}")
            sys.exit(1)

    print("Loading LLM+WA...")
    llm_wa = LoadLLM(use_weather_attention=True)
    llm_wa.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    llm_wa.load_state_dict(torch.load(llm_path, map_location=device, weights_only=True))
    llm_wa = llm_wa.to(device)

    print("Loading GAN...")
    gan = ConditionalGAN()
    gan.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    gan.load_state_dict(torch.load(gan_path, map_location=device, weights_only=True))
    gan = gan.to(device)

    print("Loading DDPM...")
    ddpm = ConditionalDDPM()
    ddpm.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    ddpm.load_state_dict(torch.load(ddpm_path, map_location=device, weights_only=True))
    ddpm = ddpm.to(device)

    print("Generating samples...")
    gen_wa = generate_llm_samples(llm_wa, tokenizer, cat_eval, cont_eval, device)
    gen_gan = generate_gan_samples(gan, cat_eval, cont_eval, device)
    gen_ddpm = generate_ddpm_samples(ddpm, cat_eval, cont_eval, device)

    # Plot ACF: Real + LLM+WA + DDPM + GAN (4 curves; no LLM base)
    fig, ax = plt.subplots(figsize=(8, 5))
    max_lag = 12
    lags = np.arange(max_lag)
    for data, label, color, marker in [
        (real_eval, "Real", "#2166ac", "o"),
        (gen_wa, "LLM+WA", "#d6604d", "s"),
        (gen_ddpm, "DDPM", "#9467bd", "D"),
        (gen_gan, "GAN", "#4daf4a", "v"),
    ]:
        acf = compute_autocorrelation(data, max_lag=max_lag)
        ax.plot(lags, acf, color=color, marker=marker, markersize=5, label=label, linewidth=1.5)
    ax.set_xlabel("Lag (hours)", fontsize=11)
    ax.set_ylabel("Autocorrelation", fontsize=11)
    ax.set_title("Autocorrelation: Real vs Generated (lower ACF error = curves closer to Real)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(lags)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "autocorrelation_4models.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

    # Same color/marker scheme for all 4-model figures
    series = [
        (real_eval, "Real", "#2166ac"),
        (gen_wa, "LLM+WA", "#d6604d"),
        (gen_ddpm, "DDPM", "#9467bd"),
        (gen_gan, "GAN", "#4daf4a"),
    ]

    # === Distribution (marginal): histograms ===
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 51)
    for data, label, color in series:
        ax.hist(data.flatten(), bins=bins, density=True, alpha=0.4, label=label, color=color)
    ax.set_xlabel("Normalized Load", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Marginal Distribution: Real vs Generated", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "distribution_4models.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

    # === Variance by hour: std across samples at each hour ===
    hours = np.arange(24)
    fig, ax = plt.subplots(figsize=(8, 5))
    for data, label, color in series:
        std_h = data.std(axis=0)
        ax.plot(hours, std_h, color=color, label=label, linewidth=2)
    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("Standard Deviation (across samples)", fontsize=11)
    ax.set_title("Hourly Variance: Real vs Generated (spread at each hour)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 23)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "variance_4models.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

    # === Daily profile: mean ± std by hour (Real + 3 models) ===
    fig, ax = plt.subplots(figsize=(10, 6))
    for data, label, color, ls in [
        (real_eval, "Real", "#2166ac", "-"),
        (gen_wa, "LLM+WA", "#d6604d", "--"),
        (gen_ddpm, "DDPM", "#9467bd", "-."),
        (gen_gan, "GAN", "#4daf4a", (0, (3, 1, 1, 1))),
    ]:
        mean = data.mean(axis=0)
        std = data.std(axis=0)
        ax.plot(hours, mean, color=color, linestyle=ls, linewidth=2, label=label)
        ax.fill_between(hours, mean - std, mean + std, alpha=0.1, color=color)
    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("Normalized Load", fontsize=11)
    ax.set_title("Average Daily Load Profile: Real vs Generated", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 23)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "daily_profile_4models.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
