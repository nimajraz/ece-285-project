#!/usr/bin/env python3
"""
Measure wall-clock time to generate N samples for each model (LLM+WA, GAN, DDPM).
Saves results to results/generation_time.json and prints a table.

Run from project root:
  python3 scripts/measure_generation_time.py
  python3 scripts/measure_generation_time.py --n-samples 500
  python3 scripts/measure_generation_time.py --synthetic
"""
import os
import sys
import json
import argparse
import time
import torch
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
sys.path.insert(0, SRC_DIR)

from config import (
    DATA_DIR, RESULTS_DIR, CHECKPOINTS_DIR,
    discover_data_files, NUM_BINS, ABLATION_MODES,
)
from tokenizer import LoadTokenizer
from llm_model import LoadLLM
from gan_model import ConditionalGAN
from diffusion_model import ConditionalDDPM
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
    parser = argparse.ArgumentParser(description="Measure generation time per model.")
    parser.add_argument("--n-samples", type=int, default=1000, help="Number of samples to generate.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for context.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--runs", type=int, default=2, help="Number of timing runs; use median.")
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    n_samples = args.n_samples
    data_dir = args.data_dir or DATA_DIR
    use_real = not args.synthetic and len(discover_data_files(data_dir)) > 0

    if use_real:
        print("Loading real PSML data...")
        loaders, splits, norm_params, _ = prepare_data(data_dir=data_dir, batch_size=128)
    else:
        print("Generating synthetic data...")
        sys.path.insert(0, PROJECT_DIR)
        from run_weather_attn_ablation import generate_synthetic_psml_data
        splits, _ = generate_synthetic_psml_data(n_days=2000)
        loaders = create_dataloaders(splits)

    test_data = splits["test"]
    n = min(n_samples, len(test_data["trajectories"]))
    cat_eval = test_data["cat_contexts"][:n]
    cont_eval = test_data["cont_contexts"][:n]
    print(f"Context: {n} samples (device={device})")

    ckpt_dir = CHECKPOINTS_DIR
    for name, f in [("llm_best.pt", "LLM+WA"), ("gan_final.pt", "GAN"), ("ddpm_best.pt", "DDPM")]:
        if not os.path.isfile(os.path.join(ckpt_dir, name)):
            print(f"ERROR: Missing {ckpt_dir}/{name}")
            sys.exit(1)

    print("Loading models...")
    llm_wa = LoadLLM(use_weather_attention=True)
    llm_wa.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    llm_wa.load_state_dict(torch.load(os.path.join(ckpt_dir, "llm_best.pt"), map_location=device, weights_only=True))
    llm_wa = llm_wa.to(device)

    gan = ConditionalGAN()
    gan.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    gan.load_state_dict(torch.load(os.path.join(ckpt_dir, "gan_final.pt"), map_location=device, weights_only=True))
    gan = gan.to(device)

    ddpm = ConditionalDDPM()
    ddpm.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    ddpm.load_state_dict(torch.load(os.path.join(ckpt_dir, "ddpm_best.pt"), map_location=device, weights_only=True))
    ddpm = ddpm.to(device)

    tokenizer = LoadTokenizer(num_bins=NUM_BINS)

    results = {}
    runs = max(1, args.runs)

    # LLM+WA
    times = []
    for r in range(runs):
        t0 = time.perf_counter()
        _ = generate_llm_samples(llm_wa, tokenizer, cat_eval, cont_eval, device)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
    results["llm_weather_attn"] = {
        "time_sec": float(np.median(times)),
        "time_sec_std": float(np.std(times)) if len(times) > 1 else 0.0,
        "n_samples": n,
    }

    # GAN
    times = []
    for r in range(runs):
        t0 = time.perf_counter()
        _ = generate_gan_samples(gan, cat_eval, cont_eval, device)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
    results["gan"] = {
        "time_sec": float(np.median(times)),
        "time_sec_std": float(np.std(times)) if len(times) > 1 else 0.0,
        "n_samples": n,
    }

    # DDPM
    times = []
    for r in range(runs):
        t0 = time.perf_counter()
        _ = generate_ddpm_samples(ddpm, cat_eval, cont_eval, device)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
    results["ddpm"] = {
        "time_sec": float(np.median(times)),
        "time_sec_std": float(np.std(times)) if len(times) > 1 else 0.0,
        "n_samples": n,
    }

    # Relative to GAN (fastest)
    gan_time = results["gan"]["time_sec"]
    for k in results:
        results[k]["relative_to_gan"] = results[k]["time_sec"] / gan_time if gan_time > 0 else 0

    out_path = os.path.join(RESULTS_DIR, "generation_time.json")
    with open(out_path, "w") as f:
        json.dump({"n_samples": n, "device": str(device), "models": results}, f, indent=2)
    print(f"\nSaved: {out_path}")

    print("\n--- Generation time ---")
    print(f"{'Model':<18} {'Time (s)':>10} {'Time/1k':>10} {'Relative to GAN':>16}")
    print("-" * 58)
    for name, key in [("LLM+WA", "llm_weather_attn"), ("GAN", "gan"), ("DDPM", "ddpm")]:
        d = results[key]
        t = d["time_sec"]
        t1k = t / n * 1000 if n else 0
        rel = d["relative_to_gan"]
        print(f"{name:<18} {t:>10.2f} {t1k:>10.2f} {rel:>16.2f}x")
    print(f"\n(n={n} samples, {runs} run(s), median time)")

if __name__ == "__main__":
    main()
