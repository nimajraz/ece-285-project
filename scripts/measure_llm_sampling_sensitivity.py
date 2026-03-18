#!/usr/bin/env python3
"""
Measure sampling sensitivity for LLM+Weather-Aware-Attention using existing checkpoints.

Runs generation for different (temperature, top_p) settings and reports:
  - MMD
  - ACF error
  - profile RMSE
  - Wasserstein
  - coverage, variance_ratio (if available in evaluate_all)

It does NOT retrain models (fast compared to rank sweeps).

Outputs:
  - results/llm_sampling_sensitivity.json
  - prints a LaTeX table to stdout

Example:
  python3 scripts/measure_llm_sampling_sensitivity.py --n-samples 200 --temps 0.8,1.0,1.2 --top-p 0.9
  python3 scripts/measure_llm_sampling_sensitivity.py --synthetic --n-samples 200 --temps 0.8,1.0,1.2
"""

import os
import sys
import json
import argparse
from typing import List

import numpy as np
import torch


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
sys.path.insert(0, SRC_DIR)

from config import (
    DATA_DIR,
    RESULTS_DIR,
    CHECKPOINTS_DIR,
    NUM_BINS,
    NUM_GENERATE,
    ABLATION_MODES,
    HOLDOUT_ISO,
    TEMPERATURE,
    TOP_P,
)
from tokenizer import LoadTokenizer
from llm_model import LoadLLM
from metrics import evaluate_all
from train import generate_llm_samples, set_seed
from data_processing import prepare_data


def _parse_list_csv(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="LLM sampling sensitivity sweep (no training).")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data instead of PSML real CSVs.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=200, help="Number of test samples to evaluate.")
    parser.add_argument("--temps", type=str, default=None, help="Comma-separated temperatures, e.g. 0.8,1.0,1.2")
    parser.add_argument("--top-p", type=float, default=TOP_P, help="Top-p for nucleus sampling.")
    parser.add_argument("--holdout-iso", type=str, default=HOLDOUT_ISO, help="(Real) holdout iso for split creation.")
    args = parser.parse_args()

    set_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    temps = _parse_list_csv(args.temps) if args.temps else [TEMPERATURE]

    device = torch.device("cpu")  # explicit for user request (CPU)
    if torch.cuda.is_available():
        # Still keep CPU for reproducibility; user asked CPU only.
        pass

    data_dir = args.data_dir or DATA_DIR
    use_real = (not args.synthetic) and (len(os.listdir(data_dir)) > 0)

    if use_real:
        print(f"Loading real PSML data from: {data_dir}")
        loaders, splits, norm_params, zone_id_map = prepare_data(data_dir=data_dir, batch_size=128, holdout_iso=args.holdout_iso)
    else:
        print("Generating synthetic PSML data...")
        sys.path.insert(0, PROJECT_DIR)
        from run_weather_attn_ablation import generate_synthetic_psml_data, create_dataloaders
        splits, norm_params = generate_synthetic_psml_data(n_days=3000)
        loaders = create_dataloaders(splits)

    tokenizer = LoadTokenizer(num_bins=NUM_BINS)
    test_data = splits["test"]

    n = min(int(args.n_samples), len(test_data["trajectories"]))
    real_eval = test_data["trajectories"][:n]
    cat_eval = test_data["cat_contexts"][:n]
    cont_eval = test_data["cont_contexts"][:n]
    print(f"Evaluating on n={n} samples (CPU).")

    llm_path = os.path.join(CHECKPOINTS_DIR, "llm_best.pt")
    if not os.path.isfile(llm_path):
        raise FileNotFoundError(f"Missing checkpoint: {llm_path}")

    print("Loading LLM+Weather-Aware Attention checkpoint...")
    llm_wa = LoadLLM(use_weather_attention=True)
    llm_wa.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    state = torch.load(llm_path, map_location=device, weights_only=True)
    llm_wa.load_state_dict(state, strict=True)
    llm_wa = llm_wa.to(device)

    results = {
        "n_samples": n,
        "device": "cpu",
        "top_p": float(args.top_p),
        "temps": temps,
        "models": ["LLM+WA"],
        "metrics": {},
    }

    for t in temps:
        print(f"\nGenerating with temperature={t} top_p={args.top_p} ...")
        gen = generate_llm_samples(
            llm_wa, tokenizer, cat_eval, cont_eval, device,
            temperature=float(t), top_p=float(args.top_p)
        )
        m = evaluate_all(real_eval, gen, cat_eval, cat_eval, verbose=False)
        # Keep a compact subset for tables
        results["metrics"][str(t)] = {k: float(v) for k, v in m.items()}
        print(f"  MMD={m.get('mmd', 0):.6f}  ACF error={m.get('acf_error', 0):.6f}")

    out_path = os.path.join(RESULTS_DIR, "llm_sampling_sensitivity.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Print LaTeX table (MMD and ACF error)
    keys = ["mmd", "acf_error", "profile_rmse", "wasserstein"]
    model_name = "LLM+WA"
    print("\n% Paste the following into neurips_2025.tex (e.g. tab:llm_sampling_sensitivity)")
    print("% Table: Sampling sensitivity (temperature) at fixed top_p")
    print("\\toprule")
    print("Metric & " + " & ".join([f"temp={t:g}" for t in temps]) + " \\\\")
    print("\\midrule")
    for k in keys:
        vals = [results["metrics"][str(t)].get(k, 0.0) for t in temps]
        best_idx = int(np.argmin(vals)) if k != "variance_ratio" else int(np.argmax(vals))
        parts = []
        for i, v in enumerate(vals):
            if i == best_idx and k in ("mmd", "acf_error", "profile_rmse", "wasserstein"):
                parts.append(f"\\\\textbf{{{v:.4f}}}")
            else:
                parts.append(f"{v:.4f}")
        print(f"{k} & " + " & ".join(parts) + " \\\\")
    print("\\bottomrule")


if __name__ == "__main__":
    main()

