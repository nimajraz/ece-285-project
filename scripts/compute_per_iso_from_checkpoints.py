#!/usr/bin/env python3
"""
Compute per-ISO metrics (MMD + ACF error) for the 4 models using existing checkpoints.

This avoids running the full ablation training.

Outputs:
  - Updates `results/weather_attn_ablation.json` by adding/updating the key `per_iso`
    so `scripts/fill_per_iso_table.py` and the notebook can use the results.

Run:
  python3 scripts/compute_per_iso_from_checkpoints.py
  python3 scripts/compute_per_iso_from_checkpoints.py --data-dir /path/to/data --n-max 2000
"""
import os
import json
import argparse

import numpy as np
import torch


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
import sys
sys.path.insert(0, SRC_DIR)

from config import (
    DATA_DIR,
    RESULTS_DIR,
    CHECKPOINTS_DIR,
    NUM_BINS,
    NUM_GENERATE,
    ABLATION_MODES,
    HOLDOUT_ISO,
)
from tokenizer import LoadTokenizer
from llm_model import LoadLLM
from gan_model import ConditionalGAN
from diffusion_model import ConditionalDDPM
from metrics import evaluate_all
from train import (
    generate_llm_samples,
    generate_gan_samples,
    generate_ddpm_samples,
    set_seed,
)
from data_processing import prepare_data


def _load_weather_attn_json():
    path = os.path.join(RESULTS_DIR, "weather_attn_ablation.json")
    if not os.path.exists(path):
        return path, {}
    with open(path, "r") as f:
        return path, json.load(f)


def _save_weather_attn_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Compute per-ISO metrics from checkpoints.")
    parser.add_argument("--data-dir", type=str, default=None, help="PSML data directory.")
    parser.add_argument("--n-max", type=int, default=NUM_GENERATE, help="Max samples from test set.")
    parser.add_argument("--min-samples", type=int, default=25, help="Min samples per ISO to report.")
    parser.add_argument("--holdout-iso", type=str, default=HOLDOUT_ISO, help="Hold out ISO for splits.")
    args = parser.parse_args()

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    data_dir = args.data_dir or DATA_DIR
    print(f"Preparing data from: {data_dir}")
    loaders, splits, norm_params, zone_id_map = prepare_data(
        data_dir=data_dir,
        batch_size=128,
        holdout_iso=args.holdout_iso,
    )

    test_data = splits["test"]
    n = min(int(args.n_max), len(test_data["trajectories"]))
    real_eval = test_data["trajectories"][:n]
    cat_eval = test_data["cat_contexts"][:n]
    zone_names = test_data["zone_names"][:n]
    cont_eval = test_data["cont_contexts"][:n]

    tokenizer = LoadTokenizer(num_bins=NUM_BINS)

    # ---- Load checkpoints ----
    llm_path = os.path.join(CHECKPOINTS_DIR, "llm_best.pt")
    gan_path = os.path.join(CHECKPOINTS_DIR, "gan_final.pt")
    ddpm_path = os.path.join(CHECKPOINTS_DIR, "ddpm_best.pt")

    for p in [llm_path, gan_path, ddpm_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing checkpoint: {p}")

    print("Loading checkpoints...")

    # LLM+WA (strict load)
    llm_wa = LoadLLM(use_weather_attention=True)
    llm_wa.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    llm_state = torch.load(llm_path, map_location=device, weights_only=True)
    llm_wa.load_state_dict(llm_state, strict=True)
    llm_wa = llm_wa.to(device)

    # LLM base (no weather-aware attention). Load with strict=False because the checkpoint
    # includes weather-attn bias params that don't exist in the base model.
    llm_base = LoadLLM(use_weather_attention=False)
    llm_base.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    missing, unexpected = llm_base.load_state_dict(llm_state, strict=False)
    llm_base = llm_base.to(device)
    print(f"LLM base load_state_dict strict=False: missing={len(missing)}, unexpected={len(unexpected)}")

    # GAN
    gan = ConditionalGAN()
    gan.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    gan.load_state_dict(torch.load(gan_path, map_location=device, weights_only=True), strict=True)
    gan = gan.to(device)

    # DDPM
    ddpm = ConditionalDDPM()
    ddpm.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    ddpm.load_state_dict(torch.load(ddpm_path, map_location=device, weights_only=True), strict=True)
    ddpm = ddpm.to(device)

    # ---- Generate once for whole test subset ----
    print(f"Generating samples for n={n}...")
    gen_base = generate_llm_samples(llm_base, tokenizer, cat_eval, cont_eval, device)
    gen_wa = generate_llm_samples(llm_wa, tokenizer, cat_eval, cont_eval, device)
    gen_gan = generate_gan_samples(gan, cat_eval, cont_eval, device)
    gen_ddpm = generate_ddpm_samples(ddpm, cat_eval, cont_eval, device)

    # ---- Group by ISO and compute metrics ----
    # zone_names: e.g. "CAISO_zone_1"
    isos = sorted(set([zn.split("_zone_")[0] for zn in zone_names]))
    per_iso = {}

    for iso in isos:
        mask = np.array([zn.split("_zone_")[0] == iso for zn in zone_names])
        n_iso = int(mask.sum())
        if n_iso < args.min_samples:
            continue

        real_iso = real_eval[mask]
        cat_iso = cat_eval[mask]

        mb = evaluate_all(real_iso, gen_base[mask], cat_iso, cat_iso, verbose=False)
        mwa = evaluate_all(real_iso, gen_wa[mask], cat_iso, cat_iso, verbose=False)
        mg = evaluate_all(real_iso, gen_gan[mask], cat_iso, cat_iso, verbose=False)
        md = evaluate_all(real_iso, gen_ddpm[mask], cat_iso, cat_iso, verbose=False)

        per_iso[iso] = {
            "n": n_iso,
            "llm_base": {"mmd": float(mb["mmd"]), "acf_error": float(mb["acf_error"])},
            "llm_weather_attn": {"mmd": float(mwa["mmd"]), "acf_error": float(mwa["acf_error"])},
            "gan": {"mmd": float(mg["mmd"]), "acf_error": float(mg["acf_error"])},
            "ddpm": {"mmd": float(md["mmd"]), "acf_error": float(md["acf_error"])},
        }

        print(f"ISO {iso}: n={n_iso}  MMD(LLM+WA)={per_iso[iso]['llm_weather_attn']['mmd']:.6f}")

    # ---- Save back to JSON (for table scripts) ----
    out_path, data = _load_weather_attn_json()
    data["per_iso"] = per_iso
    data.setdefault("_meta", {})
    data["_meta"]["per_iso_from_checkpoints"] = {
        "n_eval": n,
        "min_samples": int(args.min_samples),
        "holdout_iso": args.holdout_iso,
    }
    _save_weather_attn_json(out_path, data)

    print(f"\nSaved per-ISO metrics into: {out_path}")


if __name__ == "__main__":
    main()

