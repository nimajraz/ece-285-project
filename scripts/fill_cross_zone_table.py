#!/usr/bin/env python3
"""
Read results/weather_attn_ablation.json and print the cross-zone table rows
in LaTeX format. Run after: python3 run_weather_attn_ablation.py (with real PSML data).

Usage: python3 scripts/fill_cross_zone_table.py
"""
import os
import json

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
JSON_PATH = os.path.join(RESULTS_DIR, "weather_attn_ablation.json")

def main():
    if not os.path.exists(JSON_PATH):
        print(f"Not found: {JSON_PATH}")
        print("Run: python3 run_weather_attn_ablation.py (with real PSML data) first.")
        return
    with open(JSON_PATH) as f:
        data = json.load(f)
    cz = data.get("cross_zone")
    if not cz:
        print("No 'cross_zone' in JSON. Use real PSML data (not --synthetic).")
        return
    metrics = ["mmd", "wasserstein", "acf_error", "profile_rmse"]
    labels = ["MMD ($\\downarrow$)", "Wasserstein ($\\downarrow$)", "ACF Error ($\\downarrow$)", "Profile RMSE ($\\downarrow$)"]
    models = ["llm_base", "llm_weather_attn", "ddpm", "gan"]
    col_names = ["LLM (base)", "LLM+WA", "DDPM", "GAN"]
    print("% Paste the following into neurips_2025.tex, replacing the table body in tab:cross_zone")
    print()
    for i, (mkey, label) in enumerate(zip(metrics, labels)):
        row = " & ".join([f"{cz[m].get(mkey, 0):.4f}" for m in models])
        # Bold the best (min) for this metric
        vals = [cz[m].get(mkey, 0) for m in models]
        best_idx = min(range(4), key=lambda j: vals[j])
        parts = [f"{v:.4f}" for v in vals]
        parts[best_idx] = "\\textbf{" + parts[best_idx] + "}"
        row = " & ".join(parts)
        print(f"{label} & {row} \\\\")
    print()
    print(f"% n_holdout = {cz.get('n_holdout', '?')}, holdout_iso = {cz.get('holdout_iso', '?')}")

if __name__ == "__main__":
    main()
