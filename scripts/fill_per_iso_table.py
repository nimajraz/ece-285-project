#!/usr/bin/env python3
"""
Read results/weather_attn_ablation.json and print per-ISO table(s) in LaTeX format.
Run after: python3 run_weather_attn_ablation.py (with real PSML data).

Usage: python3 scripts/fill_per_iso_table.py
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
    per_iso = data.get("per_iso")
    if not per_iso:
        print("No 'per_iso' in JSON. Use real PSML data (not --synthetic).")
        return

    models = ["llm_base", "llm_weather_attn", "ddpm", "gan"]
    col_names = ["LLM (base)", "LLM+WA", "DDPM", "GAN"]

    print("% Paste the following into neurips_2025.tex (e.g. tab:per_iso_mmd)")
    print("% Table: MMD by ISO (test set)")
    print()
    print("\\toprule")
    print("ISO & " + " & ".join(col_names) + " \\\\")
    print("\\midrule")
    for iso in sorted(per_iso.keys()):
        d = per_iso[iso]
        vals = [d[m]["mmd"] for m in models]
        best_idx = min(range(4), key=lambda j: vals[j])
        parts = [f"{v:.4f}" for v in vals]
        parts[best_idx] = "\\textbf{" + parts[best_idx] + "}"
        print(f"{iso} ({d['n']}) & " + " & ".join(parts) + " \\\\")
    print("\\bottomrule")
    print()

    print("% Table: ACF Error by ISO (test set)")
    print()
    print("\\toprule")
    print("ISO & " + " & ".join(col_names) + " \\\\")
    print("\\midrule")
    for iso in sorted(per_iso.keys()):
        d = per_iso[iso]
        vals = [d[m]["acf_error"] for m in models]
        best_idx = min(range(4), key=lambda j: vals[j])
        parts = [f"{v:.4f}" for v in vals]
        parts[best_idx] = "\\textbf{" + parts[best_idx] + "}"
        print(f"{iso} ({d['n']}) & " + " & ".join(parts) + " \\\\")
    print("\\bottomrule")

if __name__ == "__main__":
    main()
