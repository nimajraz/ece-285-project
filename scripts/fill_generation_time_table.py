#!/usr/bin/env python3
"""
Read results/generation_time.json and print the generation time table in LaTeX format.
Run after: python3 scripts/measure_generation_time.py

Usage: python3 scripts/fill_generation_time_table.py
"""
import os
import json

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
JSON_PATH = os.path.join(RESULTS_DIR, "generation_time.json")

def main():
    if not os.path.exists(JSON_PATH):
        print(f"Not found: {JSON_PATH}")
        print("Run: python3 scripts/measure_generation_time.py first.")
        return
    with open(JSON_PATH) as f:
        data = json.load(f)
    models = data.get("models", {})
    n = data.get("n_samples", 0)
    if not models:
        print("No 'models' in JSON.")
        return

    print("% Paste the following into neurips_2025.tex (e.g. tab:generation_time)")
    print("% Table: Wall-clock time to generate N samples")
    print()
    print("\\toprule")
    print("Model & Time (s) & Time per 1k (s) & Relative to GAN \\\\")
    print("\\midrule")
    for key, name in [("llm_weather_attn", "LLM+WA"), ("gan", "GAN"), ("ddpm", "DDPM")]:
        if key not in models:
            continue
        d = models[key]
        t = d["time_sec"]
        t1k = t / n * 1000 if n else 0
        rel = d.get("relative_to_gan", 0)
        print(f"{name} & {t:.2f} & {t1k:.2f} & {rel:.2f}$\\times$ \\\\")
    print("\\bottomrule")
    print()
    print(f"% n_samples = {n}, device = {data.get('device', '?')}")

if __name__ == "__main__":
    main()
