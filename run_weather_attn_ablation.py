"""
Ablation experiment: Compare LLM with vs without Weather-Aware Attention.

Trains four models:
  1. LLM (embedding-only weather conditioning)
  2. LLM + Weather-Aware Attention (proposed)
  3. Conditional GAN baseline
  4. Conditional DDPM baseline

Reports metrics overall and per weather scenario (cold/mild/hot).
Saves results to results/weather_attn_ablation.json.

Data:
  - By default uses REAL PSML data if available (run download_data.py first).
  - Use --synthetic to force synthetic data (no download needed).

Usage:
  python run_weather_attn_ablation.py              # real PSML if data/ has CSVs
  python run_weather_attn_ablation.py --synthetic # synthetic data only
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC_DIR)

from config import (
    DATA_DIR, RESULTS_DIR, discover_data_files,
    NUM_BINS, LLM_EPOCHS, GAN_EPOCHS, DDPM_EPOCHS,
    ABLATION_MODES, NUM_GENERATE, HOLDOUT_ISO,
)
from tokenizer import LoadTokenizer
from llm_model import LoadLLM
from gan_model import ConditionalGAN
from diffusion_model import ConditionalDDPM
from metrics import evaluate_all, compute_autocorrelation
from train import (train_llm, train_gan, train_ddpm,
                   generate_llm_samples, generate_gan_samples,
                   generate_ddpm_samples, set_seed)
from data_processing import LoadTrajectoryDataset, prepare_data

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def generate_synthetic_psml_data(n_days=3000, seed=42):
    """Generate realistic synthetic residential load data."""
    np.random.seed(seed)
    T = 24

    season_profiles = {
        1: np.array([0.18,0.16,0.15,0.16,0.18,0.22,0.26,0.28,0.28,0.27,0.26,0.25,
                      0.25,0.25,0.26,0.28,0.31,0.33,0.34,0.32,0.29,0.25,0.22,0.19]),
        2: np.array([0.13,0.11,0.10,0.10,0.12,0.15,0.18,0.20,0.21,0.22,0.23,0.24,
                      0.25,0.26,0.26,0.27,0.28,0.29,0.29,0.28,0.26,0.22,0.18,0.15]),
        3: np.array([0.20,0.17,0.15,0.14,0.15,0.17,0.20,0.24,0.30,0.36,0.42,0.47,
                      0.51,0.54,0.55,0.56,0.55,0.52,0.48,0.44,0.39,0.33,0.28,0.23]),
        4: np.array([0.14,0.12,0.11,0.11,0.12,0.15,0.19,0.22,0.23,0.23,0.23,0.23,
                      0.24,0.24,0.25,0.27,0.29,0.31,0.31,0.30,0.27,0.23,0.19,0.16]),
    }
    season_temps = {1: (-5, 10), 2: (10, 22), 3: (22, 36), 4: (8, 20)}

    heat_pattern = np.array([0.5,0.4,0.3,0.3,0.4,0.6,0.8,0.9,0.8,0.7,0.6,0.5,
                             0.5,0.5,0.5,0.6,0.7,0.9,1.0,0.9,0.8,0.7,0.6,0.5])
    cool_pattern = np.array([0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.3,0.5,0.7,0.9,1.0,
                             1.0,1.0,1.0,1.0,0.9,0.8,0.6,0.4,0.2,0.1,0.0,0.0])

    trajectories, cat_contexts, cont_contexts = [], [], []

    for i in range(n_days):
        day_type = np.random.choice([0, 1], p=[5/7, 2/7])
        season = np.random.choice([1, 2, 3, 4])
        month = {1: np.random.choice([12,1,2]), 2: np.random.choice([3,4,5]),
                 3: np.random.choice([6,7,8]), 4: np.random.choice([9,10,11])}[season]
        zone_id = np.random.randint(0, 3)

        t_low, t_high = season_temps[season]
        temp_mean = np.random.uniform(t_low, t_high)
        temp_range = np.random.uniform(5, 15)
        humidity = np.random.uniform(30, 90)
        wind_speed = np.random.exponential(3.0) + 0.5
        ghi = max(0, np.random.normal(200 if season in [2,3] else 120, 70))
        dew_point = temp_mean - np.random.uniform(5, 20)
        solar_power = max(0, ghi * 0.001 * np.random.uniform(0.5, 1.5))
        wind_power = max(0, wind_speed * 0.01 * np.random.uniform(0.3, 1.0))

        profile = season_profiles[season].copy()

        # Temperature-dependent load modulation
        if season == 3:
            heat_factor = max(0, (temp_mean - 25) / 15)
            profile += heat_factor * 0.15 * cool_pattern
        elif season == 1:
            cold_factor = max(0, (5 - temp_mean) / 15)
            profile += cold_factor * 0.10 * heat_pattern

        if day_type == 1:
            profile = np.roll(profile, 1) * 0.95 + 0.01
        profile *= [0.9, 1.0, 1.1][zone_id]
        profile += np.random.normal(0, 0.02, T)
        profile = np.clip(profile, 0.02, 0.95)

        trajectories.append(profile.astype(np.float32))
        cat_contexts.append([day_type, season, month, zone_id])
        cont_contexts.append([temp_mean, temp_range, humidity, wind_speed,
                              ghi, dew_point, solar_power, wind_power])

    trajectories = np.array(trajectories, dtype=np.float32)
    cat_contexts = np.array(cat_contexts, dtype=np.int64)
    cont_contexts = np.array(cont_contexts, dtype=np.float32)

    x_min, x_max = trajectories.min(), trajectories.max()
    trajectories = (trajectories - x_min) / (x_max - x_min + 1e-8)
    trajectories = np.clip(trajectories, 0, 1)

    cont_means = cont_contexts.mean(axis=0)
    cont_stds = cont_contexts.std(axis=0)
    cont_stds = np.where(cont_stds < 1e-8, 1.0, cont_stds)
    cont_contexts_raw = cont_contexts.copy()
    cont_contexts = (cont_contexts - cont_means) / cont_stds

    perm = np.random.permutation(len(trajectories))
    n_train, n_val = int(len(perm)*0.7), int(len(perm)*0.15)
    splits = {}
    for name, idx in [('train', perm[:n_train]),
                       ('val', perm[n_train:n_train+n_val]),
                       ('test', perm[n_train+n_val:])]:
        splits[name] = {
            'trajectories': trajectories[idx],
            'cat_contexts': cat_contexts[idx],
            'cont_contexts': cont_contexts[idx],
            'cont_contexts_raw': cont_contexts_raw[idx],
        }
        print(f"  {name}: {len(idx)} trajectories")

    return splits, {'x_min': float(x_min), 'x_max': float(x_max),
                    'cont_means': cont_means.tolist(), 'cont_stds': cont_stds.tolist()}


def create_dataloaders(splits, batch_size=128):
    from torch.utils.data import DataLoader
    loaders = {}
    for name, data in splits.items():
        dataset = LoadTrajectoryDataset(
            data['trajectories'], data['cat_contexts'], data['cont_contexts'])
        loaders[name] = DataLoader(dataset, batch_size=batch_size,
                                   shuffle=(name == 'train'), num_workers=0)
    return loaders


def evaluate_weather_scenarios(model, tokenizer, test_data, device,
                               is_gan=False, is_ddpm=False):
    """Evaluate on cold/mild/hot subsets."""
    temps_raw = test_data['cont_contexts_raw'][:, 0]
    results = {}
    for name, lo, hi in [('cold', 0, 20), ('mild', 40, 60), ('hot', 80, 100)]:
        t_lo = np.percentile(temps_raw, lo)
        t_hi = np.percentile(temps_raw, hi)
        mask = (temps_raw >= t_lo) & (temps_raw <= t_hi)
        if mask.sum() < 10:
            continue
        real = test_data['trajectories'][mask]
        cat = test_data['cat_contexts'][mask]
        cont = test_data['cont_contexts'][mask]
        n = min(len(real), 200)
        if is_gan:
            gen = generate_gan_samples(model, cat[:n], cont[:n], device)
        elif is_ddpm:
            gen = generate_ddpm_samples(model, cat[:n], cont[:n], device)
        else:
            gen = generate_llm_samples(model, tokenizer, cat[:n], cont[:n], device)
        metrics = evaluate_all(real[:n], gen, verbose=False)
        results[name] = {k: float(v) for k, v in metrics.items()}
        results[name]['n'] = int(mask.sum())
    return results


def evaluate_cross_zone(llm_base, llm_wa, gan, ddpm, tokenizer, splits, device, n_max=1000):
    """
    Evaluate all four models on held-out zones (e.g. SPP) for cross-zone generalization.
    Returns a dict with metrics per model, or None if no holdout or too few samples.
    """
    if 'holdout' not in splits:
        return None
    holdout = splits['holdout']
    n = min(n_max, len(holdout['trajectories']))
    if n < 10:
        return None
    real_h = holdout['trajectories'][:n]
    cat_h = holdout['cat_contexts'][:n]
    cont_h = holdout['cont_contexts'][:n]

    print(f"\n--- Cross-zone ({HOLDOUT_ISO} held out), n={n} ---")
    gen_base = generate_llm_samples(llm_base, tokenizer, cat_h, cont_h, device)
    gen_wa = generate_llm_samples(llm_wa, tokenizer, cat_h, cont_h, device)
    gen_gan = generate_gan_samples(gan, cat_h, cont_h, device)
    gen_ddpm = generate_ddpm_samples(ddpm, cat_h, cont_h, device)

    m_base = evaluate_all(real_h, gen_base, cat_h, cat_h, verbose=False)
    m_wa = evaluate_all(real_h, gen_wa, cat_h, cat_h, verbose=False)
    m_gan = evaluate_all(real_h, gen_gan, cat_h, cat_h, verbose=False)
    m_ddpm = evaluate_all(real_h, gen_ddpm, cat_h, cat_h, verbose=False)

    return {
        'holdout_iso': HOLDOUT_ISO,
        'n_holdout': n,
        'llm_base': {k: float(v) for k, v in m_base.items()},
        'llm_weather_attn': {k: float(v) for k, v in m_wa.items()},
        'gan': {k: float(v) for k, v in m_gan.items()},
        'ddpm': {k: float(v) for k, v in m_ddpm.items()},
    }


def evaluate_per_iso(real_eval, gen_base, gen_wa, gen_gan, gen_ddpm, test_data, min_samples=25):
    """
    Compute MMD and ACF error per ISO on the test set (real data only).
    test_data must have 'zone_names' (e.g. 'CAISO_zone_1').
    Returns dict iso -> {n, llm_base, llm_weather_attn, gan, ddpm} with mmd and acf_error each.
    """
    if 'zone_names' not in test_data:
        return None
    zone_names = test_data['zone_names'][:len(real_eval)]
    isos = sorted(set(zn.split('_zone_')[0] for zn in zone_names))
    out = {}
    cat_eval = test_data['cat_contexts'][:len(real_eval)]
    for iso in isos:
        mask = np.array([zn.split('_zone_')[0] == iso for zn in zone_names])
        n = int(mask.sum())
        if n < min_samples:
            continue
        real_iso = real_eval[mask]
        cat_iso = cat_eval[mask]
        gb = gen_base[mask]
        gw = gen_wa[mask]
        gg = gen_gan[mask]
        gd = gen_ddpm[mask]
        m_base = evaluate_all(real_iso, gb, cat_iso, cat_iso, verbose=False)
        m_wa = evaluate_all(real_iso, gw, cat_iso, cat_iso, verbose=False)
        m_gan = evaluate_all(real_iso, gg, cat_iso, cat_iso, verbose=False)
        m_ddpm = evaluate_all(real_iso, gd, cat_iso, cat_iso, verbose=False)
        out[iso] = {
            'n': n,
            'llm_base': {'mmd': float(m_base['mmd']), 'acf_error': float(m_base['acf_error'])},
            'llm_weather_attn': {'mmd': float(m_wa['mmd']), 'acf_error': float(m_wa['acf_error'])},
            'gan': {'mmd': float(m_gan['mmd']), 'acf_error': float(m_gan['acf_error'])},
            'ddpm': {'mmd': float(m_ddpm['mmd']), 'acf_error': float(m_ddpm['acf_error'])},
        }
    return out if out else None


def main():
    parser = argparse.ArgumentParser(description="Weather-aware attention ablation (LLM, GAN, DDPM).")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data only (no PSML download).")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Data directory for PSML CSVs (default: project data/).")
    parser.add_argument("--synthetic-days", type=int, default=3000,
                        help="Number of synthetic days when using --synthetic.")
    args = parser.parse_args()

    set_seed()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "checkpoints"), exist_ok=True)

    # === Data ===
    data_dir = args.data_dir or DATA_DIR
    use_real = not args.synthetic and len(discover_data_files(data_dir)) > 0

    if use_real:
        print("\n=== Loading real PSML data ===")
        loaders, splits, norm_params, _ = prepare_data(data_dir=data_dir, batch_size=128)
        # Use only train/val/test for training; keep holdout in splits for cross-zone eval later
        loaders = {k: v for k, v in loaders.items() if k in ("train", "val", "test")}
    else:
        print("\n=== Generating synthetic data ===")
        if not args.synthetic:
            print("  (No PSML CSVs in data/. Run: python download_data.py)")
        splits, norm_params = generate_synthetic_psml_data(n_days=args.synthetic_days)
        loaders = create_dataloaders(splits)

    tokenizer = LoadTokenizer(num_bins=NUM_BINS)

    test_data = splits['test']
    n_gen = min(NUM_GENERATE, len(test_data['trajectories']))
    real_eval = test_data['trajectories'][:n_gen]
    cat_eval = test_data['cat_contexts'][:n_gen]
    cont_eval = test_data['cont_contexts'][:n_gen]

    all_results = {}

    # === Model 1: LLM WITHOUT weather-aware attention ===
    print("\n" + "="*60)
    print("Model 1: LLM (Embedding-Only Weather)")
    print("="*60)
    llm_base = LoadLLM(use_weather_attention=False)
    llm_base.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    print(f"  Parameters: {llm_base.count_parameters():,}")
    train_llm(llm_base, tokenizer, loaders, device, epochs=LLM_EPOCHS)
    llm_base = llm_base.to(device)

    gen_base = generate_llm_samples(llm_base, tokenizer, cat_eval, cont_eval, device)
    base_metrics = evaluate_all(real_eval, gen_base, cat_eval, cat_eval)
    base_weather = evaluate_weather_scenarios(llm_base, tokenizer, test_data, device)
    all_results['llm_base'] = {
        'params': llm_base.count_parameters(),
        'metrics': {k: float(v) for k, v in base_metrics.items()},
        'weather_scenarios': base_weather,
    }

    # === Model 2: LLM WITH weather-aware attention ===
    print("\n" + "="*60)
    print("Model 2: LLM + Weather-Aware Attention (Proposed)")
    print("="*60)
    llm_wa = LoadLLM(use_weather_attention=True)
    llm_wa.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    print(f"  Parameters: {llm_wa.count_parameters():,}")
    train_llm(llm_wa, tokenizer, loaders, device, epochs=LLM_EPOCHS)
    llm_wa = llm_wa.to(device)

    gen_wa = generate_llm_samples(llm_wa, tokenizer, cat_eval, cont_eval, device)
    wa_metrics = evaluate_all(real_eval, gen_wa, cat_eval, cat_eval)
    wa_weather = evaluate_weather_scenarios(llm_wa, tokenizer, test_data, device)
    all_results['llm_weather_attn'] = {
        'params': llm_wa.count_parameters(),
        'metrics': {k: float(v) for k, v in wa_metrics.items()},
        'weather_scenarios': wa_weather,
    }

    # === Model 3: GAN baseline ===
    print("\n" + "="*60)
    print("Model 3: Conditional GAN Baseline")
    print("="*60)
    gan = ConditionalGAN()
    gan.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    g_p, d_p = gan.count_parameters()
    print(f"  Generator: {g_p:,}, Discriminator: {d_p:,}")
    train_gan(gan, loaders, device, epochs=GAN_EPOCHS)
    gan = gan.to(device)

    gen_gan = generate_gan_samples(gan, cat_eval, cont_eval, device)
    gan_metrics = evaluate_all(real_eval, gen_gan, cat_eval, cat_eval)
    gan_weather = evaluate_weather_scenarios(gan, tokenizer, test_data, device,
                                             is_gan=True)
    all_results['gan'] = {
        'params': g_p + d_p,
        'metrics': {k: float(v) for k, v in gan_metrics.items()},
        'weather_scenarios': gan_weather,
    }

    # === Model 4: Conditional DDPM baseline ===
    print("\n" + "="*60)
    print("Model 4: Conditional DDPM Baseline")
    print("="*60)
    ddpm = ConditionalDDPM()
    ddpm.set_ablation_mode(ABLATION_MODES["temporal_weather"])
    print(f"  Parameters: {ddpm.count_parameters():,}")
    train_ddpm(ddpm, loaders, device, epochs=DDPM_EPOCHS)
    ddpm = ddpm.to(device)

    gen_ddpm = generate_ddpm_samples(ddpm, cat_eval, cont_eval, device)
    ddpm_metrics = evaluate_all(real_eval, gen_ddpm, cat_eval, cat_eval)
    ddpm_weather = evaluate_weather_scenarios(ddpm, tokenizer, test_data, device,
                                              is_ddpm=True)
    all_results['ddpm'] = {
        'params': ddpm.count_parameters(),
        'metrics': {k: float(v) for k, v in ddpm_metrics.items()},
        'weather_scenarios': ddpm_weather,
    }

    # === Per-season generation for Figure 2 update ===
    print("\n=== Generating Per-Season Profiles ===")
    season_names = {1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'}
    season_data = {}
    for s_val, s_name in season_names.items():
        mask = test_data['cat_contexts'][:, 1] == s_val
        if mask.sum() < 10:
            continue
        real = test_data['trajectories'][mask]
        cat = test_data['cat_contexts'][mask]
        cont = test_data['cont_contexts'][mask]
        n = min(len(real), 300)
        print(f"  {s_name}: generating {n} paired samples...")
        gen_llm_base = generate_llm_samples(llm_base, tokenizer,
                                             cat[:n], cont[:n], device)
        gen_llm_wa = generate_llm_samples(llm_wa, tokenizer,
                                           cat[:n], cont[:n], device)
        gen_gan_s = generate_gan_samples(gan, cat[:n], cont[:n], device)
        gen_ddpm_s = generate_ddpm_samples(ddpm, cat[:n], cont[:n], device)
        season_data[s_name] = {
            'real': real[:n], 'llm_base': gen_llm_base,
            'llm_wa': gen_llm_wa, 'gan': gen_gan_s, 'ddpm': gen_ddpm_s,
        }

    # === Figure: Per-season profiles (4 models) ===
    print("\n=== Creating Figures ===")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    hours = np.arange(24)
    season_order = ['Winter', 'Spring', 'Summer', 'Fall']
    positions = [(0,0), (0,1), (1,0), (1,1)]
    for s_name, pos in zip(season_order, positions):
        ax = axes[pos[0]][pos[1]]
        if s_name not in season_data:
            ax.set_title(s_name)
            continue
        d = season_data[s_name]
        for data, label, color, ls, lw in [
            (d['real'],      'Real',       '#2166ac', '-',  2.5),
            (d['llm_wa'],    'LLM+WA',    '#d6604d', '--', 2.0),
            (d['llm_base'],  'LLM (base)', '#ff9800', ':',  1.8),
            (d['ddpm'],      'DDPM',       '#9467bd', '-.',  1.8),
            (d['gan'],       'GAN',        '#4daf4a', (0,(3,1,1,1)), 1.8),
        ]:
            mean = data.mean(axis=0)
            std = data.std(axis=0)
            ax.plot(hours, mean, color=color, linestyle=ls, linewidth=lw, label=label)
            ax.fill_between(hours, mean-std, mean+std, alpha=0.08, color=color)
        ax.set_title(s_name, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 23)
        if pos[0] == 1: ax.set_xlabel('Hour of Day', fontsize=11)
        if pos[1] == 0: ax.set_ylabel('Normalized Load', fontsize=11)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(RESULTS_DIR, 'per_season_profiles.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved per_season_profiles.png")

    # === Figure: Autocorrelation (Real vs all 4 models) ===
    fig, ax = plt.subplots(figsize=(8, 5))
    max_lag = 12
    lags = np.arange(max_lag)
    for data, label, color, marker in [
        (real_eval,     'Real',      '#2166ac', 'o'),
        (gen_wa,        'LLM+WA',    '#d6604d', 's'),
        (gen_base,      'LLM (base)', '#ff9800', '^'),
        (gen_ddpm,      'DDPM',      '#9467bd', 'D'),
        (gen_gan,       'GAN',       '#4daf4a', 'v'),
    ]:
        acf = compute_autocorrelation(data, max_lag=max_lag)
        ax.plot(lags, acf, color=color, marker=marker, markersize=5, label=label, linewidth=1.5)
    ax.set_xlabel('Lag (hours)', fontsize=11)
    ax.set_ylabel('Autocorrelation', fontsize=11)
    ax.set_title('Autocorrelation: Real vs Generated (lower ACF error = curves closer to Real)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(lags)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'autocorrelation_4models.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved autocorrelation_4models.png")

    # === Cross-zone evaluation (real data only, when holdout present) ===
    if use_real and "holdout" in splits:
        cross_zone = evaluate_cross_zone(
            llm_base, llm_wa, gan, ddpm, tokenizer, splits, device, n_max=NUM_GENERATE
        )
        if cross_zone:
            all_results["cross_zone"] = cross_zone
            print(f"\n  Cross-zone ({cross_zone['holdout_iso']}): MMD llm_wa={cross_zone['llm_weather_attn']['mmd']:.6f}, "
                  f"ddpm={cross_zone['ddpm']['mmd']:.6f}, gan={cross_zone['gan']['mmd']:.6f}")

    # === Per-ISO metrics (real data only; test set has zone_names) ===
    if use_real:
        per_iso = evaluate_per_iso(
            real_eval, gen_base, gen_wa, gen_gan, gen_ddpm, test_data, min_samples=25
        )
        if per_iso:
            all_results["per_iso"] = per_iso
            print(f"\n  Per-ISO: {list(per_iso.keys())}")

    # === Save results ===
    meta = {
        "data_source": "psml_real" if use_real else "synthetic",
        "n_train": int(len(splits["train"]["trajectories"])),
        "n_val": int(len(splits["val"]["trajectories"])),
        "n_test": int(len(splits["test"]["trajectories"])),
    }
    if all_results.get("cross_zone"):
        meta["n_holdout"] = all_results["cross_zone"]["n_holdout"]
        meta["holdout_iso"] = all_results["cross_zone"]["holdout_iso"]
    all_results["_meta"] = meta
    with open(os.path.join(RESULTS_DIR, 'weather_attn_ablation.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    # === Print summary ===
    print("\n" + "="*80)
    print("WEATHER-AWARE ATTENTION ABLATION SUMMARY")
    print("="*80)
    print(f"\n{'Metric':<22} {'LLM(base)':>12} {'LLM+WA':>12} {'DDPM':>12} {'GAN':>12}")
    print("-"*72)
    for k in ['mmd', 'wasserstein', 'acf_error', 'profile_rmse',
              'coverage', 'variance_ratio']:
        vb = all_results['llm_base']['metrics'].get(k, 0)
        vw = all_results['llm_weather_attn']['metrics'].get(k, 0)
        vd = all_results['ddpm']['metrics'].get(k, 0)
        vg = all_results['gan']['metrics'].get(k, 0)
        print(f"{k:<22} {vb:>12.6f} {vw:>12.6f} {vd:>12.6f} {vg:>12.6f}")

    print(f"\n--- Weather Scenario MMD ---")
    print(f"{'Scenario':<10} {'LLM(base)':>12} {'LLM+WA':>12} {'DDPM':>12} {'GAN':>12}")
    print("-"*60)
    for scenario in ['cold', 'mild', 'hot']:
        vb = all_results['llm_base']['weather_scenarios'].get(scenario, {}).get('mmd', -1)
        vw = all_results['llm_weather_attn']['weather_scenarios'].get(scenario, {}).get('mmd', -1)
        vd = all_results['ddpm']['weather_scenarios'].get(scenario, {}).get('mmd', -1)
        vg = all_results['gan']['weather_scenarios'].get(scenario, {}).get('mmd', -1)
        print(f"{scenario:<10} {vb:>12.6f} {vw:>12.6f} {vd:>12.6f} {vg:>12.6f}")

    print(f"\n--- Weather Scenario ACF Error ---")
    print(f"{'Scenario':<10} {'LLM(base)':>12} {'LLM+WA':>12} {'DDPM':>12} {'GAN':>12}")
    print("-"*60)
    for scenario in ['cold', 'mild', 'hot']:
        vb = all_results['llm_base']['weather_scenarios'].get(scenario, {}).get('acf_error', -1)
        vw = all_results['llm_weather_attn']['weather_scenarios'].get(scenario, {}).get('acf_error', -1)
        vd = all_results['ddpm']['weather_scenarios'].get(scenario, {}).get('acf_error', -1)
        vg = all_results['gan']['weather_scenarios'].get(scenario, {}).get('acf_error', -1)
        print(f"{scenario:<10} {vb:>12.6f} {vw:>12.6f} {vd:>12.6f} {vg:>12.6f}")

    print(f"\nData: {all_results['_meta']['data_source']} "
          f"(n_train={all_results['_meta']['n_train']}, n_test={all_results['_meta']['n_test']})")
    if all_results.get("cross_zone"):
        cz = all_results["cross_zone"]
        print(f"Cross-zone ({cz['holdout_iso']}, n={cz['n_holdout']}): "
              f"MMD LLM+WA={cz['llm_weather_attn']['mmd']:.6f}, DDPM={cz['ddpm']['mmd']:.6f}, GAN={cz['gan']['mmd']:.6f}")
    if all_results.get("per_iso"):
        print("\n--- Per-ISO MMD (test set) ---")
        for iso, d in all_results["per_iso"].items():
            print(f"  {iso} (n={d['n']}): LLM+WA={d['llm_weather_attn']['mmd']:.6f}, DDPM={d['ddpm']['mmd']:.6f}, GAN={d['gan']['mmd']:.6f}")
    print(f"Parameter counts: base={all_results['llm_base']['params']}, "
          f"WA={all_results['llm_weather_attn']['params']} "
          f"(+{all_results['llm_weather_attn']['params']-all_results['llm_base']['params']}), "
          f"DDPM={all_results['ddpm']['params']}, "
          f"GAN={all_results['gan']['params']}")

    print("\nDone!")


if __name__ == "__main__":
    main()
