"""
Training and evaluation pipeline for weather-conditioned generative
modeling of residential electricity load time series.

Includes:
  - LLM (decoder-only transformer) training and generation
  - Conditional GAN baseline training and generation
  - Full evaluation with all metrics
  - Context ablation study
  - Cross-zone generalization evaluation
  - Weather-scenario conditional generation analysis
  - Visualization
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import *
from data_processing import prepare_data, denormalize_data
from tokenizer import LoadTokenizer
from llm_model import LoadLLM
from gan_model import ConditionalGAN
from diffusion_model import ConditionalDDPM
from metrics import evaluate_all, evaluate_per_regime


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def to_py(v):
    """Convert numpy types to Python native for JSON serialization."""
    if isinstance(v, (np.floating, np.float32, np.float64)):
        return float(v)
    if isinstance(v, (np.integer, np.int32, np.int64)):
        return int(v)
    if isinstance(v, dict):
        return {k: to_py(val) for k, val in v.items()}
    return v


# ============================================================
# LLM Training
# ============================================================

def train_llm(model, tokenizer, loaders, device, epochs=LLM_EPOCHS,
              lr=LLM_LR, warmup_steps=LLM_WARMUP_STEPS):
    """Train the LLM with cross-entropy loss."""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)

    total_steps = epochs * len(loaders['train'])

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.1, 0.5 * (1 + np.cos(np.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print("\n" + "=" * 60)
    print("Training LLM Model")
    print("=" * 60)

    for epoch in range(epochs):
        model.train()
        epoch_loss, n_batches = 0, 0

        for batch_traj, batch_cat, batch_cont in loaders['train']:
            batch_traj = batch_traj.to(device)
            batch_cat = batch_cat.to(device)
            batch_cont = batch_cont.to(device)

            tokens = tokenizer.encode(batch_traj)
            loss = model.compute_loss(tokens, batch_cat, batch_cont)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_losses.append(epoch_loss / n_batches)

        # Validation
        model.eval()
        val_loss, n_val = 0, 0
        with torch.no_grad():
            for batch_traj, batch_cat, batch_cont in loaders['val']:
                batch_traj = batch_traj.to(device)
                batch_cat = batch_cat.to(device)
                batch_cont = batch_cont.to(device)
                tokens = tokenizer.encode(batch_traj)
                loss = model.compute_loss(tokens, batch_cat, batch_cont)
                val_loss += loss.item()
                n_val += 1
        val_losses.append(val_loss / max(n_val, 1))

        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINTS_DIR, 'llm_best.pt'))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {train_losses[-1]:.4f} | "
                  f"Val: {val_losses[-1]:.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f}")

    model.load_state_dict(
        torch.load(os.path.join(CHECKPOINTS_DIR, 'llm_best.pt'),
                    weights_only=True))
    print(f"  Best Val Loss: {best_val_loss:.4f}")

    return train_losses, val_losses


# ============================================================
# GAN Training
# ============================================================

def train_gan(gan, loaders, device, epochs=GAN_EPOCHS,
              lr_g=GAN_LR_G, lr_d=GAN_LR_D, beta1=GAN_BETA1):
    """Train the conditional GAN."""
    gan = gan.to(device)
    G, D = gan.generator, gan.discriminator

    opt_g = optim.Adam(G.parameters(), lr=lr_g, betas=(beta1, 0.999))
    opt_d = optim.Adam(D.parameters(), lr=lr_d, betas=(beta1, 0.999))
    criterion = nn.BCELoss()

    g_losses, d_losses = [], []

    print("\n" + "=" * 60)
    print("Training Conditional GAN")
    print("=" * 60)

    for epoch in range(epochs):
        G.train(); D.train()
        eg, ed, nb = 0, 0, 0

        for batch_traj, batch_cat, batch_cont in loaders['train']:
            batch_traj = batch_traj.to(device)
            batch_cat = batch_cat.to(device)
            batch_cont = batch_cont.to(device)
            B = batch_traj.shape[0]

            real_lbl = torch.ones(B, 1, device=device) * 0.9
            fake_lbl = torch.zeros(B, 1, device=device) + 0.1

            # Train Discriminator
            opt_d.zero_grad()
            d_real = D(batch_traj, batch_cat, batch_cont)
            z = torch.randn(B, gan.latent_dim, device=device)
            x_fake = G(z, batch_cat, batch_cont).detach()
            d_fake = D(x_fake, batch_cat, batch_cont)
            loss_d = (criterion(d_real, real_lbl) + criterion(d_fake, fake_lbl)) / 2
            loss_d.backward()
            opt_d.step()

            # Train Generator
            opt_g.zero_grad()
            z = torch.randn(B, gan.latent_dim, device=device)
            x_fake = G(z, batch_cat, batch_cont)
            d_fake = D(x_fake, batch_cat, batch_cont)
            loss_g = criterion(d_fake, torch.ones(B, 1, device=device))
            loss_g.backward()
            opt_g.step()

            eg += loss_g.item(); ed += loss_d.item(); nb += 1

        g_losses.append(eg / nb); d_losses.append(ed / nb)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"G: {g_losses[-1]:.4f} | D: {d_losses[-1]:.4f}")

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    torch.save(gan.state_dict(),
               os.path.join(CHECKPOINTS_DIR, 'gan_final.pt'))

    return g_losses, d_losses


# ============================================================
# DDPM Training
# ============================================================

def train_ddpm(ddpm, loaders, device, epochs=None, lr=None):
    """Train the conditional DDPM with MSE loss on noise prediction."""
    from config import DDPM_EPOCHS, DDPM_LR
    if epochs is None:
        epochs = DDPM_EPOCHS
    if lr is None:
        lr = DDPM_LR

    ddpm = ddpm.to(device)
    optimizer = optim.Adam(ddpm.parameters(), lr=lr)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print("\n" + "=" * 60)
    print("Training Conditional DDPM")
    print("=" * 60)

    for epoch in range(epochs):
        ddpm.train()
        epoch_loss, n_batches = 0, 0

        for batch_traj, batch_cat, batch_cont in loaders['train']:
            batch_traj = batch_traj.to(device)
            batch_cat = batch_cat.to(device)
            batch_cont = batch_cont.to(device)

            loss = ddpm.compute_loss(batch_traj, batch_cat, batch_cont)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddpm.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_losses.append(epoch_loss / n_batches)

        # Validation
        ddpm.eval()
        val_loss, n_val = 0, 0
        with torch.no_grad():
            for batch_traj, batch_cat, batch_cont in loaders['val']:
                batch_traj = batch_traj.to(device)
                batch_cat = batch_cat.to(device)
                batch_cont = batch_cont.to(device)
                loss = ddpm.compute_loss(batch_traj, batch_cat, batch_cont)
                val_loss += loss.item()
                n_val += 1
        val_losses.append(val_loss / max(n_val, 1))

        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
            torch.save(ddpm.state_dict(),
                       os.path.join(CHECKPOINTS_DIR, 'ddpm_best.pt'))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {train_losses[-1]:.6f} | "
                  f"Val: {val_losses[-1]:.6f}")

    ddpm.load_state_dict(
        torch.load(os.path.join(CHECKPOINTS_DIR, 'ddpm_best.pt'),
                    weights_only=True))
    print(f"  Best Val Loss: {best_val_loss:.6f}")

    return train_losses, val_losses


# ============================================================
# Generation helpers
# ============================================================

def generate_llm_samples(model, tokenizer, cat_ctx, cont_ctx, device,
                         temperature=TEMPERATURE, top_p=TOP_P):
    """Generate samples from the LLM model."""
    model.eval()
    cat_t = torch.tensor(cat_ctx, dtype=torch.long, device=device)
    cont_t = torch.tensor(cont_ctx, dtype=torch.float32, device=device)

    batch_size = 64
    all_tokens = []
    for i in range(0, len(cat_ctx), batch_size):
        tokens = model.generate(cat_t[i:i+batch_size], cont_t[i:i+batch_size],
                                temperature=temperature, top_p=top_p)
        all_tokens.append(tokens.cpu())

    all_tokens = torch.cat(all_tokens, dim=0)
    return tokenizer.decode(all_tokens).numpy()


def generate_gan_samples(gan, cat_ctx, cont_ctx, device):
    """Generate samples from the GAN model."""
    gan.eval()
    cat_t = torch.tensor(cat_ctx, dtype=torch.long, device=device)
    cont_t = torch.tensor(cont_ctx, dtype=torch.float32, device=device)

    batch_size = 64
    all_gen = []
    for i in range(0, len(cat_ctx), batch_size):
        gen = gan.generate(cat_t[i:i+batch_size], cont_t[i:i+batch_size])
        all_gen.append(gen.cpu())

    return torch.cat(all_gen, dim=0).numpy()


def generate_ddpm_samples(ddpm, cat_ctx, cont_ctx, device):
    """Generate samples from the DDPM model."""
    ddpm.eval()
    cat_t = torch.tensor(cat_ctx, dtype=torch.long, device=device)
    cont_t = torch.tensor(cont_ctx, dtype=torch.float32, device=device)

    batch_size = 64
    all_gen = []
    for i in range(0, len(cat_ctx), batch_size):
        gen = ddpm.generate(cat_t[i:i+batch_size], cont_t[i:i+batch_size])
        all_gen.append(gen.cpu())

    result = torch.cat(all_gen, dim=0).numpy()
    return np.clip(result, 0, 1)


# ============================================================
# Ablation Study
# ============================================================

def run_ablation_study(loaders, splits, tokenizer, device):
    """
    Train LLM models under different context ablation modes
    and compare their performance.
    """
    print("\n" + "=" * 60)
    print("ABLATION STUDY: Context Feature Importance")
    print("=" * 60)

    test_data = splits['test']
    n_gen = min(NUM_GENERATE, len(test_data['trajectories']))
    real_eval = test_data['trajectories'][:n_gen]
    cat_ctx = test_data['cat_contexts'][:n_gen]
    cont_ctx = test_data['cont_contexts'][:n_gen]

    ablation_results = {}

    for mode_name, mode_dict in ABLATION_MODES.items():
        print(f"\n--- Mode: {mode_name} ---")
        active = [k for k, v in mode_dict.items() if v]
        print(f"  Active features: {active}")

        # Create and train a fresh LLM
        model = LoadLLM()
        model.set_ablation_mode(mode_dict)

        train_losses, val_losses = train_llm(
            model, tokenizer, loaders, device, epochs=LLM_EPOCHS
        )

        # Generate
        model = model.to(device)
        gen = generate_llm_samples(model, tokenizer, cat_ctx, cont_ctx, device)

        # Evaluate
        metrics = evaluate_all(real_eval, gen, cat_ctx, cat_ctx, verbose=False)
        ablation_results[mode_name] = {
            'metrics': {k: to_py(v) for k, v in metrics.items()},
            'best_val_loss': to_py(min(val_losses)),
            'active_features': active,
        }

        print(f"  Val Loss: {min(val_losses):.4f}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.6f}")

    return ablation_results


# ============================================================
# Cross-zone evaluation
# ============================================================

def run_cross_zone_eval(model, tokenizer, gan, splits, device):
    """
    Evaluate on held-out zones to test geographic generalization.
    """
    if 'holdout' not in splits:
        print("\nNo holdout zones for cross-zone evaluation.")
        return None

    print("\n" + "=" * 60)
    print(f"CROSS-ZONE GENERALIZATION ({HOLDOUT_ISO} held out)")
    print("=" * 60)

    holdout = splits['holdout']
    n = min(NUM_GENERATE, len(holdout['trajectories']))

    if n < 10:
        print(f"\nOnly {n} holdout samples - skipping cross-zone eval.")
        print("  (Download all 66 zones to enable cross-zone evaluation.)")
        return None

    real_h = holdout['trajectories'][:n]
    cat_h = holdout['cat_contexts'][:n]
    cont_h = holdout['cont_contexts'][:n]

    print(f"\nHoldout samples: {n}")

    # LLM
    print("\n--- LLM on holdout zones ---")
    gen_llm = generate_llm_samples(model, tokenizer, cat_h, cont_h, device)
    llm_metrics = evaluate_all(real_h, gen_llm, cat_h, cat_h)

    # GAN
    print("\n--- GAN on holdout zones ---")
    gen_gan = generate_gan_samples(gan, cat_h, cont_h, device)
    gan_metrics = evaluate_all(real_h, gen_gan, cat_h, cat_h)

    return {
        'llm': {k: to_py(v) for k, v in llm_metrics.items()},
        'gan': {k: to_py(v) for k, v in gan_metrics.items()},
    }


# ============================================================
# Weather scenario analysis
# ============================================================

def run_weather_scenario_analysis(model, tokenizer, splits, device, norm_params):
    """
    Generate load profiles for different weather scenarios and
    compare against real data from similar conditions.

    Scenarios: hot day, cold day, mild day (defined by temperature percentiles).
    """
    print("\n" + "=" * 60)
    print("WEATHER SCENARIO ANALYSIS")
    print("=" * 60)

    test_data = splits['test']
    cont_raw = test_data['cont_contexts']  # standardized

    # Temperature is feature index 0 in continuous context
    temps = cont_raw[:, 0]  # standardized temperature

    # Define scenarios by percentile
    scenarios = {
        'cold': np.percentile(temps, 10),
        'mild': np.percentile(temps, 50),
        'hot':  np.percentile(temps, 90),
    }

    cont_means = np.array(norm_params['cont_means'])
    cont_stds = np.array(norm_params['cont_stds'])

    scenario_results = {}

    for scenario_name, temp_threshold in scenarios.items():
        print(f"\n--- Scenario: {scenario_name} (standardized temp ~ {temp_threshold:.2f}) ---")

        # Find real data near this temperature
        if scenario_name == 'cold':
            mask = temps <= np.percentile(temps, 20)
        elif scenario_name == 'hot':
            mask = temps >= np.percentile(temps, 80)
        else:
            mask = (temps >= np.percentile(temps, 40)) & (temps <= np.percentile(temps, 60))

        if mask.sum() < 10:
            print("  Too few samples, skipping.")
            continue

        real_scenario = test_data['trajectories'][mask]
        cat_scenario = test_data['cat_contexts'][mask]
        cont_scenario = test_data['cont_contexts'][mask]

        # Raw temperature for display
        raw_temp = cont_scenario[:, 0] * cont_stds[0] + cont_means[0]
        print(f"  Real samples: {mask.sum()}, temp range: "
              f"[{raw_temp.min():.1f}, {raw_temp.max():.1f}] deg")

        n_gen = min(len(cat_scenario), 200)
        gen = generate_llm_samples(
            model, tokenizer,
            cat_scenario[:n_gen], cont_scenario[:n_gen],
            device
        )

        metrics = evaluate_all(
            real_scenario[:n_gen], gen, verbose=False
        )

        scenario_results[scenario_name] = {
            'n_samples': int(mask.sum()),
            'temp_range_raw': [float(raw_temp.min()), float(raw_temp.max())],
            'metrics': {k: to_py(v) for k, v in metrics.items()},
            'real_mean_profile': real_scenario[:n_gen].mean(axis=0).tolist(),
            'gen_mean_profile': gen.mean(axis=0).tolist(),
        }

        for k, v in metrics.items():
            print(f"  {k}: {v:.6f}")

    return scenario_results


# ============================================================
# Visualization
# ============================================================

def plot_training_curves(train_losses, val_losses, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label='Train')
    if val_losses:
        ax.plot(val_losses, label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_gan_losses(g_losses, d_losses, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(g_losses, label='Generator')
    ax.plot(d_losses, label='Discriminator')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Conditional GAN Training'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_daily_profiles(real, gen_llm, gen_gan, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    hours = np.arange(24)
    for data, label, color, ls in [
        (real, 'Real', 'blue', '-'),
        (gen_llm, 'LLM', 'red', '--'),
        (gen_gan, 'GAN', 'green', '-.'),
    ]:
        mean = data.mean(axis=0)
        std = data.std(axis=0)
        ax.plot(hours, mean, color=color, linestyle=ls, linewidth=2, label=label)
        ax.fill_between(hours, mean - std, mean + std, alpha=0.1, color=color)
    ax.set_xlabel('Hour of Day'); ax.set_ylabel('Normalized Load')
    ax.set_title('Average Daily Load Profile'); ax.legend()
    ax.grid(True, alpha=0.3); ax.set_xticks(range(0, 24, 3))
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_sample_trajectories(real, gen_llm, gen_gan, save_path, n=5):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    hours = np.arange(24)
    for ax, data, title in zip(axes, [real, gen_llm, gen_gan],
                                ['Real', 'LLM Generated', 'GAN Generated']):
        idx = np.random.choice(len(data), min(n, len(data)), replace=False)
        for i in idx:
            ax.plot(hours, data[i], alpha=0.7)
        ax.set_xlabel('Hour'); ax.set_title(title); ax.grid(True, alpha=0.3)
        ax.set_xticks(range(0, 24, 6))
    axes[0].set_ylabel('Normalized Load')
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_distributions(real, gen_llm, gen_gan, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for data, label, color in [(real, 'Real', 'blue'),
                                (gen_llm, 'LLM', 'red'),
                                (gen_gan, 'GAN', 'green')]:
        ax.hist(data.flatten(), bins=50, alpha=0.4, density=True,
                label=label, color=color)
    ax.set_xlabel('Normalized Load'); ax.set_ylabel('Density')
    ax.set_title('Marginal Distribution'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_autocorrelation(real, gen_llm, gen_gan, save_path):
    from metrics import compute_autocorrelation
    fig, ax = plt.subplots(figsize=(8, 5))
    max_lag = 12
    lags = np.arange(max_lag)
    for data, label, color, marker in [
        (real, 'Real', 'blue', 'o'),
        (gen_llm, 'LLM', 'red', 's'),
        (gen_gan, 'GAN', 'green', '^'),
    ]:
        acf = compute_autocorrelation(data, max_lag)
        ax.plot(lags, acf, color=color, marker=marker, markersize=4, label=label)
    ax.set_xlabel('Lag (hours)'); ax.set_ylabel('Autocorrelation')
    ax.set_title('Autocorrelation Comparison'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_weather_scenarios(scenario_results, save_path):
    """Plot mean profiles for different weather scenarios."""
    fig, ax = plt.subplots(figsize=(10, 6))
    hours = np.arange(24)
    colors = {'cold': 'blue', 'mild': 'gray', 'hot': 'red'}

    for scenario, data in scenario_results.items():
        real_profile = np.array(data['real_mean_profile'])
        gen_profile = np.array(data['gen_mean_profile'])
        color = colors.get(scenario, 'black')
        temp_range = data['temp_range_raw']

        ax.plot(hours, real_profile, color=color, linewidth=2,
                label=f'{scenario.capitalize()} Real ({temp_range[0]:.0f}-{temp_range[1]:.0f} deg)')
        ax.plot(hours, gen_profile, color=color, linewidth=2, linestyle='--',
                label=f'{scenario.capitalize()} LLM Gen')

    ax.set_xlabel('Hour of Day'); ax.set_ylabel('Normalized Load')
    ax.set_title('Weather-Conditioned Load Profiles: Real vs LLM Generated')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3); ax.set_xticks(range(0, 24, 3))
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"  Saved: {save_path}")


def plot_ablation_results(ablation_results, save_path):
    """Bar chart comparing ablation modes across key metrics."""
    modes = list(ablation_results.keys())
    metric_keys = ['mmd', 'wasserstein', 'acf_error', 'profile_rmse', 'coverage']

    fig, axes = plt.subplots(1, len(metric_keys), figsize=(18, 4))
    x = np.arange(len(modes))

    for ax, mkey in zip(axes, metric_keys):
        values = [ablation_results[m]['metrics'].get(mkey, 0) for m in modes]
        bars = ax.bar(x, values, color=['#2196F3', '#4CAF50', '#FF9800', '#F44336'])
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', '\n') for m in modes], fontsize=7)
        ax.set_title(mkey, fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Context Ablation Study', fontsize=12, y=1.02)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {save_path}")


# ============================================================
# Main Pipeline
# ============================================================

def main():
    set_seed()
    device = get_device()
    print(f"Device: {device}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    # ========== Step 1: Data ==========
    print("\n" + "=" * 60)
    print("Step 1: Data Preparation")
    print("=" * 60)

    loaders, splits, norm_params, zone_id_map = prepare_data(
        batch_size=BATCH_SIZE, holdout_iso=HOLDOUT_ISO
    )

    with open(os.path.join(RESULTS_DIR, 'norm_params.json'), 'w') as f:
        json.dump(to_py(norm_params), f, indent=2)

    tokenizer = LoadTokenizer(num_bins=NUM_BINS)
    print(f"\nTokenizer: {NUM_BINS} bins, "
          f"max error: {tokenizer.quantization_error_bound():.6f}")

    # ========== Step 2: Train LLM (full context) ==========
    print("\n" + "=" * 60)
    print("Step 2: Training LLM (Full Context)")
    print("=" * 60)

    llm = LoadLLM()
    llm.set_ablation_mode(ABLATION_MODES["full_context"])
    print(f"LLM Parameters: {llm.count_parameters():,}")

    t0 = time.time()
    llm_train, llm_val = train_llm(llm, tokenizer, loaders, device)
    llm_time = time.time() - t0
    print(f"LLM Training Time: {llm_time:.1f}s")

    plot_training_curves(llm_train, llm_val, 'LLM Training (Full Context)',
                         os.path.join(RESULTS_DIR, 'llm_training_loss.png'))

    # ========== Step 3: Train GAN (full context) ==========
    print("\n" + "=" * 60)
    print("Step 3: Training GAN (Full Context)")
    print("=" * 60)

    gan = ConditionalGAN()
    gan.set_ablation_mode(ABLATION_MODES["full_context"])
    g_p, d_p = gan.count_parameters()
    print(f"GAN: Generator={g_p:,}, Discriminator={d_p:,}")

    t0 = time.time()
    g_losses, d_losses = train_gan(gan, loaders, device)
    gan_time = time.time() - t0
    print(f"GAN Training Time: {gan_time:.1f}s")

    plot_gan_losses(g_losses, d_losses,
                    os.path.join(RESULTS_DIR, 'gan_training_loss.png'))

    # ========== Step 4: Generate & Evaluate ==========
    print("\n" + "=" * 60)
    print("Step 4: Generation & Evaluation")
    print("=" * 60)

    test_data = splits['test']
    n_gen = min(NUM_GENERATE, len(test_data['trajectories']))
    real_eval = test_data['trajectories'][:n_gen]
    cat_eval = test_data['cat_contexts'][:n_gen]
    cont_eval = test_data['cont_contexts'][:n_gen]

    print(f"\nGenerating {n_gen} LLM samples...")
    t0 = time.time()
    gen_llm = generate_llm_samples(llm, tokenizer, cat_eval, cont_eval, device)
    llm_gen_time = time.time() - t0

    print(f"Generating {n_gen} GAN samples...")
    t0 = time.time()
    gen_gan = generate_gan_samples(gan, cat_eval, cont_eval, device)
    gan_gen_time = time.time() - t0

    print("\n--- LLM Evaluation ---")
    llm_metrics = evaluate_all(real_eval, gen_llm, cat_eval, cat_eval)

    print("\n--- GAN Evaluation ---")
    gan_metrics = evaluate_all(real_eval, gen_gan, cat_eval, cat_eval)

    # Per-season evaluation
    print("\n--- Per-Season Evaluation (LLM) ---")
    llm_season = evaluate_per_regime(real_eval, gen_llm, cat_eval, cat_eval,
                                      regime_column=1)
    print("\n--- Per-Season Evaluation (GAN) ---")
    gan_season = evaluate_per_regime(real_eval, gen_gan, cat_eval, cat_eval,
                                      regime_column=1)

    # ========== Step 5: Cross-Zone Evaluation ==========
    cross_zone = run_cross_zone_eval(llm, tokenizer, gan, splits, device)

    # ========== Step 6: Weather Scenario Analysis ==========
    scenario_results = run_weather_scenario_analysis(
        llm, tokenizer, splits, device, norm_params
    )

    # ========== Step 7: Ablation Study ==========
    ablation_results = run_ablation_study(loaders, splits, tokenizer, device)

    # ========== Step 8: Plots ==========
    print("\n" + "=" * 60)
    print("Step 8: Generating Plots")
    print("=" * 60)

    plot_daily_profiles(real_eval, gen_llm, gen_gan,
                        os.path.join(RESULTS_DIR, 'daily_profiles.png'))
    plot_sample_trajectories(real_eval, gen_llm, gen_gan,
                              os.path.join(RESULTS_DIR, 'sample_trajectories.png'))
    plot_distributions(real_eval, gen_llm, gen_gan,
                       os.path.join(RESULTS_DIR, 'distributions.png'))
    plot_autocorrelation(real_eval, gen_llm, gen_gan,
                         os.path.join(RESULTS_DIR, 'autocorrelation.png'))

    if scenario_results:
        plot_weather_scenarios(scenario_results,
                               os.path.join(RESULTS_DIR, 'weather_scenarios.png'))
    if ablation_results:
        plot_ablation_results(ablation_results,
                               os.path.join(RESULTS_DIR, 'ablation_study.png'))

    # ========== Step 9: Save All Results ==========
    print("\n" + "=" * 60)
    print("Step 9: Saving Results")
    print("=" * 60)

    all_results = {
        'llm_metrics': to_py(llm_metrics),
        'gan_metrics': to_py(gan_metrics),
        'llm_per_season': to_py(llm_season),
        'gan_per_season': to_py(gan_season),
        'cross_zone': to_py(cross_zone) if cross_zone else None,
        'weather_scenarios': to_py(scenario_results),
        'ablation': to_py(ablation_results),
        'timing': {
            'llm_train_time': llm_time,
            'gan_train_time': gan_time,
            'llm_gen_time': llm_gen_time,
            'gan_gen_time': gan_gen_time,
        },
        'model_sizes': {
            'llm_params': llm.count_parameters(),
            'gan_g_params': g_p,
            'gan_d_params': d_p,
        },
        'config': {
            'num_bins': NUM_BINS,
            'seq_len': SEQ_LEN,
            'llm_embed_dim': LLM_EMBED_DIM,
            'llm_num_layers': LLM_NUM_LAYERS,
            'llm_epochs': LLM_EPOCHS,
            'gan_epochs': GAN_EPOCHS,
            'batch_size': BATCH_SIZE,
            'temperature': TEMPERATURE,
            'top_p': TOP_P,
            'holdout_iso': HOLDOUT_ISO,
            'num_zones': len(zone_id_map),
        }
    }

    with open(os.path.join(RESULTS_DIR, 'results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {os.path.join(RESULTS_DIR, 'results.json')}")

    # ========== Summary ==========
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print(f"\n{'Metric':<25} {'LLM':>12} {'GAN':>12}")
    print("-" * 50)
    for key in ['mmd', 'wasserstein', 'acf_error', 'profile_rmse',
                'coverage', 'variance_ratio']:
        lv = llm_metrics.get(key, 0)
        gv = gan_metrics.get(key, 0)
        print(f"{key:<25} {lv:>12.6f} {gv:>12.6f}")

    if cross_zone:
        print(f"\nCross-zone ({HOLDOUT_ISO}):")
        for key in ['mmd', 'profile_rmse']:
            lv = cross_zone['llm'].get(key, 0)
            gv = cross_zone['gan'].get(key, 0)
            print(f"  {key:<23} {lv:>12.6f} {gv:>12.6f}")

    print(f"\nAblation (LLM val loss):")
    for mode, data in ablation_results.items():
        print(f"  {mode:<25} val_loss={data['best_val_loss']:.4f}  "
              f"mmd={data['metrics']['mmd']:.6f}  "
              f"acf_err={data['metrics']['acf_error']:.6f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
