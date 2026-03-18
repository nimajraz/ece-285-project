"""
Data processing pipeline for PSML residential load data.
Extracts daily load trajectories with multi-modal context:
  - Categorical: day_type, season, month, zone_id
  - Continuous: daily weather summaries and renewable generation
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from config import (
    DATA_DIR, RESAMPLE_FREQ, SEQ_LEN,
    TRAIN_RATIO, VAL_RATIO, SEED,
    NUM_CONTINUOUS_FEATURES, discover_data_files, HOLDOUT_ISO
)


# ============================================================
# ISO and zone mapping
# ============================================================

# Map ISO names to integer IDs
ISO_TO_ID = {"CAISO": 0, "ERCOT": 1, "MISO": 2, "NYISO": 3, "PJM": 4, "SPP": 5}


def parse_zone_info(filename):
    """
    Parse zone filename to extract ISO and zone number.
    E.g. 'CAISO_zone_1_.csv' -> ('CAISO', 1)
         'CAISO_zone_1.csv'  -> ('CAISO', 1)
    """
    base = filename.replace('.csv', '').rstrip('_')
    parts = base.split('_zone_')
    iso = parts[0]
    zone_num = int(parts[1].rstrip('_'))
    return iso, zone_num


def get_season(month):
    """Map month (1-12) to season (1=winter, 2=spring, 3=summer, 4=fall)."""
    if month in [12, 1, 2]:
        return 1
    elif month in [3, 4, 5]:
        return 2
    elif month in [6, 7, 8]:
        return 3
    else:
        return 4


# ============================================================
# Data loading and feature extraction
# ============================================================

def extract_daily_context(df_day):
    """
    Extract continuous context features from a day of minute-level data.

    Returns a vector of NUM_CONTINUOUS_FEATURES values:
        [temp_mean, temp_range, humidity_mean, wind_speed_mean,
         ghi_daily_mean, dew_point_mean, solar_power_mean, wind_power_mean]
    """
    features = np.array([
        df_day['Temperature'].mean(),
        df_day['Temperature'].max() - df_day['Temperature'].min(),
        df_day['Relative Humidity'].mean(),
        df_day['Wind Speed'].mean(),
        df_day['GHI'].mean(),
        df_day['Dew Point'].mean(),
        df_day['solar_power'].mean(),
        df_day['wind_power'].mean(),
    ], dtype=np.float32)
    return features


def load_and_preprocess(data_dir=DATA_DIR, data_files=None,
                        resample_freq=RESAMPLE_FREQ, seq_len=SEQ_LEN):
    """
    Load PSML CSV files, resample to hourly, extract daily trajectories
    with full multi-modal context.

    Returns:
        trajectories: (N, T) daily load trajectories
        cat_contexts:  (N, 4) categorical [day_type, season, month, zone_id]
        cont_contexts: (N, C) continuous weather/renewable features
        zone_names:    (N,) string zone name for each trajectory
    """
    if data_files is None:
        data_files = discover_data_files(data_dir)

    if not data_files:
        raise FileNotFoundError(f"No zone CSV files found in {data_dir}. "
                                f"Run download_data.py first.")

    # Build a global zone_id mapping
    zone_id_map = {}
    zone_counter = 0
    for fname in sorted(data_files):
        iso, zone_num = parse_zone_info(fname)
        key = f"{iso}_zone_{zone_num}"
        if key not in zone_id_map:
            zone_id_map[key] = zone_counter
            zone_counter += 1

    all_trajectories = []
    all_cat_contexts = []
    all_cont_contexts = []
    all_zone_names = []

    for fname in sorted(data_files):
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f"  Warning: {fpath} not found, skipping.")
            continue

        iso, zone_num = parse_zone_info(fname)
        zone_key = f"{iso}_zone_{zone_num}"
        zone_id = zone_id_map[zone_key]

        print(f"  Loading {fname} (zone_id={zone_id})...")
        df = pd.read_csv(fpath, parse_dates=["time"])
        df = df.set_index("time")

        # Resample load to hourly
        load_hourly = df["load_power"].resample(resample_freq).mean().dropna()

        # Group by date for daily extraction
        dates = load_hourly.index.date
        unique_dates = np.unique(dates)

        for date in unique_dates:
            mask = dates == date
            day_load = load_hourly[mask].values

            if len(day_load) != seq_len:
                continue

            if np.any(np.isnan(day_load)) or np.any(day_load < 0):
                continue

            # Extract continuous context from original minute-level data
            day_start = pd.Timestamp(date)
            day_end = day_start + pd.Timedelta(days=1)
            df_day = df.loc[day_start:day_end]

            if len(df_day) < 100:  # skip days with too little data
                continue

            cont_features = extract_daily_context(df_day)
            if np.any(np.isnan(cont_features)):
                continue

            # Categorical context
            dt = pd.Timestamp(date)
            day_type = 1 if dt.weekday() >= 5 else 0
            season = get_season(dt.month)
            month = dt.month

            all_trajectories.append(day_load)
            all_cat_contexts.append([day_type, season, month, zone_id])
            all_cont_contexts.append(cont_features)
            all_zone_names.append(zone_key)

    trajectories = np.array(all_trajectories, dtype=np.float32)
    cat_contexts = np.array(all_cat_contexts, dtype=np.int64)
    cont_contexts = np.array(all_cont_contexts, dtype=np.float32)
    zone_names = np.array(all_zone_names)

    print(f"\nTotal daily trajectories: {len(trajectories)}")
    print(f"  Trajectory shape: {trajectories.shape}")
    print(f"  Load range: [{trajectories.min():.4f}, {trajectories.max():.4f}]")
    print(f"  Zones: {len(zone_id_map)}")
    print(f"  Continuous context shape: {cont_contexts.shape}")
    print(f"  Continuous feature ranges:")
    feat_names = ['temp_mean', 'temp_range', 'humidity', 'wind_speed',
                  'ghi_mean', 'dew_point', 'solar_pow', 'wind_pow']
    for i, name in enumerate(feat_names):
        print(f"    {name}: [{cont_contexts[:, i].min():.2f}, "
              f"{cont_contexts[:, i].max():.2f}], "
              f"mean={cont_contexts[:, i].mean():.2f}")

    return trajectories, cat_contexts, cont_contexts, zone_names, zone_id_map


# ============================================================
# Normalization
# ============================================================

def normalize_data(trajectories, x_min=None, x_max=None):
    """Apply global min-max normalization to [0, 1]."""
    if x_min is None:
        x_min = trajectories.min()
    if x_max is None:
        x_max = trajectories.max()
    normalized = (trajectories - x_min) / (x_max - x_min + 1e-8)
    normalized = np.clip(normalized, 0.0, 1.0)
    return normalized, x_min, x_max


def normalize_continuous_context(cont_contexts, means=None, stds=None):
    """Standardize continuous features to zero mean, unit variance."""
    if means is None:
        means = cont_contexts.mean(axis=0)
    if stds is None:
        stds = cont_contexts.std(axis=0)
        stds = np.where(stds < 1e-8, 1.0, stds)  # avoid division by zero
    normalized = (cont_contexts - means) / stds
    return normalized, means, stds


def denormalize_data(normalized, x_min, x_max):
    """Inverse of normalize_data."""
    return normalized * (x_max - x_min) + x_min


# ============================================================
# Train/val/test splitting
# ============================================================

def split_data(trajectories, cat_contexts, cont_contexts, zone_names,
               train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=SEED,
               holdout_iso=None):
    """
    Split data into train/val/test sets.
    Optionally hold out entire ISO region(s) for cross-zone evaluation.

    Returns:
        splits: dict with 'train', 'val', 'test' (and optionally 'holdout')
    """
    np.random.seed(seed)

    holdout_mask = np.zeros(len(trajectories), dtype=bool)
    if holdout_iso:
        for i, zn in enumerate(zone_names):
            if zn.startswith(holdout_iso):
                holdout_mask[i] = True

    # Main data (non-holdout)
    main_indices = np.where(~holdout_mask)[0]
    n_main = len(main_indices)
    perm = np.random.permutation(n_main)
    main_indices = main_indices[perm]

    n_train = int(n_main * train_ratio)
    n_val = int(n_main * val_ratio)

    train_idx = main_indices[:n_train]
    val_idx = main_indices[n_train:n_train + n_val]
    test_idx = main_indices[n_train + n_val:]

    splits = {}
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        splits[name] = {
            "trajectories": trajectories[idx],
            "cat_contexts": cat_contexts[idx],
            "cont_contexts": cont_contexts[idx],
            "zone_names": zone_names[idx],
        }
        print(f"  {name}: {len(idx)} trajectories")

    if holdout_iso:
        holdout_idx = np.where(holdout_mask)[0]
        splits["holdout"] = {
            "trajectories": trajectories[holdout_idx],
            "cat_contexts": cat_contexts[holdout_idx],
            "cont_contexts": cont_contexts[holdout_idx],
            "zone_names": zone_names[holdout_idx],
        }
        print(f"  holdout ({holdout_iso}): {len(holdout_idx)} trajectories")

    return splits


# ============================================================
# PyTorch Dataset and DataLoader
# ============================================================

class LoadTrajectoryDataset(Dataset):
    """PyTorch Dataset with multi-modal context."""

    def __init__(self, trajectories, cat_contexts, cont_contexts):
        self.trajectories = torch.tensor(trajectories, dtype=torch.float32)
        self.cat_contexts = torch.tensor(cat_contexts, dtype=torch.long)
        self.cont_contexts = torch.tensor(cont_contexts, dtype=torch.float32)

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        return (self.trajectories[idx],
                self.cat_contexts[idx],
                self.cont_contexts[idx])


def create_dataloaders(splits, batch_size=128):
    """Create PyTorch DataLoaders for each split."""
    loaders = {}
    for name, data in splits.items():
        dataset = LoadTrajectoryDataset(
            data["trajectories"],
            data["cat_contexts"],
            data["cont_contexts"],
        )
        shuffle = (name == "train")
        loaders[name] = DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=0, pin_memory=False
        )
    return loaders


# ============================================================
# Full pipeline
# ============================================================

def prepare_data(data_dir=DATA_DIR, data_files=None, batch_size=128,
                 holdout_iso=HOLDOUT_ISO):
    """
    Full data preparation pipeline.

    Returns:
        loaders: dict of DataLoaders
        splits: dict of split data (with normalized trajectories and contexts)
        norm_params: dict with x_min, x_max, cont_means, cont_stds
        zone_id_map: dict mapping zone name -> integer id
    """
    # Load and preprocess
    trajectories, cat_contexts, cont_contexts, zone_names, zone_id_map = \
        load_and_preprocess(data_dir, data_files)

    # Split (before normalization, so we use train stats)
    splits = split_data(trajectories, cat_contexts, cont_contexts,
                        zone_names, holdout_iso=holdout_iso)

    # Normalize trajectories using training set statistics
    train_traj = splits["train"]["trajectories"]
    _, x_min, x_max = normalize_data(train_traj)

    for name in splits:
        splits[name]["trajectories"], _, _ = normalize_data(
            splits[name]["trajectories"], x_min, x_max
        )

    # Keep raw continuous context for evaluation (e.g. weather scenario percentiles)
    for name in splits:
        splits[name]["cont_contexts_raw"] = splits[name]["cont_contexts"].copy()

    # Normalize continuous context using training set statistics
    train_cont = splits["train"]["cont_contexts"]
    _, cont_means, cont_stds = normalize_continuous_context(train_cont)

    for name in splits:
        splits[name]["cont_contexts"], _, _ = normalize_continuous_context(
            splits[name]["cont_contexts"], cont_means, cont_stds
        )

    # Create dataloaders
    loaders = create_dataloaders(splits, batch_size)

    norm_params = {
        'x_min': float(x_min),
        'x_max': float(x_max),
        'cont_means': cont_means.tolist(),
        'cont_stds': cont_stds.tolist(),
    }

    print(f"\nNormalization: x_min={x_min:.4f}, x_max={x_max:.4f}")
    print(f"Train batches: {len(loaders['train'])}")
    print(f"Num zones: {len(zone_id_map)}")

    return loaders, splits, norm_params, zone_id_map


if __name__ == "__main__":
    loaders, splits, norm_params, zone_id_map = prepare_data()

    for batch_traj, batch_cat, batch_cont in loaders["train"]:
        print(f"\nBatch trajectories: {batch_traj.shape}")
        print(f"Batch cat contexts: {batch_cat.shape}")
        print(f"Batch cont contexts: {batch_cont.shape}")
        print(f"  day_types: {batch_cat[:, 0].unique().tolist()}")
        print(f"  seasons: {batch_cat[:, 1].unique().tolist()}")
        print(f"  months: {batch_cat[:, 2].unique().tolist()}")
        print(f"  zone_ids: {batch_cat[:, 3].unique().tolist()[:5]}...")
        break
