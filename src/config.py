"""
Configuration for the residential load generation project.
Multi-modal weather-conditioned generative modeling.
"""
import os
import glob

# Paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
CHECKPOINTS_DIR = os.path.join(PROJECT_DIR, "checkpoints")

# Auto-discover all zone CSV files in data directory
def discover_data_files(data_dir=DATA_DIR):
    """Find all zone CSV files in the data directory."""
    pattern = os.path.join(data_dir, "*_zone_*.csv")
    files = sorted(glob.glob(pattern))
    return [os.path.basename(f) for f in files]

# Data settings
RESAMPLE_FREQ = "1h"       # Resample minute-level data to hourly
SEQ_LEN = 24               # T = 24 (one day, hourly resolution)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Tokenization
NUM_BINS = 128              # K: number of quantization bins

# --- Context feature dimensions ---
# Categorical features
NUM_DAY_TYPES = 2            # weekday=0, weekend=1
NUM_SEASONS = 4              # 1=winter, 2=spring, 3=summer, 4=fall
NUM_MONTHS = 12              # 1-12
MAX_NUM_ZONES = 70           # upper bound on zone IDs (66 zones + margin)

# Continuous weather/renewable context features (per day)
# [temp_mean, temp_range, humidity_mean, wind_speed_mean,
#  ghi_daily_total, dew_point_mean, solar_power_mean, wind_power_mean]
NUM_CONTINUOUS_FEATURES = 8

# --- Model hyperparameters ---

# LLM Model (Decoder-Only Transformer)
LLM_EMBED_DIM = 128        # d: embedding dimension
LLM_NUM_HEADS = 4          # H: number of attention heads
LLM_NUM_LAYERS = 4         # L: number of transformer layers
LLM_FFN_DIM = 256          # feed-forward hidden dimension
LLM_DROPOUT = 0.1
LLM_CONTEXT_PROJ_DIM = 64  # hidden dim for continuous context MLP

# GAN Model (Conditional GAN)
GAN_LATENT_DIM = 64         # d_z: latent noise dimension
GAN_HIDDEN_DIM = 128        # hidden channel dimension
GAN_CONTEXT_PROJ_DIM = 64   # hidden dim for continuous context MLP

# Training
BATCH_SIZE = 128
LLM_LR = 3e-4
LLM_EPOCHS = 50
LLM_WARMUP_STEPS = 500

GAN_LR_G = 2e-4
GAN_LR_D = 2e-4
GAN_EPOCHS = 100
GAN_BETA1 = 0.5

# DDPM Model (Conditional Denoising Diffusion Probabilistic Model)
DDPM_TIMESTEPS = 200          # T: number of diffusion steps
DDPM_BETA_START = 1e-4        # linear noise schedule start
DDPM_BETA_END = 0.02          # linear noise schedule end
DDPM_HIDDEN_DIM = 96          # U-Net channel dimension
DDPM_CONTEXT_DIM = 64         # context embedding dimension
DDPM_EPOCHS = 100
DDPM_LR = 2e-4

# Sampling
TEMPERATURE = 1.0
TOP_P = 0.9                  # nucleus sampling threshold
NUM_GENERATE = 1000          # number of samples to generate for evaluation

# Cross-zone evaluation: hold out these ISOs for generalization test
HOLDOUT_ISO = "SPP"          # hold out SPP zones for cross-zone eval

# Random seed
SEED = 42

# Context ablation modes
# Each mode defines which context features are active
ABLATION_MODES = {
    "temporal_only":    {"day_type": True, "season": True, "month": False,
                         "zone_id": False, "weather": False, "renewable": False},
    "temporal_geo":     {"day_type": True, "season": True, "month": False,
                         "zone_id": True, "weather": False, "renewable": False},
    "temporal_weather": {"day_type": True, "season": True, "month": False,
                         "zone_id": False, "weather": True, "renewable": False},
    "full_context":     {"day_type": True, "season": True, "month": True,
                         "zone_id": True, "weather": True, "renewable": True},
}
