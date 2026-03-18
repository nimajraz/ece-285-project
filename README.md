# Weather-Conditioned Generative Modeling of Residential Load with LLMs

Decoder-only transformer with **weather-aware attention** for synthetic residential electricity load generation, compared to conditional GAN and DDPM baselines.

## Setup

```bash
pip install -r requirements.txt
```

Optional (for downloading real PSML data). The Zenodo ZIP uses Deflate64 compression, so you need:

```bash
pip install remotezip zipfile-inflate64
```

If partial download fails with "compression method not supported", the script will try a fallback that downloads the full ZIP (~5 GB) and extracts the 66 files. For that fallback you also need:

```bash
pip install requests
```

## Data

- **Real PSML**: 66 zones, 6 U.S. ISOs, minute-level load and weather (Zenodo). Run once:
  ```bash
  python3 download_data.py
  ```
  This populates `data/` with zone CSV files.

- **Synthetic**: If `data/` is empty or you pass `--synthetic`, the script generates in-memory synthetic load data (no download). Useful for quick runs or CI.

## Run the main experiment

**With real PSML** (after `download_data.py`):

```bash
python3 run_weather_attn_ablation.py
```

**Synthetic only** (no data download):

```bash
python3 run_weather_attn_ablation.py --synthetic
```

**Options:**

- `--synthetic` — use synthetic data even if `data/` has CSVs.
- `--data-dir PATH` — path to directory containing PSML zone CSVs (default: `./data`).
- `--synthetic-days N` — number of synthetic days when using `--synthetic` (default: 3000).

Outputs:

- `results/weather_attn_ablation.json` — metrics for LLM (base), LLM+weather-aware attention, DDPM, GAN. Includes `_meta.data_source` (`psml_real` or `synthetic`), train/val/test counts, and when using real PSML data a `cross_zone` block with metrics on held-out SPP zones (for the paper’s cross-zone generalization table).
- `results/per_season_profiles.png` — per-season mean ± std profiles.
- `checkpoints/` — best model checkpoints per run.

## Plot real PSML data (no models)

After downloading PSML, you can generate figures that show only the **real** data distribution and profiles:

```bash
python3 scripts/plot_real_data.py
```

This saves: `results/real_mean_profile.png`, `results/real_distribution.png`, `results/real_autocorrelation.png`, `results/real_sample_days.png`, `results/real_per_season_profiles.png`.

## Reproducibility

- Seed is fixed in code (`config.SEED = 42`). For identical results, use the same data source and the same `--synthetic-days` when using synthetic data.
- Results JSON records whether each run used **psml_real** or **synthetic** and the split sizes, so you can match paper claims to the correct data setting.

## Running on AWS (GPU, 1–3 h)

To run on an instance with GPU (SageMaker Studio or EC2), see **[docs/AWS_RUN.md](docs/AWS_RUN.md)**. Summary:

- **SageMaker:** Open Studio → Terminal or Notebook → clone/upload project → run `./scripts/run_aws.sh`.
- **EC2:** Launch a `g4dn.xlarge` (or similar), SSH in, clone repo, run `./scripts/run_aws.sh`.
- Use `USE_SYNTHETIC=1 ./scripts/run_aws.sh` to skip PSML download and use synthetic data only.

## Project structure

- `src/` — models (LLM, GAN, DDPM), training, data loading, metrics, config.
- `run_weather_attn_ablation.py` — main script: train 4 models, evaluate, save results and figures.
- `scripts/run_aws.sh` — one-shot script for AWS (install deps, download data, run experiment).
- `download_data.py` — fetch PSML zone CSVs from Zenodo.
- `docs/AWS_RUN.md` — step-by-step AWS (SageMaker + EC2).
- `docs/IMPROVEMENTS.md` — model improvement ideas and what makes sense for this dataset.
- `neurips_2025.tex` — paper (NeurIPS 2025 format).
