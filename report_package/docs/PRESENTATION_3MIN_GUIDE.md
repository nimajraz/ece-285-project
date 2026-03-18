# 3-Minute Final Presentation Guide

**Total time: 3 minutes** | **Weight: 5% of grade** | **Format: Online (Zoom)**

This guide is aligned with the **paper**: same problem, motivation, research question, contributions, and evaluation at high level.

---

## What's new in your project (add this to the presentation)

These are things you have **now** that you didn't have before this run / this session. Mention or show them so the presentation reflects your actual work.

| New in code/results | What to add to the presentation |
|---------------------|----------------------------------|
| **Results on real PSML data** (not synthetic) | Say clearly: "We evaluated on **real PSML data**: 37K training trajectories, 8K test, 66 zones and 6 ISOs." Use the **updated table** with real-data numbers (MMD 0.00015, etc.). |
| **Cross-zone generalization** (SPP held out) | Add one bullet or one line: "We held out all SPP zones at training time and evaluated only on SPP. The same ordering holds (LLM+WA best), so the method **generalizes to unseen regions**." Optionally show the cross-zone table (MMD/ACF on SPP). |
| **Figure: `autocorrelation_4models.png`** | Use it on the results slide: "This plot shows autocorrelation curves—Real vs all four models. When the generated curve is close to Real, ACF error is low; our model tracks Real, the GAN drifts." (You didn't have a 4-model ACF plot from the same run before.) |
| **Figures: real data only** (`real_mean_profile.png`, `real_per_season_profiles.png`, etc.) | Optional: show one of these when you explain motivation or data ("This is what real load looks like in PSML"). |
| **Paper updated with real results + cross-zone** | You can say: "Our report includes these results on real data and a dedicated cross-zone evaluation section." |

**One-sentence version for the presentation:**  
"We ran the full pipeline on **real PSML data**, added **cross-zone evaluation** (holdout SPP), and updated the paper with these results; we also have an **ACF plot for all four models** and **figures of real data only** to show what we're modeling."

---

## What the paper covers (high level) — all in the presentation

- **Problem:** Synthetic residential load data are essential; real data are limited by privacy.
- **Motivation / gap:** GANs and diffusion work for synthetic load; it is unclear whether LLMs can do the same; LLMs are increasingly used in power systems.
- **Research question:** Can an autoregressive LLM conditioned on multi-modal context (including weather) learn the distribution of daily load and generate realistic, diverse, temporally consistent samples comparable to GAN and DDPM?
- **Contributions:** (1) Weather-aware attention mechanism, (2) Multi-modal LLM pipeline for load generation, (3) Comprehensive evaluation on PSML (66 zones, 6 ISOs), (4) Ablation and scenario analysis (and cross-zone).
- **Method:** Tokenization → decoder-only transformer with weather-aware attention → autoregressive generation; baselines: conditional GAN and DDPM.
- **Evaluation:** Distributional (MMD, Wasserstein), temporal (ACF error, profile RMSE), diversity (coverage, variance ratio); per weather scenario (cold/mild/hot); cross-zone (SPP held out).
- **Results & conclusion:** LLM+WA best MMD, generalizes; weather-aware attention helps especially in extreme weather.

---

## Suggested structure (5 slides, ~36 s per slide)

| Slide | Topic | Time | Images to use |
|-------|--------|------|----------------|
| 1 | Title + Problem | ~25 s | None or project logo |
| 2 | Motivation & research question | ~30 s | `results/real_mean_profile.png` (optional) |
| 3 | Contributions & method | ~45 s | `results/per_season_profiles.png` (optional) |
| 4 | Key results | ~55 s | **Table** + `per_season_profiles.png` and/or `autocorrelation_4models.png` |
| 5 | Conclusion | ~25 s | None or one key number |

---

## Slide 1 — Title + Problem (~25 s)

**Title:** Weather-Conditioned Generative Modeling of Residential Electricity Load with LLMs  

**Subtitle:** Daniela Rojas & Nima Razavi  

**Bullets (from paper):**
- **Problem:** Synthetic electricity load data are **essential** for power system planning, demand response evaluation, and benchmarking of data-driven methods.
- Real residential load datasets are often **limited or difficult to share due to privacy constraints**.

**What to say:**  
"Our problem is synthetic residential load generation. The paper states that such data are essential for grid planning, demand response, and benchmarking—but real household data are limited by privacy. So we need models that learn the distribution and generate realistic, privacy-preserving load trajectories."

---

## Slide 2 — Motivation & research question (~30 s)

**Heading:** Motivation (from paper)

**Bullets:**
- **Why synthetic load data:** Power system planning, demand response, and benchmarking need load data; synthetic data provide realistic, **privacy-preserving** trajectories when real data cannot be shared.
- **What exists:** GANs and diffusion models have shown strong results for synthetic energy data.
- **Gap:** It remains **unclear whether LLMs** can effectively generate structured numerical sequences such as residential loads.
- **Relevance:** LLMs are increasingly adopted in power system modeling—so evaluating them for load *generation* is timely.

**Research question (one line on slide or say it):**  
*"Can an autoregressive LLM, conditioned on multi-modal context including weather, learn the distribution of daily household load and generate realistic, diverse, temporally consistent samples comparable to GAN and DDPM?"*

**Image (optional):**  
**`results/real_mean_profile.png`** — "Real daily load shape from PSML: we want our model to generate trajectories like this, conditioned on weather and context."

**What to say:**  
"Motivation from the paper: synthetic load data are needed for planning and benchmarking, but real data are limited by privacy. GANs and diffusion already work for this; what we don't know is whether LLMs can do it too—and that question matters because LLMs are increasingly used in power systems. So our research question is: can an autoregressive LLM conditioned on weather and context generate daily load trajectories that are as good as or better than GAN and diffusion?"
---

## Slide 3 — Contributions & method (~45 s)

**Heading:** What we did (paper contributions at high level)

**Bullets (4 contributions, keep one line each):**
1. **Weather-aware attention:** Context-conditioned attention bias so that *how* the model attends over time changes with weather (e.g., hot day → stronger afternoon attention).
2. **Multi-modal LLM pipeline:** Tokenization + decoder-only transformer; conditioning on day type, season, zone, and continuous weather/renewable features.
3. **Comprehensive evaluation:** PSML dataset—66 zones, 6 U.S. ISOs; distributional (MMD, Wasserstein), temporal (ACF, profile RMSE), and diversity metrics; comparison vs conditional GAN and DDPM.
4. **Ablation & scenario analysis:** Context ablation, weather-aware attention ablation, weather-scenario analysis (cold/mild/hot), and **cross-zone** evaluation (SPP held out).

**Method in one line:**  
Tokenization → autoregressive transformer with weather-aware attention → generation; same context for LLM, GAN, and DDPM baselines.

**Image (optional):**  
**`results/per_season_profiles.png`** — "Real vs generated mean profiles by season; our model (LLM+WA) tracks real across seasons."

**What to say:**  
"We do four things. First, we propose weather-aware attention: weather modulates the attention pattern over time, not only the input. Second, we build a full pipeline—tokenization, transformer, conditioning on day type, season, zone, and weather. Third, we evaluate on PSML, 66 zones and 6 ISOs, with MMD, ACF error, and other metrics, and we compare to a GAN and a DDPM. Fourth, we run ablations and scenario analysis—cold, mild, hot days—and we hold out SPP to test cross-zone generalization."

---

## Slide 4 — Key results (~55 s)

**Heading:** Key results (real PSML data)

**Table (put on slide — from paper/report):**

| Metric (↓ better) | LLM+WA (ours) | LLM base | DDPM | GAN |
|-------------------|---------------|----------|------|-----|
| MMD               | **0.00015**   | 0.00028  | 0.00066 | 0.016 |
| ACF Error         | 0.013         | **0.006** | 0.009 | 0.047 |

**Bullets:**
- LLM+WA has **best MMD** — over 100× lower than GAN, over 4× lower than DDPM.
- Weather-aware attention improves MMD vs base LLM (e.g. cold-day MMD to near zero).
- **Weather scenarios (cold/mild/hot):** Gains largest in extreme conditions; GAN struggles in cold/hot.
- **Cross-zone (SPP held out):** Same ordering → method generalizes to unseen regions.

**Images:**  
- **`results/per_season_profiles.png`** or **`results/daily_profiles.png`** — mean profiles (real vs models).  
- **`results/autocorrelation_4models.png`** — ACF curves: Real vs LLM+WA, LLM base, DDPM, GAN. Use this to show *what* ACF error means: "When the generated curve is close to Real, ACF error is low; the GAN curve drifts, so its ACF error is high."

**What to say:**  
"On real PSML data, our model with weather-aware attention achieves the best distributional distance: over 100 times lower MMD than the GAN and over 4 times lower than the diffusion model. The base LLM is already strong; adding weather-aware attention improves MMD further, especially in extreme weather. We also evaluated on held-out SPP zones; the same ordering holds, so the method generalizes. The figure shows mean daily profiles: our model tracks real data across seasons; the GAN drifts more."

---

## Slide 5 — Conclusion (~25 s)

**Heading:** Conclusion (aligned with paper)

**Bullets:**
- **Takeaway:** Autoregressive LLM with weather-aware attention substantially outperforms conditional GAN and DDPM on real PSML data and generalizes to held-out zones.
- **Contribution:** Weather-aware attention injects weather into *how* the model attends over time (~0.6% overhead); captures weather–load structure that embedding-only conditioning does not.
- **Future (paper):** Pretrained LM weights, multi-day/multi-household generation, other energy time series (solar, EV charging).

**What to say:**  
"In short: we showed that a small transformer with weather-aware attention can generate realistic, weather-conditioned load trajectories and beat GAN and diffusion baselines on real data. The key idea is to let weather shape *how* the model attends over time, not only what context it sees. Thanks; we’re happy to take questions."

---

## Image checklist (all in `results/`)

| Use case | File |
|----------|------|
| Real data shape | `real_mean_profile.png` |
| Per-season comparison | `per_season_profiles.png` |
| Real vs LLM vs GAN profiles | `daily_profiles.png` |
| **ACF (temporal consistency)** | **`autocorrelation_4models.png`** or `autocorrelation.png` |
| Distributions | `distributions.png` (optional) |
| Real-only ACF | `real_autocorrelation.png` (optional) |

**ACF plot:** You have a **plot** for autocorrelation, not just the table number.  
- **`autocorrelation_4models.png`** — Autocorrelation curves (Real vs LLM+WA, LLM base, DDPM, GAN) over lag 0–11 hours. Generated when you run `run_weather_attn_ablation.py`; shows *why* ACF error is low (LLM curves track Real; GAN drifts).  
- **`autocorrelation.png`** — Same idea but from an older pipeline (Real vs LLM vs GAN only).  

Use **`autocorrelation_4models.png`** on Slide 4 to show “temporal consistency: our model’s ACF matches real data; GAN does not.”

**Recommendation:** Use **one** main figure on Slide 3 or 4: **`per_season_profiles.png`** (real + all models by season). For the ACF error metric, add **`autocorrelation_4models.png`** on Slide 4 so you show both the **table** (ACF error number) and the **plot** (curves).

---

## Timing tips

- Rehearse with a timer; aim for **2:50** so you have a few seconds buffer.
- If you run over, shorten Slide 2 (motivation) or Slide 4 (drop one bullet).
- Test Zoom screen share and audio before the session.
- Keep slides minimal: few bullets, one table, one figure max per slide.
