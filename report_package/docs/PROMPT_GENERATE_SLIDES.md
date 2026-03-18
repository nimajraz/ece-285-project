# Prompt to Generate the 3-Minute Presentation Slides

Copy the block below and paste it into ChatGPT, Claude, or another LLM. Ask it to output slide-by-slide content (titles, bullets, and where to place figures). You can then paste that into Google Slides, PowerPoint, or Canva.

---

## Prompt (copy from here)

```
I need a 3-minute academic presentation (5 slides) for a course final project. Generate the exact slide content: slide title, 3–5 short bullet points per slide, and which image to use where. Keep text minimal so it can be spoken in about 35 seconds per slide.

**Project:** Weather-conditioned generative modeling of residential electricity load time series with large language models (LLM). We use a decoder-only transformer that generates daily load (24 hours) conditioned on weather, day type, season, and zone. Our main idea is "weather-aware attention": a learned bias in the attention that lets the model change how it attends over time depending on weather (e.g., hot day → more weight on afternoon hours). We compare: (1) LLM with weather-aware attention (LLM+WA), (2) LLM without it (base), (3) conditional GAN, (4) conditional DDPM. Dataset: PSML, 66 zones, 6 U.S. ISOs, real data.

**Slide 1 — Title + Problem (≈25 s)**  
- Title and authors.  
- One sentence: synthetic residential load data are needed for grid planning but real data are scarce; we generate realistic, weather-conditioned load trajectories and compare to GAN and diffusion.

**Slide 2 — Motivation & research question (≈30 s)**  
Use the paper's motivation exactly:  
- Why synthetic load data: essential for power system planning, demand response, benchmarking; real data limited by privacy.  
- What exists: GANs and diffusion models have shown strong results for synthetic energy data.  
- Gap: it is unclear whether LLMs can effectively generate structured numerical sequences such as residential loads.  
- Relevance: LLMs are increasingly adopted in power system modeling.  
- Research question (one line): "Can an autoregressive LLM, conditioned on multi-modal context including weather, learn the distribution of daily household load and generate realistic, diverse, temporally consistent samples comparable to GAN and DDPM?"  
- Optional image: "real_mean_profile.png".

**Slide 3 — Contributions & method (≈45 s)**  
Include all four paper contributions at high level:  
(1) Weather-aware attention mechanism: context-conditioned attention bias so how the model attends over time changes with weather.  
(2) Multi-modal LLM pipeline: tokenization + decoder-only transformer; conditioning on day type, season, zone, weather/renewable features.  
(3) Comprehensive evaluation: PSML 66 zones / 6 ISOs; MMD, Wasserstein, ACF error, profile RMSE, diversity; comparison vs conditional GAN and DDPM.  
(4) Ablation and scenario analysis: context ablation, weather-aware ablation, weather scenarios (cold/mild/hot), cross-zone (SPP held out).  
- One line method: tokenization → autoregressive transformer with weather-aware attention → generation; same context for baselines.  
- Optional image: "per_season_profiles.png".

**Slide 4 — Key results (≈55 s)**  
- Show a small table with 4 models (LLM+WA, LLM base, DDPM, GAN) and 2 metrics: MMD (lower better) and ACF Error (lower better). Use these numbers:
  - MMD: LLM+WA 0.00015, LLM base 0.00028, DDPM 0.00066, GAN 0.0161.
  - ACF Error: LLM+WA 0.0133, LLM base 0.00604, DDPM 0.00865, GAN 0.0474.
- Bullets: LLM+WA best MMD (100× lower than GAN, 4× lower than DDPM); weather-aware helps in extreme weather (e.g. cold-day MMD to near zero); weather scenarios (cold/mild/hot) and cross-zone (SPP held out) show same ordering and generalization.
- Note to insert "per_season_profiles.png" and/or "autocorrelation_4models.png" (ACF curves).

**Slide 5 — Conclusion (≈30 s)**  
- Takeaway: autoregressive transformer + weather-aware attention outperforms GAN and DDPM on real PSML data.  
- Contribution: weather-aware attention adapts temporal structure to weather with ~0.6% extra parameters.  
- One line on future work (e.g., multi-day, other time series).

Output format: for each slide give "Slide N", "Title", "Bullet 1", "Bullet 2", ..., "Image: [filename or None]". Then I can paste this into Google Slides or PowerPoint.
```

---

## Alternative: Ask for a specific format

If you want the slides in a particular format, add one of these at the end of the prompt:

- **Google Slides:** "Output so I can paste each slide as title + bullet list into Google Slides. For images, just say 'Insert image: results/per_season_profiles.png'."
- **PowerPoint:** "Give me slide titles and bullet points suitable for PowerPoint. Mention where to insert images by file name."
- **Markdown (Reveal.js / Marp):** "Output the presentation in Markdown with slide separators (---) and image paths so I can render with Marp or Reveal.js."
- **Speaker notes:** "Add 1–2 short speaker sentences per slide so I can read them while presenting."

Example addition for speaker notes:

```
Also add "Speaker note" under each slide: one or two sentences I can say aloud for that slide in under 40 seconds.
```
