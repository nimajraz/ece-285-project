# Experimentos que ameritan añadirse al paper

Después de leer el reporte (neurips_2025.tex), esto es lo que **ya está** y lo que **conviene añadir** al paper.

---

## Lo que ya tiene el paper

- **Comparación global** (Tabla 1): LLM base, LLM+WA, DDPM, GAN — MMD, Wasserstein, ACF error, profile RMSE, coverage, variance ratio.
- **Figuras**: perfiles diarios, distribuciones marginales, autocorrelación; perfiles por estación; escenarios climáticos (frío/medio/caliente).
- **Escenarios por temperatura** (Tabla 6): MMD en cold/mild/hot para los 4 modelos.
- **Ablation de contexto** (Tabla 5): temporal only, +geo, +weather, full — val loss y métricas de generación.
- **Ablation de weather-aware attention**: descrito en texto (base vs LLM+WA a partir de Tabla 1 y Tabla 6).
- **Setup**: se menciona que *"SPP zones are held out for cross-zone generalization analysis"* y el resto 70/15/15 train/val/test.

---

## Experimento #1 (prioridad alta): Cross-zone (holdout SPP)

**Qué falta:** El paper **dice** que se hace holdout de SPP para análisis de generalización, pero **no hay ninguna tabla ni subsección de resultados** que muestre cómo se desempeñan los modelos en esas zonas no vistas.

**Por qué añadirlo:** Cierra una promesa del propio texto y da evidencia de generalización geográfica, algo que revisores suelen pedir en datasets multi-zona.

**Qué hacer:**
1. Entrenar con datos reales PSML dejando **SPP fuera** del train/val/test (como ya hace `prepare_data` con `holdout_iso=HOLDOUT_ISO`).
2. Evaluar los 4 modelos (LLM base, LLM+WA, DDPM, GAN) **solo en SPP** (contextos de test de SPP, generación condicionada a esos contextos).
3. Añadir al paper:
   - Una **tabla** (ej. “Cross-zone generalization (SPP held out)”): MMD, ACF error (y opcionalmente Wass., profile RMSE) en holdout para los 4 modelos.
   - Una **subsección corta** en Results (ej. “Cross-zone generalization”): 1–2 párrafos comentando que el desempeño en SPP es peor que en test in-domain pero que LLM+WA sigue siendo el mejor en holdout, y que la caída es esperable por distribución distinta/zonas no vistas.

**En el código:** Hecho. El script `run_weather_attn_ablation.py` con datos reales mantiene el split `holdout` (SPP), evalúa los 4 modelos en holdout al final y guarda todo en `results/weather_attn_ablation.json` bajo la clave `cross_zone`.

**Rellenar la tabla en el paper:** Tras correr con datos reales, ejecuta:
```bash
python3 scripts/fill_cross_zone_table.py
```
Copia la salida (filas en LaTeX) y reemplaza el cuerpo de la tabla `tab:cross_zone` en `neurips_2025.tex`. La subsección "Cross-Zone Generalization" y la tabla ya están añadidas; solo faltan los valores numéricos.

---

## Experimento #2 (prioridad media): Métricas por ISO — HECHO

**Qué falta:** El paper habla de “66 zones, 6 ISOs” pero todas las tablas son **agregadas**. No se muestra si algún ISO o zona es sistemáticamente más difícil.

**Por qué añadirlo:** Refuerza la afirmación de “evaluación exhaustiva en dataset multi-zona” y permite discutir dónde falla más el modelo (p. ej. ISOs con menos datos o patrones más distintos).

**En el código:** Hecho. `run_weather_attn_ablation.py` con datos reales llama a `evaluate_per_iso()` y guarda en `results/weather_attn_ablation.json` bajo la clave `per_iso` (solo si hay `zone_names` en test, i.e. datos reales). Cada ISO con al menos 25 muestras en test tiene MMD y ACF error por modelo.

**Rellenar tablas en el paper:** Tras correr con datos reales:
```bash
python3 scripts/fill_per_iso_table.py
```
Copia la salida (tablas LaTeX MMD by ISO y ACF Error by ISO) y añade una subsección "Per-ISO Results" en Results con esas tablas y un párrafo comentando qué ISO(s) tienen mayor MMD.

---

## Experimento #3 (prioridad media): Tiempo de generación — HECHO

**Qué falta:** Se menciona que el LLM hace 24 pasos, el DDPM 200 y la GAN 1, pero no hay **números** (tiempo real o coste).

**Por qué añadirlo:** Para aplicaciones prácticas (planificación, simulación) importa el coste de generar muchas trayectorias; es un dato que los revisores suelen valorar.

**En el código:** Hecho. `scripts/measure_generation_time.py` mide wall-clock para generar N muestras (default 1000) con LLM+WA, GAN y DDPM; guarda en `results/generation_time.json`.

**Uso:**
```bash
python3 scripts/measure_generation_time.py              # 1000 samples, datos reales si hay
python3 scripts/measure_generation_time.py --synthetic --n-samples 500
```

**Rellenar tabla en el paper:**
```bash
python3 scripts/fill_generation_time_table.py
```
Copia la salida en una tabla “Generation time” y añade una frase en Experimental Setup o Results: “Generation times on a single GPU/CPU are …”.

---

## Experimento #4 (prioridad baja): Significación estadística

**Qué falta:** Todas las métricas son **punto estimado**. No se indica variabilidad (p. ej. entre semillas o entre submuestras).

**Por qué añadirlo:** Da más solidez a afirmaciones del tipo “LLM+WA es mejor que DDPM/GAN”.

**Qué hacer:**
- Opción A: Entrenar 3–5 semillas; reportar **media ± desv. estándar** de MMD (y quizá ACF error) en la tabla principal o en suplemento.
- Opción B: **Bootstrap** sobre el test set (remuestreo de pares real/generado); reportar intervalo de confianza 95% para MMD (o mediana e IC).
- En el paper: una frase tipo “Results are reported as mean ± std over 3 seeds” o “95% CI from bootstrap (B=500)”.

**Esfuerzo:** Medio (varias corridas o implementar bootstrap sobre la función de evaluación).

---

## Experimento #5 (opcional): Sensibilidad a temperatura / top-p

**Qué falta:** Se usa $\tau=1.0$ y $p=0.9$ para el LLM pero no se justifica ni se explora.

**Por qué añadirlo:** Muestra que las conclusiones no dependen de un valor arbitrario.

**Qué hacer:**
- Ablación corta: $\tau \in \{0.8, 1.0, 1.2\}$ y/o top-p $\in \{0.85, 0.9, 0.95\}$; tabla con MMD (y quizá variance ratio) para LLM+WA.
- 1 párrafo en Experimental Setup o Ablation: “Sampling hyperparameters were chosen based on …; sensitivity analysis (Appendix/Table X) shows …”.

**Esfuerzo:** Bajo.

---

## Resumen: qué añadir primero

| Orden | Experimento            | Estado   | Impacto en el paper                    |
|-------|------------------------|----------|----------------------------------------|
| 1     | **Cross-zone (holdout SPP)** | Hecho   | Cierra una promesa del texto, refuerza generalización |
| 2     | **Métricas por ISO**   | Hecho   | Refuerza “evaluación exhaustiva”        |
| 3     | **Tiempo de generación** | Hecho  | Utilidad práctica, preguntas de revisores |
| 4     | **Significación (semillas o bootstrap)** | Pendiente | Rigor estadístico               |
| 5     | **Sensibilidad $\\tau$/top-p** | Pendiente | Robustez de conclusiones           |

Recomendación: Tras correr con datos reales, ejecutar `fill_per_iso_table.py` y `measure_generation_time.py` + `fill_generation_time_table.py`, y añadir las tablas y 1–2 párrafos al paper. Si hay tiempo, #4 y #5.
