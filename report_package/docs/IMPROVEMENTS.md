# Mejoras del modelo: qué tiene sentido con este dataset

Contexto: **PSML** son trayectorias diarias de **24 valores** (hora a hora), condicionadas por clima, zona, estación, etc. El modelo actual es un LLM pequeño (~590K params) con **weather-aware attention** + baselines GAN y DDPM.

---

## ¿Tiene sentido seguir mejorando con este dataset?

**Sí**, con matices:

- El dataset **sí** da para refinar el modelo y la evaluación (más zonas, más contexto, métricas más finas).
- Lo que **no** tiene sentido es escalar a arquitecturas enormes o a problemas que el dataset no representa (p. ej. secuencias de meses, millones de parámetros).

A continuación: mejoras priorizadas que sí encajan con PSML y el problema actual.

---

## Prioridad alta (alto impacto / esfuerzo razonable)

### 1. Entrenar y evaluar siempre con **datos reales PSML**

- **Qué:** Usar en todos los experimentos los CSVs descargados (66 zonas), no solo sintéticos.
- **Por qué:** Los resultados del paper y las mejoras deben ser sobre distribución real; los sintéticos sirven para debug y pruebas rápidas.
- **Cómo:** Ya está: `python3 download_data.py` y `python3 run_weather_attn_ablation.py` (o el script en AWS). Mantener en el paper/README que los números finales son con PSML real.

### 2. **Weather-aware attention por capa** (no solo una capa compartida)

- **Qué:** En vez de un único bias \(B(c)\) compartido en todos los bloques, usar un módulo de weather-aware bias **por capa** (cada bloque tiene su propio \(B^{(\ell)}(c)\)).
- **Por qué:** Capas bajas pueden capturar patrones locales (horas consecutivas) y capas altas patrones más globales (mañana vs tarde); el clima puede afectar distinto a cada uno.
- **Esfuerzo:** Bajo–medio (replicar el módulo por capa, mismo parámetro por capa o compartir bases \(P_r\) y variar solo los pesos \(w_r(c)\)).

### 3. **Más resolución de tokenización** (K) o **decuantización suave**

- **Qué:** Probar K=256 o 512, o un esquema de dequantization (añadir ruido uniforme en el bin antes de entrenar) para suavizar la distribución.
- **Por qué:** Con K=128 el error máximo de reconstrucción está acotado pero puede ser visible; más resolución o dequantization suele mejorar fidelidad sin cambiar la arquitectura.
- **Esfuerzo:** Bajo (cambiar `NUM_BINS` y/o añadir ruido en `data_processing` o en el tokenizer).

### 4. **Evaluación por zona / por ISO**

- **Qué:** Reportar MMD (y quizá ACF error) **por zona** o **por ISO**, no solo global.
- **Por qué:** PSML tiene 66 zonas y 6 ISOs; saber en qué zonas el modelo falla más da información práctica y es creíble para el paper.
- **Esfuerzo:** Bajo (ya tienes `zone_id` y `zone_names` en los splits; agrupar métricas por zona/ISO y guardar en JSON o tablas).

---

## Prioridad media (buen balance impacto/esfuerzo)

### 5. **Regularización o dropout específico en weather-aware bias**

- **Qué:** Dropout o peso decay solo sobre los parámetros del weather bias (o solo sobre \(P_r\)) para evitar sobreajuste a patrones climáticos ruidosos.
- **Por qué:** Con pocas zonas o muchos features climáticos, el bias puede memorizar; regularizar solo esa parte mantiene el resto del transformer estable.
- **Esfuerzo:** Bajo.

### 6. **Contexto climático más rico** (ventanas o percentiles)

- **Qué:** Incluir no solo medias diarias de temperatura/humedad, sino por ejemplo min/max, o percentiles 10/90, o promedios por franja (mañana/tarde/noche) si PSML lo permite.
- **Por qué:** Una sola “temperatura media” puede ocultar picos que explican picos de carga; el modelo se beneficia de señal más fina.
- **Esfuerzo:** Medio (cambiar `extract_daily_context` en `data_processing.py` y dimensiones en `config` y encoders).

### 7. **Learning rate / warmup específicos para el módulo weather-aware**

- **Qué:** Usar un LR algo mayor (o más warmup) solo para los parámetros de `WeatherAttentionBias`, y el resto como ahora.
- **Por qué:** Ese módulo se inicializa cerca de cero; darle un poco más de “empuje” puede acelerar que aprenda patrones útiles sin desestabilizar el resto.
- **Esfuerzo:** Bajo (param groups en el optimizer).

---

## Prioridad baja o “solo si amplías el problema”

### 8. **Secuencias multi-día (T > 24)**

- **Qué:** Modelar 2–7 días seguidos (por ejemplo 48–168 pasos).
- **Por qué:** Dependencias entre días (fin de semana, ola de calor) pueden ser valiosas.
- **Cuándo:** Solo si defines un **nuevo** problema (multi-day) y tienes o construyes etiquetas/contexto por día; el pipeline actual es solo “un día”.

### 9. **Modelos más grandes (más capas / más embedding)**

- **Qué:** Aumentar L, d, FFN dim.
- **Por qué:** Con 24 pasos y ~100k–500k trayectorias, modelos muy grandes suelen overfittear; el tamaño actual ya es razonable. Solo tendría sentido si ves meseta clara en val loss y más datos.

### 10. **Pre-entrenamiento o transfer entre zonas**

- **Qué:** Pre-entrenar en unas zonas y fine-tune en otras (holdout), o usar un encoder de zona compartido.
- **Por qué:** Puede mejorar generalización a zonas sin datos, pero añade complejidad; primero tiene más sentido la evaluación por zona (punto 4).

---

## Resumen

| Hacer ya / pronto | Opcional / después | Evitar con este dataset |
|-------------------|--------------------|--------------------------|
| Datos reales PSML en todos los runs | Weather bias por capa, K mayor, evaluación por zona/ISO | LLMs enormes, secuencias muy largas sin rediseñar problema |
| Evaluación por zona/ISO | Más features climáticos, LR específico para weather | Asumir que sintéticos = conclusión final |

Si priorizas **una sola** mejora además de “usar siempre PSML real”: **evaluación por zona/ISO** (impacto claro para el paper y bajo esfuerzo) o **weather-aware por capa** (mejora arquitectónica directa y creíble).
