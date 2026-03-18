# Ejecutar el experimento en AWS (GPU, 1–3 h)

Tienes dos formas de correr el proyecto en AWS: **SageMaker Studio** (notebook o terminal) o **EC2** (consola + SSH). En ambos casos conviene una instancia con GPU para terminar en 1–3 h.

---

## Opción A: SageMaker Studio (recomendada si ya usas SageMaker)

### 1. Abrir Studio y crear una app

1. En la consola de AWS: **SageMaker** → **Studio** → abrir o crear dominio.
2. **Open Studio** → en el launcher, crear **Notebook** (o **Terminal** si prefieres solo terminal).

### 2. Subir el proyecto

- **Si tienes el repo en Git:** en una celda o en el terminal del notebook:
  ```bash
  cd ~
  git clone <url-de-tu-repo> Final_report_and_code   # o subir ZIP y descomprimir
  cd Final_report_and_code
  ```
- **Si no:** desde tu máquina, comprime el proyecto (sin `data/` si es grande) y en Studio: **File** → **Upload** → sube el ZIP y descomprímelo en el directorio de trabajo.

### 3. Instancia con GPU

- Al crear el notebook, elige un **image** con PyTorch y un **instance type** con GPU, por ejemplo:
  - **ml.g4dn.xlarge** (1 GPU NVIDIA T4, 16 GB) — buen balance coste/velocidad.
  - **ml.g5.xlarge** (1 GPU A10G) — más rápido, algo más caro.
- Tamaño de disco: **20–30 GB** (para datos PSML ~8–15 GB + entorno + resultados).

### 4. Ejecutar el experimento

**Opción 4a – Terminal en SageMaker**

- En Studio, abre **Terminal** (misma instancia que el notebook, con GPU).
- Ejecuta:
  ```bash
  cd ~/Final_report_and_code   # o la ruta donde esté el proyecto
  chmod +x scripts/run_aws.sh
  ./scripts/run_aws.sh
  ```
- Para usar **solo datos sintéticos** (no descargar PSML):
  ```bash
  USE_SYNTHETIC=1 ./scripts/run_aws.sh
  ```

**Opción 4b – Celdas en un notebook**

En la primera celda (instalar y descargar datos):

```python
# Celda 1: instalación y datos
import sys
!pip install -q -r requirements.txt
!pip install -q remotezip inflate64
!python download_data.py   # si falla (red/permisos), en la siguiente celda usa --synthetic
```

En la segunda (entrenamiento):

```python
# Celda 2: entrenamiento y evaluación
!python run_weather_attn_ablation.py   # con datos reales
# !python run_weather_attn_ablation.py --synthetic   # solo sintéticos
```

### 5. Descargar resultados

- **File** → **Download** sobre `results/weather_attn_ablation.json` y `results/per_season_profiles.png`.
- O desde tu portátil vía **Sync**/cliente de archivos de SageMaker si lo tienes configurado.

---

## Opción B: EC2 (consola + SSH)

### 1. Lanzar instancia

- **AMI:** Ubuntu 22.04 (o Amazon Linux 2).
- **Instance type:** por ejemplo **g4dn.xlarge** (1 GPU T4) o **g5.xlarge** (A10G).
- **Storage:** 30–50 GB.
- **Security group:** SSH (22) desde tu IP. Si usas **SageMaker** no necesitas esto.

### 2. Conectar y preparar entorno

```bash
ssh -i tu-key.pem ubuntu@<IP-pública>

# Instalar CUDA/PyTorch si la AMI no los trae (por ejemplo en Ubuntu):
# https://pytorch.org/get-started/locally/ — elegir CUDA según la instancia.

sudo apt-get update && sudo apt-get install -y python3-pip git
cd ~
git clone <url-repo> Final_report_and_code
cd Final_report_and_code
```

### 3. Ejecutar

```bash
chmod +x scripts/run_aws.sh
./scripts/run_aws.sh
```

Para solo sintéticos:

```bash
USE_SYNTHETIC=1 ./scripts/run_aws.sh
```

### 4. Traer resultados a tu máquina

Desde tu portátil (en otra terminal):

```bash
scp -i tu-key.pem -r ubuntu@<IP>:/home/ubuntu/Final_report_and_code/results ./results_aws
scp -i tu-key.pem -r ubuntu@<IP>:/home/ubuntu/Final_report_and_code/checkpoints ./checkpoints_aws
```

---

## Resumen rápido

| Dónde        | Cómo                          | Cuándo usarlo                          |
|-------------|--------------------------------|----------------------------------------|
| **SageMaker** | Notebook o Terminal en Studio | Si ya tienes cuenta SageMaker y quieres UI. |
| **EC2**       | SSH + `scripts/run_aws.sh`    | Si prefieres una VM clásica y control total. |

- **Con datos reales:** el script descarga PSML (~8–15 GB) y entrena los 4 modelos. Tiempo típico con GPU: 1–3 h.
- **Solo sintéticos:** `USE_SYNTHETIC=1 ./scripts/run_aws.sh` o `python3 run_weather_attn_ablation.py --synthetic`. Menos tiempo y sin descarga.

Coste orientativo: una instancia **g4dn.xlarge** ~1–3 h son del orden de **1–3 USD** (comprueba precios actuales en tu región).
