# Pronóstico multisalida de BTC/USD con MLP (Keras)

Pipeline reproducible del Proyecto Integrador de Deep Learning: MLP multisalida que pronostica el
precio de cierre diario de Bitcoin a **H = 7, 14, 21 y 28 días**, con lags de 7, 14, 21 y 28 días,
validación cruzada con las tres estrategias de `timeseries-cv` (Forward Chaining, Group K-Fold,
K-Fold), búsqueda exhaustiva de arquitectura con Dropout, diagnóstico de residuos BDS, hold-out
temporal del 10 % y despliegue con **FastAPI + Docker**.

## 1. Estructura del proyecto

```text
TAREA3_DEEP_LEARNING/
├── data/
│   ├── btc_1d_data_2018_to_2025.csv     # OHLCV diario BTC/USD (2018-01-01 → 2025-12-31)
│   └── processed/                       # Partición CV (90 %) / hold-out (10 %) + split_meta.json
├── notebooks/
│   ├── 1_eda.ipynb                      # EDA: precio, log-retornos, estacionariedad, wavelets
│   ├── 2_model_training.ipynb           # Búsqueda de arquitectura, CV × 3 estrategias, modelo final,
│   │                                    #   hold-out, residuos (BDS) y gráficas por horizonte
│   └── figs/exec_4/                     # Figuras generadas
├── src/                                 # Paquete del pipeline (datos, CV, modelos, búsqueda, métricas, plots)
├── scripts/
│   ├── make_split.py                    # Regenera la partición CV / hold-out
│   └── run_pipeline.py                  # Mismo pipeline por consola (screen, search, cv, final)
├── app/
│   ├── api.py                           # API de inferencia (FastAPI)
│   ├── schemas.py                       # Modelos Pydantic (petición / respuesta)
│   ├── model_h{7,14,21,28}.keras        # Mejor MLP multisalida por horizonte
│   ├── scalers_h{H}.joblib              # {"x": scaler_x, "y": scaler_y} ajustados con train
│   └── meta_h{H}.json                   # Lag, arquitectura, normalización y métricas de hold-out
├── results/exec_4/                      # CSV de la búsqueda, métricas por fold/paso, hold-out y predicciones
├── tests/                               # pytest: API, modelos, CV, escalado, early stopping, grilla…
├── Dockerfile
├── requirements.txt
├── environment.yml / pyproject.toml / setup.cfg
├── .github/workflows/ci.yml             # CI: flake8 sobre app/ + pytest
└── README.md
```

## 2. Instalación

Python **3.10** (o 3.11). TensorFlow 2.16–2.17 no tiene ruedas para Python 3.13.

**Opción A: conda** (recomendada para las libretas)

```bash
conda env create -f environment.yml      # Python 3.10 + requirements.txt + `pip install -e .`
conda activate tarea3-dl
python -m ipykernel install --user --name tarea3-dl --display-name "Python (tarea3-dl)"
```

**Opción B: venv + pip**

```bash
python3.10 -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Comprobación rápida:

```bash
python -c "import tensorflow as tf, tsxv, statsmodels; print(tf.__version__)"
pytest -q
```

> - El paquete pip es `timeseries-cv` y se importa como `tsxv` (`pip install tsxv` no existe).
> - El entrenamiento está pensado para **CPU**: las redes son pequeñas y la GPU no acelera.

## 3. Reproducir las libretas

Abre `jupyter lab` (o VS Code) con el kernel **Python (tarea3-dl)** y ejecuta en orden:

| Libreta | Qué hace |
|---|---|
| `notebooks/1_eda.ipynb` | EDA: precio, log-retornos, retornos al cuadrado, volatilidad, estacionariedad y descomposición wavelet |
| `notebooks/2_model_training.ipynb` | Barrido de lags, búsqueda de arquitectura (Top-3 / Top-5), CV con las 3 estrategias, modelo final por horizonte, hold-out, diagnóstico BDS, figuras y tablas. Guarda los artefactos de `app/` |

La partición CV (90 %) / hold-out (10 %) de `data/processed/` se regenera con
`python -m scripts.make_split`. El mismo pipeline existe por
consola (útil para dejarlo corriendo de noche; la búsqueda es reanudable):

```bash
python -m scripts.run_pipeline screen
python -m scripts.run_pipeline search --n-jobs 12   # núcleos físicos
python -m scripts.run_pipeline cv
python -m scripts.run_pipeline final                 # escribe app/model_h{H}.keras, scalers y meta
```

Parámetros de entrenamiento: `--max-epochs 300 --batch-size 32 --patience 20 --tolerance 1e-5 --es-frac 0.2`.
La búsqueda completa tarda horas en CPU; los resultados ya calculados están en `results/exec_4/`.

## 4. API de pronóstico

### 4.1 Qué recibe y qué devuelve

`POST /predict` con:

| Campo | Tipo | Descripción |
|---|---|---|
| `lags` | lista de floats | Últimos precios de cierre diarios en USD, **del más antiguo al más reciente** |
| `horizon` | 7, 14, 21 o 28 | Días a pronosticar (por defecto 7) |

Cada horizonte usa la mejor arquitectura encontrada y **su propio número de lags**:

| `horizon` | lags que espera | Arquitectura (neuronas por capa) | Dropout por capa |
|---|---|---|---|
| 7 | **14** | (256, 256, 256) | (no, no, sí) |
| 14 | **14** | (256, 256, 256) | sin dropout |
| 21 | **28** | (64, 256, 256) | sin dropout |
| 28 | **28** | (256, 256, 256) | sin dropout |

Devuelve `{"horizon": H, "prediction": [H precios en USD para t+1, …, t+H]}`.

Responde **422** si `horizon` no está en {7, 14, 21, 28}, si el número de lags no coincide con el
del modelo de ese horizonte, o si algún lag no es un precio positivo.

Otros endpoints: `GET /health`, `GET /models` (lags y arquitectura por horizonte) y la
documentación interactiva en `http://localhost:8000/docs`.

Internamente la API repite el preprocesamiento del entrenamiento (`src/trainer/scaling.py`,
normalización por ventana `"returns"`): `r = lags / x_t − 1`, escala con `scaler_x`, predice,
desescala con `scaler_y` y devuelve `(y + 1) · x_t`, donde `x_t` es el último lag. Un test comprueba
que la API reproduce las predicciones de hold-out guardadas por el pipeline.

### 4.2 Ejecutar en local

Desde la raíz del proyecto, con el entorno activado:

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Luego abre en el navegador **http://localhost:8000/docs** (o `http://127.0.0.1:8000/docs`). Ahí está la
documentación interactiva: en `POST /predict` pulsa *Try it out*, pega un JSON como el de la sección 4.4
y pulsa *Execute*.

> `0.0.0.0` solo indica que el servidor escucha en todas las interfaces; en Windows el navegador no
> puede abrir `http://0.0.0.0:8000` (`ERR_ADDRESS_INVALID`). Usa siempre `localhost`.

### 4.3 Ejecutar con Docker

```bash
docker build -t btc-forecast-api .
docker run --rm -p 8000:8000 btc-forecast-api
```

Igual que en local, la API queda en **http://localhost:8000/docs**.

### 4.4 Ejemplos con `curl`

> En PowerShell usa `curl.exe` (no `curl`, que es un alias de `Invoke-WebRequest`), o prueba directamente desde `/docs`.

Horizonte de 7 días (14 lags: cierres del 18 al 31 de diciembre de 2025):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"lags": [85516.41, 88136.94, 88360.9, 88658.86, 88620.79, 87486.0, 87669.45,
                87225.27, 87369.56, 87877.01, 87952.71, 87237.13, 88485.49, 87648.22],
       "horizon": 7}'
```

Respuesta:

```json
{"horizon": 7,
 "prediction": [87690.43, 87721.61, 87878.04, 87857.48, 87960.77, 88036.61, 88041.55]}
```

Para `"horizon": 14` se envían los mismos 14 lags y se reciben 14 valores. Para 21 o 28 hay que
enviar **28** lags (los últimos 28 cierres); si se envían 14 la API responde:

```json
{"detail": "Para horizon=21 se esperaban 28 lags, se recibieron 14"}
```

Desde Python:

```python
import pandas as pd, requests
close = pd.read_csv("data/btc_1d_data_2018_to_2025.csv")["Close"]
r = requests.post("http://localhost:8000/predict", json={"lags": close.tail(28).tolist(), "horizon": 28})
print(r.json()["prediction"])
```

## 5. Resultados clave (hold-out, 15-mar-2025 → 31-dic-2025)

| H | Lag | Arquitectura | MAPE (%) | MAE (USD) | RMSE (USD) | p-value BDS (h=1) |
|---|---|---|---|---|---|---|
| 7 | 14 | (256, 256, 256), dropout en la 3.ª capa | 2.84 | 2 908 | 3 824 | 0.46 |
| 14 | 14 | (256, 256, 256) | 3.98 | 4 076 | 5 259 | 0.61 |
| 21 | 28 | (64, 256, 256) | 4.93 | 5 024 | 6 395 | 0.51 |
| 28 | 28 | (256, 256, 256) | 5.78 | 5 890 | 7 435 | 0.40 |

- El error crece de forma casi lineal con el horizonte (`notebooks/figs/exec_4/rmse_vs_horizonte.png`).
- Los horizontes cortos prefieren 14 lags y los largos 28.
- En todos los horizontes el p-value BDS es > 0.05: no se rechaza la independencia de los residuos.
- Tablas completas en `results/exec_4/` (búsqueda por lag × H, métricas por fold y por paso,
  comparación de estrategias de CV) y en la libreta `2_model_training.ipynb`.

## 6. Limitaciones

- **No supera a la persistencia.** En el hold-out, repetir el último precio conocido da un error
  igual o un poco menor que la MLP (RMSE 3 905 vs 3 964 USD a 7 días; 7 354 vs 7 846 USD a 28 días,
  calculado sobre todos los puntos de las ventanas). El modelo aprende esencialmente "el precio
  seguirá cerca del actual", lo esperable en una serie cercana a un paseo aleatorio usando solo
  precios pasados.
- Solo usa el precio de cierre; no incorpora volumen, volatilidad, on-chain ni variables macro.
- Pronóstico puntual, sin intervalos de confianza.
- El hold-out (mar–dic 2025) cubre un rango de precios (76 k–125 k USD) superior a casi todo el
  entrenamiento; la normalización por ventana mitiga, pero no elimina, este cambio de régimen.
- Los modelos se entrenaron hasta el 14-mar-2025 y no se reentrenan solos. No es consejo de inversión.
- La búsqueda exhaustiva es costosa en CPU (horas), por eso se entregan los resultados precalculados.

## 7. Tests y CI

```bash
pytest -q                               # 82 tests: API, artefactos, modelos, CV, escalado, grilla…
flake8 app/ --ignore=E501,W503          # lo mismo que corre la CI
```

`.github/workflows/ci.yml` ejecuta flake8 sobre `app/` y `pytest tests/` en cada push y pull request
(Python 3.10).
