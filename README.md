# Pronóstico multisalida de BTC/USD con MLP (Keras)

Pipeline reproducible del Proyecto Integrador de Deep Learning:
MLP multisalida (H = 7, 14, 21, 28) × lags (7, 14, 21, 28), validación cruzada con las tres
estrategias de `timeseries-cv` (Forward Chaining, Group K-Fold, K-Fold), búsqueda exhaustiva
de arquitectura con Dropout, diagnóstico BDS y hold-out temporal del 10 %.

- Qué pide el profesor y decisiones tomadas: [`docs/ESPECIFICACION.md`](docs/ESPECIFICACION.md)
- Estructura de `src/` y qué hace cada etapa: [`docs/ARQUITECTURA_SRC.md`](docs/ARQUITECTURA_SRC.md)
- Instrucciones originales: [`docs/CONTEXTO_PROYECTO.md`](docs/CONTEXTO_PROYECTO.md)

## 1. Crear el entorno (conda)

Requiere [Miniconda](https://docs.conda.io/en/latest/miniconda.html) o Anaconda. Desde la raíz `TAREA3_DEEP_LEARNING/`:

```bash
conda env create -f environment.yml      # Python 3.10 + requirements.txt + `pip install -e .`
conda activate tarea3-dl
python -m ipykernel install --user --name tarea3-dl --display-name "Python (tarea3-dl)"
```

Esto instala las versiones fijadas en `requirements.txt` (numpy < 2, TensorFlow 2.16–2.17, Keras 3,
`timeseries-cv` 0.1.5) y el paquete `src` en modo editable, así las libretas pueden hacer
`from src... import ...` sin tocar `sys.path`.

Si ya tienes el entorno y cambió `requirements.txt`:

```bash
conda activate tarea3-dl
conda env update -f environment.yml --prune
```

Comprobación rápida:

```bash
python -c "import tensorflow as tf, tsxv, statsmodels; print(tf.__version__)"
pytest -q
```

> Notas
> - El paquete pip es `timeseries-cv` y se importa como `tsxv` (`pip install tsxv` no existe).
> - El entrenamiento está pensado para **CPU**: las redes son pequeñas y la GPU no acelera
>   (ver `docs/ARQUITECTURA_SRC.md`). TensorFlow ≥ 2.11 no usa GPU en Windows nativo.

## 2. Usar el entorno en Jupyter / VS Code

Abre JupyterLab con `jupyter lab` (o VS Code) y elige el kernel **Python (tarea3-dl)**.

## 3. Flujo de trabajo

| Libreta | Qué hace |
|---|---|
| `notebooks/1_eda.ipynb` | EDA, features de inspección (log-retornos, volatilidad) y partición con hold-out del 10 % |
| `notebooks/3_model_training.ipynb` | Barrido de lags con el baseline, búsqueda de arquitectura (grilla de 584, en paralelo), CV con las 3 estrategias, modelo final y hold-out |

La partición también se puede regenerar con `python -m scripts.make_split`.

El mismo pipeline existe en consola (útil para dejarlo corriendo de noche):

```bash
python -m scripts.run_pipeline screen
python -m scripts.run_pipeline search --n-jobs 12   # núcleos físicos; reanudable
python -m scripts.run_pipeline cv
python -m scripts.run_pipeline final
```

Parámetros de entrenamiento (early stopping estilo brent): `--max-epochs 300 --batch-size 32 --patience 20 --tolerance 1e-5 --es-frac 0.2`.

## 4. Resultados

- `results/`: tablas CSV (grilla, métricas por fold y por paso, hold-out) y predicciones (`predictions/*.npz`).
- `notebooks/figs/`: figuras.
- `app/`: `model_h{H}.keras` y `scalers_h{H}.joblib` para la API.

## 5. Tests

```bash
pytest -q
```
