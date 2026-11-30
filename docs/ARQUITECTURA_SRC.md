# Arquitectura de `src/` (implementada)

Inspirada en `brent_volatilidad/src` (paquetes `data / models / trainer / eval / utils` + scripts),
reducida a lo que pide el profesor: Keras + grid search + tsxv. Sin Optuna, MLflow, PyTorch ni ONNX.

## Frontera libreta ↔ src

| Paso | Dónde | Por qué |
|---|---|---|
| Carga del CSV, integridad | **Libreta** (puede usar `src.data.loader.load_btc`) | EDA visible |
| Log-retornos, r², volatilidad rolling 30·√365 | **Libreta** (sección 2 del profesor) | Solo inspección (D7) |
| Hold-out 10 % | **Libreta** (llama `src.data.holdout.split_holdout` y guarda `btc_cv.csv` / `btc_holdout.csv`) | Se reserva antes de todo y queda documentado |
| Mostrar cómo quedan lags × targets | **Libreta** (`src.data.windows.make_windows_idx` sobre un ejemplo) | Sección 2 pide generarlos; se ilustra |
| Ventanas de cada fold (tsxv), **scaler fit en train por fold**, entrenamiento, predicción, métricas USD, BDS | **src (trainer)** | Debe ocurrir dentro de cada fold o hay fuga |

**Lo que recibe el trainer:** `values` (cierre USD, CV + hold-out concatenados), `n_cv` (longitud del tramo CV) y,
para gráficas, `dates`. Se obtiene con `values, dates, n_cv = load_prepared()`. Nada más: ni scalers ni ventanas hechas.

## Paquetes

```text
src/
├── config.py            # Config (dataclass): lags, H, estrategias, hold-out, grilla, épocas… = decisiones de ESPECIFICACION.md
├── data/
│   ├── loader.py        # load_btc (valida), add_features, load_prepared → (values, dates, n_cv)
│   ├── holdout.py       # split_holdout: n_hold = max(int(N·0.10), 2·28)
│   └── windows.py       # make_windows_idx, holdout_windows_idx (ventanas como índices → fechas y control de fuga)
├── cv/splits.py         # get_splits_raw (interfaz del profesor → tsxv posicional), get_folds (FC por bloques+embargo, KF por bloques, GK nativo), Fold.leakage
├── models/
│   ├── mlp_keras.py     # build_mlp(arq, máscara, L, H): Dense relu [+Dropout 0.5] → Dense(H); adam/mse/RMSE
│   │                    # train_mlp(..., max_epochs, batch_size, patience, tolerance) → (modelo con mejores pesos, info/curvas)
│   └── baseline.py      # MLPRegressor(64, 32)
├── search/
│   ├── grid.py          # architecture_space (84), dropout_masks (2^n), run_grid (584, reanudable), select_best (gap_ratio<0.15), top_k
│   └── runner.py        # search_config (bloque más reciente de FC), best_architectures
│                        # grid.py: run_grid(..., n_jobs) paraleliza por procesos; firma de parámetros para reanudar
├── trainer/
│   ├── early_stopping.py# split cronológico 80/20 con purga + BrentEarlyStopping (paciencia, tolerancia, mejores pesos) + ValCurve
│   ├── scaling.py       # scale_fold: StandardScaler X e y, fit solo con la parte de ajuste del train
│   ├── cv_trainer.py    # evaluate_config, run_matrix (estrategia × lag × H, reanudable), screen_lags_baseline, load_predictions
│   ├── trainers.py      # GridSearchTrainer / CrossValTrainer: interfaz estilo WalkForwardTrainer (search_space_fn, output_dir=exec_dir, .run())
│   └── final.py         # train_final: reentrena con todo el CV → hold-out; guarda app/model_h{H}.keras + scalers_h{H}.joblib
├── eval/
│   ├── metrics.py       # MAPE/MAE/RMSE/MSE por paso h y promedio (USD)
│   ├── residuals.py     # bds_pvalue_h1 (statsmodels)
│   └── tables.py        # fold_table (Fold i + Mean + Std), consolidated_table (lag×H), strategy_table
├── viz/plots.py         # mejor/peor/mediano fold con train/val/hold-out, RMSE por fold/paso/H/estrategia, esquema de particiones, curvas Top-3
└── utils/               # logger (a archivo), seed, io (CSV/figuras)
scripts/
├── make_split.py        # regenera la partición (equivalente a lo que hace la libreta)
└── run_pipeline.py      # screen | search [--H] | cv | final  (para correr la grilla fuera de la libreta)
tests/                   # 48 tests: splits (causalidad FC, fuga GK, formas), early stopping (purga, parada, restauración), métricas, BDS, grilla (584), modelo
```

## Flujo (y libreta que lo usa)

1. `1_eda.ipynb`: EDA + features de inspección + hold-out → `data/processed/`.
2. `2_architecture_search.ipynb`: `screen_lags_baseline` → mejor lag por H; `search_config` por (lag*, H); Top-5, curvas Top-3, tabla de mejor arquitectura por H, discusión.
3. `3_model_training.ipynb`: `run_matrix` (MLP ganador × 16 configs × 3 estrategias) + baseline; tablas de la sección 6; `train_final` por H → hold-out y artefactos de la API.
4. `4_residual_analysis.ipynb`: BDS h1 por estrategia (validación) y hold-out; gráficas de la sección 8.

## Grilla vs modelo final (qué entrena con qué)

| Etapa | Qué decide | Con qué datos entrena |
|---|---|---|
| Grilla (`search/`) | **Solo** arquitectura + máscara de dropout (hiperparámetros) | Bloque FC más reciente: 80 % de su train ajusta, 20 % final monitorea el early stopping; la validación del bloque solo se registra |
| CV (`cv_trainer`) | Métricas de validación por estrategia/lag/H | Fase 1: early stopping (80/20) → `best_epoch`. Fase 2 (`refit_full=True`): scalers + modelo nuevos con **todo** el train del fold, `best_epoch` épocas |
| Final (`final.py`) | Modelo desplegado | Igual que la CV pero con **toda la serie previa al hold-out** (2.630 días). Hold-out solo para la evaluación final |

`gap_ratio` usa el RMSE de train **en inferencia** (sin Dropout, pesos restaurados) para que sea comparable
con el de validación; el que reporta Keras (con Dropout activo) se guarda como `last_train_rmse_keras`.

## Reanudación segura

Cada fila de resultados lleva `signature` = hash de los parámetros que cambian el resultado (épocas,
batch, paciencia, tolerancia, es_frac, dropout, seed, refit, partición, bloque). Al reanudar solo se
reutilizan filas con la misma firma; las de una prueba rápida se ignoran (grilla) o se reemplazan (CV).

## Costos medidos y paralelización (4 CPU, sin GPU)

- Keras gasta ~120–220 ms por época (overhead por época; `steps_per_execution=32` lo baja ~35 % sin cambiar el resultado).
- Un candidato con early stopping (paciencia 20, batch 32): **~5–13 s**.
- **Paralelo por procesos** (`n_jobs`, `--n-jobs`): 12 candidatos en 69 s con 1 proceso → 34 s con 4 (2×; 2,4× sin
  ops deterministas). Resultados **idénticos** al serial (cada candidato fija su semilla y las ops son deterministas; hay test).
- Grilla de 584 por horizonte: ~1–1,5 h en serie → **~30–45 min con `--n-jobs` = núcleos físicos**.
- Matriz CV con el MLP ganador y reentreno (16 × 3 × 5 folds × 2 fases): ~1,5 h.

### ¿GPU (RTX 5060 Ti, 16 GB)?

El cuello de botella no es el cómputo sino el overhead por paso (redes de ≤ 3×256 neuronas, lotes de 32):
una GPU sola no acelera, y suele ir igual o más lenta que la CPU con modelos así. Lo que sí sirve es correr
**varios procesos a la vez**; los workers activan `memory_growth`, así que pueden compartir la GPU
(~0,3–0,5 GB de VRAM por proceso, caben de sobra en 16 GB). La ganancia la pone el número de núcleos de CPU,
no la VRAM. Apilar los modelos en un solo grafo no compensa: las arquitecturas tienen formas distintas y
habría que reescribir el entrenamiento (y el early stopping por modelo).
Prueba rápida en tu equipo (compara los tiempos):

```bash
CUDA_VISIBLE_DEVICES=   python -m scripts.run_pipeline search --H 7 --max-candidates 12 --n-jobs 4   # CPU
python -m scripts.run_pipeline search --H 7 --max-candidates 12 --n-jobs 4                           # GPU compartida
```
(borra `results/architecture_search_lag*_h7*` entre pruebas o usa otro `output_dir`).

## Hallazgo en la prueba de humo

Con un MLP pequeño, el hold-out (2025) queda **subestimado** de forma sistemática: los precios superan el máximo del
tramo CV y el MLP sobre niveles escalados no extrapola bien (D5). Es esperable y conviene discutirlo; la mejora
(normalizar cada ventana por su último precio) queda como opción si sobra tiempo.

## Uso estilo brent (`src.trainer.trainers`)

```python
from src.trainer.trainers import GridSearchTrainer, CrossValTrainer
from src.trainer.final import train_final

def mlp_search_space() -> dict:
    return {
        "neuronas": [32, 64, 128, 256],  # grilla obligatoria: se recorren TODAS las combinaciones
        "max_capas": 3,
        "dropout_rate": 0.5,
        "max_epochs": 300, "batch_size": 32, "patience": 20, "tolerance": 1e-5, "es_val_frac": 0.2,
        "seed": 42,
    }

exec_id = 1
exec_dir = RESULTS_PATH / f"exec_{exec_id}"

trainer = GridSearchTrainer(lag=14, horizon=14, output_dir=exec_dir, search_space_fn=mlp_search_space,
                            strategy="forwardChaining", n_blocks=5, warmup_frac=0.5, gap_ratio_max=0.15)
trainer.run(values, n_cv)          # reanudable
trainer.top_k(5), trainer.best_arch_

cv = CrossValTrainer(output_dir=exec_dir, arch_map={14: trainer.best_arch_}, horizons=(14,),
                     search_space_fn=mlp_search_space)
fold_metrics, step_metrics = cv.run(values, n_cv)
```

A diferencia de brent no hay `trial.suggest_*` ni `n_trials`: el profesor pide grid search exhaustivo,
así que el espacio declara listas y se entrenan las 584 combinaciones; tampoco `learning_rate`/`weight_decay`
(el modelo obligatorio compila con `adam` por defecto).
