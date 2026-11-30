# Revisión de `src/` — estado final antes de entrenar en CPU (30-nov-2026, 15:40 Bogotá)

Solo lectura: no se ejecutó nada. La primera revisión (crítico/importante/menor) está más abajo, en el Anexo.

## Veredicto: LISTO para entrenar en CPU, con una condición

**Condición (único bloqueante):** `src/search/runner.py:46-47`, en `best_architectures`, lee `architecture_search_lag{L}_h{H}.csv` completo **sin filtrar por `signature`**. La grilla guarda en ese mismo CSV las filas de todas las firmas. Así que, si haces una prueba rápida (`--max-epochs 2 --max-candidates 4`) en la misma carpeta `results/`, `select_best` puede elegir una fila de esa prueba.
- Opción A, sin tocar código: **borra `results/` después de cada prueba de humo**, o haz la prueba con otra carpeta de resultados.
- Opción B, una línea: después de `pd.read_csv(...)`, agregar `df = df[df["signature"] == grid_signature(cfg)]` (importando `grid_signature` desde `src.search.grid`).

## Verificación de las correcciones de la revisión anterior

| Punto | Estado | Dónde |
|---|---|---|
| C1 Reanudación por firma de parámetros | ✅ Grilla y CV. La firma incluye épocas, batch, paciencia, tolerancia, es_frac, dropout, semilla, refit y partición. En CV, las filas con otra firma se reemplazan | `utils/signature.py`, `grid.py:64-84,192`, `cv_trainer.py:197-207` |
| C2 Modelo final con todo el CV | ✅ Dos fases: ES → `best_epoch`, y luego scalers y modelo nuevos con todas las ventanas del CV. También se hace por fold en la CV | `final.py:50-66`, `cv_trainer.py:46-72` |
| C3 gap_ratio comparable | ✅ `last_train_rmse` en inferencia (sin Dropout) con los pesos restaurados. El de Keras queda solo como informativo | `grid.py:107,115`, `mlp_keras.py:135-138` |
| `steps_per_execution` | ✅ Ya no está a medias: `Config` (32) → `train_mlp` / `train_mlp_fixed_epochs` en grilla, CV y final. Queda fuera de la firma a propósito | `config.py:50` |
| `--n-jobs` | ✅ `spawn` con hilos repartidos, CSV/JSON parciales que se unen al final, y test paralelo = secuencial | `grid.py:134-241`, `run_pipeline.py:36` |
| JSON de curvas atómico, caché de folds tsxv, flake8 (130), `pyproject` | ✅ | `grid.py:69`, `splits.py:133`, `setup.cfg`, `pyproject.toml` |

## CPU y entorno (Python 3.10, TF 2.16–2.17, numpy<2)

- La sintaxis y las APIs son compatibles con Keras 3: `steps_per_execution` en `compile`, `.keras`, `enable_op_determinism`. Con `spawn`, el `if __name__ == "__main__"` del script es suficiente, también en Windows.
- **Recomendado, no bloqueante:** `keras` no está fijado en `requirements.txt`, y pip instalará la última 3.x. Si la nube pasó los tests con una versión concreta, fíjala (`keras==<versión de pip freeze>`).
- En la CV, K-Fold con L = H = 28 sigue teniendo un pico de RAM de ~1–1,5 GB mientras tsxv calcula los folds. Después solo se guardan en caché los 5 bloques, que son pequeños.
- Sugerencia de uso: `python -m scripts.run_pipeline search --n-jobs <núcleos/2>`. Primero `pytest` en local, por si la versión de Keras cambia algo.

## ¿Normalizar cada ventana por su último precio antes de entrenar?

**Recomendación: no antes de la entrega.** Toca `scaling.py` (la inversa necesita el último precio de cada ventana), `cv_trainer.py`, `grid.py` (holdout_rmse_usd), `final.py` y la API, e invalida las pruebas ya hechas. Con ~8 h hasta la medianoche y la grilla de 4 H tardando varias horas en CPU, el riesgo no compensa.

Si todos los candidatos salen con un `gap_ratio` de 0.52–0.72, `select_best` usa el respaldo (menor `best_val_rmse`) e imprime el aviso (`grid.py:251-253`). Hay que **declararlo en el informe** como hallazgo: hay un cambio de régimen de precios entre el train y la validación (y el hold-out), y el MLP sobre niveles no extrapola. La normalización queda como mejora propuesta (D5). Esa discusión también es la que pide el profesor (efecto sobre el gap).

---

# Anexo: primera revisión (antes de las correcciones)

# Revisión de `TAREA3_DEEP_LEARNING/src` antes de entrenar en local

Fecha: 30-nov-2026. Solo lectura: no se ejecutó nada ni se modificó ningún archivo.
Alcance: `src/`, `scripts/`, `tests/`, `requirements.txt`, contrastado con `docs/ESPECIFICACION.md`, `docs/ARQUITECTURA_SRC.md` y con `brent_volatilidad/src` (`trainer/walk_forward.py`, `models/dl_base.py`, `setup.cfg`).

> Aviso: otro hilo estaba editando mientras revisaba. `src/models/mlp_keras.py` y `src/trainer/early_stopping.py` cambiaron a las 20:12 UTC (ver I1). Conviene repasar esos dos archivos cuando ese hilo termine.

## Qué está bien (cumple lo pedido)

- Hold-out 10 % con `n_hold = max(int(N·0.10), 2·28)`: 292 días, 2025-03-15 → 2025-12-31 (`src/data/holdout.py:19`, `split_meta.json`). Se reserva antes de la CV.
- Forward Chaining por bloques con warmup y embargo (`src/cv/splits.py:90-103`), con tests de causalidad y fuga cero (`tests/test_splits.py:30-34`). GK y KF quedan solo como comparación.
- Scaler X e y por fold, ajustado solo con la parte de ajuste del train (`src/trainer/scaling.py:67-68`). Es el mismo patrón que brent (`dl_base.py:101-104`).
- Grilla de 84 arquitecturas × 2ⁿ máscaras = 584, Dropout 0.5, `relu`, `adam`/`mse`/`RootMeanSquaredError`, `shuffle=False`, batch 32 (`src/search/grid.py:34-46`, `src/models/mlp_keras.py`). Hay tests que lo verifican.
- Early stopping con el 20 % final del train y purga, paciencia 20, tolerancia 1e-5 y restauración de pesos (`src/trainer/early_stopping.py`). Es equivalente al bucle de brent.
- `select_best` nunca usa el hold-out (`grid.py:149-165`, con test).
- Métricas en USD por paso h, y BDS con `statsmodels` sobre h = 1 (`src/eval/`).
- Rutas: `ROOT` es consistente en `config.py:15` y `loader.py:9`. Las columnas del CSV crudo (`Date…`) y del procesado (`date…`) coinciden con lo que leen `load_btc` y `load_prepared`.
- La sintaxis (`X | None`, `tuple[int, ...]`) exige Python ≥ 3.10, lo que encaja con `python:3.10-slim`.

---

## CRÍTICO (corregir antes de lanzar la grilla de verdad)

### C1. La reanudación ignora los parámetros de entrenamiento
- `src/search/grid.py:94-105` salta un candidato si su `arquitectura|máscara` ya está en el CSV.
- `src/trainer/cv_trainer.py:153-161` salta un caso si su `(estrategia, lag, H)` ya está.
- Ninguno de los dos mira `max_epochs`, `patience`, `batch_size` ni `es_val_frac`. Si en local corres primero la prueba rápida (`--max-epochs 2 --max-candidates 4`), el run real **reutiliza esos 4 candidatos entrenados 2 épocas sin avisar**. Lo mismo pasa con `screen_fold_metrics.csv`.
- Brent sí filtra por todos los parámetros (`walk_forward.py:95-96`).
- **Arreglo:** incluir esos parámetros en la clave o en el nombre del archivo, o como mínimo borrar `results/` después de cada prueba de humo.

### C2. El modelo final no se entrena con "toda la serie previa al hold-out"
- `src/trainer/final.py:45-53` aplica el split 80/20 del early stopping. Los pesos **y los scalers** (`scaling.py:67-68`) solo ven el primer ~80 % del tramo CV, hasta ~mediados de 2023. El tramo 2023-2025, el más cercano al hold-out, solo se usa para decidir cuándo parar.
- Esto contradice la §4 de la especificación ("reentrenado con toda la serie previa al hold-out"). Además agrava el problema de extrapolación que ya se vio en la prueba de humo: el hold-out va de 76k a 125k USD y el máximo que ve el scaler queda muy por debajo.
- **Arreglo (patrón habitual):** usar el early stopping solo para obtener `best_epoch`, y luego reentrenar con **todas** las ventanas del CV durante `best_epoch` épocas, con scalers ajustados a todo el CV.

### C3. `gap` y `gap_ratio` comparan métricas que no son comparables
- `last_train_rmse` (`grid.py:118`) sale de `hist.history["root_mean_squared_error"]`. Keras lo calcula **en modo entrenamiento (con Dropout activo)** y promediado sobre los batches de la época. En cambio, `best_val_rmse` se calcula en inferencia (`early_stopping.py:94`).
- Con Dropout 0.5, el RMSE de train sale inflado. Eso achica el gap de forma artificial, así que el filtro `gap_ratio < 0.15` favorece a los modelos con dropout. El filtro es el criterio central de selección del profesor.
- Riesgo añadido: la validación del bloque de búsqueda (último bloque FC, ~ago-2024 → mar-2025) está muy fuera del rango del scaler. Es probable que casi ningún candidato pase 0.15 y que se active siempre el *fallback* (`grid.py:156-158`). No lo pude comprobar sin ejecutar.
- **Arreglo:** con los pesos ya restaurados, calcular `last_train_rmse` como `RMSE(model(X_fit, training=False))`, o con `model.evaluate`. Guardar también la versión de Keras si se quiere mostrar la curva.

---

## IMPORTANTE

### I1. Cambios a medias del otro hilo
- `mlp_keras.py` ahora acepta `steps_per_execution` (en `build_mlp` y `train_mlp`), pero `Config` no tiene ese campo, no hay flag en `scripts/run_pipeline.py`, y los que llaman a `train_mlp` (`cv_trainer.py:52`, `grid.py:111`, `final.py:49`) no lo pasan. Hoy funciona porque el valor por defecto es 1, pero el cambio no tiene efecto todavía.
- `ValCurve` (`early_stopping.py:87-95`) cambió a llamada directa `model(X_val, training=False)` y perdió el `batch_size`. Está bien con unos ~260 de validación, pero hay que confirmarlo.
- Aún no existe la interfaz tipo `WalkForwardTrainer`. `ARQUITECTURA_SRC.md` describe la versión de funciones actual, así que habrá que actualizarlo cuando se termine el cambio.

### I2. Memoria y tiempo de tsxv en KF (y en FC)
- `get_folds` llama a tsxv completo en cada `evaluate_config` (`cv_trainer.py:87`). `split_train_val_kFold` devuelve ~N folds y cada uno trae casi todas las ventanas: O(N²·(L+H)). Con N = 2.630 y L = H = 28, son del orden de **1–1,5 GB solo en índices**, y se repite en cada una de las 16 configuraciones. FC es la mitad de eso.
- **Recomendación:** en local, probar primero `kFold` con L = 28 y H = 28 mirando la RAM. Si no da, cachear o liberar los folds entre configuraciones.

### I3. Faltan entregables que rompen CI y Docker
- No existen `app/api.py`, `app/schemas.py`, `tests/test_api.py` ni `.github/workflows/ci.yml`. `Dockerfile` y `README.md` están vacíos (0 B).
- No hay `setup.cfg`. Con flake8 por defecto (79 caracteres) fallan unas 200 líneas: 180 superan 88 y 8 superan 120 (`viz/plots.py`, `cv_trainer.py`, `grid.py`, `final.py`, `run_pipeline.py`). Brent usa `setup.cfg` con `max-line-length = 88`. Aquí haría falta ~120, o reformatear.

### I4. Importar `src` desde las libretas
- `src` solo se puede importar si el directorio de trabajo es la raíz del proyecto. Los tests lo resuelven con `tests/conftest.py:6`, y los scripts porque se corren con `python -m`. Las libretas en `notebooks/` necesitan `sys.path.insert(0, "..")` al inicio, o un `pyproject.toml` + `pip install -e .`, que no existe.

### I5. La búsqueda y el reporte usan el mismo bloque
- `search_config` usa el último bloque FC (`runner.py:30`, `search_block=-1`), y ese mismo bloque se reporta después como el Fold 5 de la CV de FC. Es válido según D3, pero hay que declararlo en el informe porque ese fold sale optimista para la arquitectura ganadora.

---

## MENOR

- `cv_trainer.py:164`: si `model_kind="keras"` y `arch_map=None` da `AttributeError`, y si falta un H da `TypeError` al desempaquetar. Conviene un mensaje claro.
- `scripts/run_pipeline.py` (etapa `cv`) no corre el baseline en las 3 estrategias, solo en el barrido FC. Si se quiere el baseline como referencia en la tabla comparativa, falta `run_matrix(..., model_kind="baseline")`.
- `final.py:60`: `n_train` reporta todas las ventanas aunque solo se ajuste con el 80 % (cambia si se aplica C2).
- `grid.py:134` reescribe el JSON de curvas completo tras cada candidato. Si el proceso se corta a mitad de la escritura, la reanudación falla en `json.loads` (`grid.py:100`). Mejor escribir a un `.tmp` y luego `replace`.
- `utils/io.py:34` (`append_row_csv`) no valida columnas. Si el otro hilo cambia las columnas de la fila, un CSV viejo queda con las columnas corridas. Es un motivo más para empezar con `results/` limpio.
- Documentación: `ESPECIFICACION.md` dice "~500 ventanas de validación" por bloque FC, pero con `fc_warmup_frac=0.5` (`config.py:32`) son ~260. Además D1/D2 sigue marcada como "pendiente de confirmar".
- `notebooks/1_eda.ipynb`, si se re-ejecuta, escribe `btc_train.csv` y `btc_test_raw.csv` en `data/processed/`, no en `legacy_70_30/`. No pisa `btc_cv.csv`, pero ensucia la carpeta.
- `viz/plots.py:38-42`: en KF y GK, la línea de "train" une los tramos de antes y después de la validación. Es solo cosmético.
- `requirements.txt` sirve para todo. La imagen Docker de la API instalaría seaborn, arch, PyWavelets, statsmodels y flake8. Se podría separar un `requirements-api.txt`.

## No verificado (requiere ejecutar)
- El consumo real de RAM de tsxv (I2) y cuántos candidatos pasan `gap_ratio < 0.15` (C3).
- Que los 42 tests sigan pasando tras los cambios del otro hilo.
