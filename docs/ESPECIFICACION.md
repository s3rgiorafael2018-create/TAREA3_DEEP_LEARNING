# Especificación del proyecto: qué pide exactamente el profesor

> Destilado de `docs/CONTEXTO_PROYECTO.md` (fuente oficial). Cada punto cita la sección de origen.
> **Obligatorio** = lo exige el texto. **Recomendado** = el texto lo sugiere. **Decisión abierta** = el texto deja la elección al equipo y hay que fijarla y justificarla.
> Al final se listan hallazgos técnicos verificados sobre la librería `tsxv` (v0.1.5) y `arch` que afectan la implementación.

---

## 1. Problema

- **Variable objetivo:** precio de cierre diario de BTC/USD, univariado (solo su propio histórico). Fuente: `data/btc_1d_data_2018_to_2025.csv` (2.922 días, 2018-01-01 → 2025-12-31).
- **Tipo de pronóstico:** multisalida directo. Una ventana de `L` lags produce un vector de `H` predicciones.
- **Matriz de experimentos (obligatorio):** `lags ∈ {7, 14, 21, 28}` × `horizontes H ∈ {7, 14, 21, 28}` = **16 configuraciones**, y cada una con **3 estrategias de CV** = 48 combinaciones.
- La volatilidad histórica (rolling std de log-retornos) se calcula para inspección como *variable objetivo alternativa* (sección 2). No es obligatorio modelarla.

## 2. Modelos a entrenar

| Rol | Modelo | Detalle obligatorio |
|---|---|---|
| **Principal** | MLP Keras (`tf.keras.Sequential`) | `Input(shape=(L,))` → por cada capa oculta `Dense(units, activation="relu")` [+ `Dropout(rate)` si la máscara lo indica] → `Dense(H)` lineal |
| | Compilación | `optimizer="adam"`, `loss="mse"`, `metrics=[RootMeanSquaredError()]` |
| | Entrenamiento | 30 épocas, `batch_size=32`, **`shuffle=False`**, nunca `train_test_split` aleatorio |
| **Baseline** | `sklearn.neural_network.MLPRegressor` | Solo como referencia. El borrador usa `hidden_layer_sizes=(64, 32)`, `max_iter=300`, `random_state=fold` |

Modelo final: **un MLP por horizonte H** (con su mejor arquitectura), guardado como `app/model_h{H}.keras` junto a `app/scalers_h{H}.joblib` (`{"x": scaler_x, "y": scaler_y}`).

## 3. Búsqueda de arquitectura (grid search exhaustivo)

**Método:** búsqueda por grilla completa (no Optuna ni búsqueda aleatoria), siguiendo `architectures_dropout.ipynb`.

**Espacio:**

- Neuronas por capa: `[32, 64, 128, 256]`.
- Capas ocultas: 1…`max_capas` (**mínimo 3**, 4 si el costo lo permite).
- Arquitecturas: `itertools.product(neuronas, repeat=n)` para cada n, con repetición.
- Dropout: las **2ⁿ máscaras booleanas** por arquitectura, con `Dropout(0.5)`. Las tasas 0.2 y 0.3 son opcionales.

**Tamaño de la grilla (por cada configuración lag × H, y por cada fold usado):**

| max_capas | Arquitecturas | Modelos (arq. × máscaras) |
|---|---|---|
| 3 | 4 + 16 + 64 = 84 | 8 + 64 + 512 = **584** |
| 4 | 84 + 256 = 340 | 584 + 4.096 = **4.680** |

Para las 16 configuraciones con max_capas = 3 son **9.344 entrenamientos** de 30 épocas, multiplicados por el número de folds que se usen en la búsqueda.

**Registro por candidato (obligatorio):** `arquitectura`, `dropout_mask`, `best_val_rmse` (= mínimo de `val_rmse` por época), `last_train_rmse`, `gap = |last_train_rmse − best_val_rmse|`, `gap_ratio = gap / best_val_rmse`, `holdout_rmse` (solo evidencia), `train_curve` y `val_curve`.

**Selección automática (obligatorio):**

1. Filtrar `gap_ratio < 0.15`.
2. Ordenar por `best_val_rmse` ascendente y tomar el primero.
3. **Nunca** seleccionar con el hold-out.

**Protocolo:** la búsqueda se hace con **una estrategia principal** (se recomienda Forward Chaining o Group K-Fold). Después, la arquitectura ganadora se **re-evalúa con las otras dos estrategias**.

**Alcance:** se busca por cada (lag, H), o bien sobre una configuración representativa, justificando la reutilización de la arquitectura en las demás (decisión abierta, ver D3).

**Salidas:**

- `results/architecture_search_lag{L}_h{H}.csv` con la grilla completa, sin las curvas.
- Tabla Top-5 (`arquitectura`, `dropout_mask`, `best_val_rmse`, `holdout_rmse`).
- Curvas de aprendizaje del Top-3.
- Tabla con la mejor arquitectura por (lag, H) y un análisis de si la arquitectura cambia con H.

**Discusión obligatoria:** efecto del número de capas, del ancho y del dropout sobre el error de validación y sobre el gap.

## 4. Validación cruzada y hold-out

**Tres estrategias (obligatorio), todas de `tsxv.splitTrainVal`:** `split_train_val_groupKFold`, `split_train_val_forwardChaining` y `split_train_val_kFold`. Cada una devuelve `X, y, Xcv, ycv` como diccionarios `{fold: array}`.

- Las métricas se calculan **sobre validación** y debe rotularse así en cada tabla y figura.
- Hay que discutir explícitamente que K-Fold entrena con datos futuros y resulta optimista.
- Hay que comparar las estrategias por (lag, H) en RMSE, MAPE y p-value BDS, y justificar la estrategia final.

**Hold-out temporal (recomendado con fuerza; el borrador lo implementa):**

- Es el tramo final de la serie y se reserva **antes** de cualquier CV.
- Tamaño: 10–15 % de las observaciones y nunca menos de 2·28 = 56 días. El borrador usa `holdout_frac = 0.10`, lo que da 292 días (desde ~2025-03-15).
- **No participa** en la CV, en la búsqueda de arquitectura ni en el ajuste de scalers.
- Evaluación definitiva: modelo final (mejor arquitectura + mejor estrategia) **reentrenado con toda la serie previa al hold-out**.

**Escalado (obligatorio):** `fit` del scaler **solo con el train de cada fold**; validación y hold-out se transforman con ese scaler. El borrador usa `StandardScaler` separado para X y para y.

## 5. Métricas obligatorias

Calculadas sobre validación por fold, con media ± std, y sobre el hold-out aparte para el modelo final. Las métricas van en la escala original (USD), tras invertir el escalado.

- **MAPE, MAE, RMSE, MSE**, por paso h = 1…H y promediadas sobre el horizonte.
- **p-value BDS** sobre los residuos de **h = 1** por fold, más su promedio. Si p > 0.05, no se rechaza que los residuos sean iid.

**Tablas:**

1. Por cada (lag, H): filas = folds + Mean ± Std; columnas = métricas (por h o resumen) + `BDS_pvalue_h1`.
2. Consolidada lag × H: RMSE y MAPE promedio de validación.
3. Comparativa por estrategia: `estrategia, lag, horizonte H, RMSE, MAPE, MAE, MSE, BDS_pvalue_h1`.

## 6. Diagnóstico de residuos

- Residuo `e_t = y_t − ŷ_t` en validación por fold, y en el hold-out para el modelo final.
- Test BDS sobre los residuos de h = 1, para las 3 estrategias. Se reporta el p-value y su interpretación.

## 7. Visualizaciones obligatorias

Se guardan en `notebooks/figs/`. Las tablas van en `results/*.csv`.

1. Para cada (lag, H): serie con timestamps de train, val y hold-out con sus predicciones, para los folds **mejor, peor y mediano** según RMSE. Leyendas: *train actual, train predicho, val actual, val predicho, hold-out actual, hold-out predicho*.
2. RMSE por fold (barras) y RMSE promedio por paso del horizonte (línea con H puntos).
3. RMSE promedio vs H (7 a 28), una curva por lag.
4. RMSE por fold, una serie por estrategia.
5. Esquema de cómo particiona cada estrategia (train, val y hold-out).
6. Top-3 curvas de aprendizaje y tabla Top-5 de la búsqueda.

EDA (sección 1): descriptivos de precio y retornos; serie de precios, retornos diarios, histograma de retornos, **ACF** y **ACF de retornos al cuadrado**.
Features (sección 2): log-retornos, volatilidad rolling (el borrador usa ventana 30, anualizada con √365), lags y targets multi-step.

## 8. Entregables

| Entregable | Contenido |
|---|---|
| Notebooks reproducibles | `1_eda`, `2_architecture_search`, `3_model_training` (lags × H × 3 CV + hold-out), `4_residual_analysis` |
| API | `app/api.py` (FastAPI) con `POST /predict`, cuerpo `{"lags": [...], "horizon": 7\|14\|21\|28}`, que devuelve `{"horizon": H, "prediction": [H floats]}`. Responde 422 si H no es válido o si el número de lags no coincide. Modelos validados en `app/schemas.py` (Pydantic) |
| Artefactos | `app/model_h{H}.keras`, `app/scalers_h{H}.joblib` |
| Tests | `tests/test_model.py` (forma `(n, H)`, valores float) y `tests/test_api.py` (longitud H, 422 con horizonte inválido) |
| Docker | `python:3.10-slim`, uvicorn en el puerto 8000 |
| CI | `.github/workflows/ci.yml` con flake8 y pytest (escribir `python-version: "3.10"` entre comillas) |
| README | Instrucciones de uso |
| Resultados | `results/*.csv`, `notebooks/figs/*.png` |

---

## 9. Hallazgos técnicos verificados (leyendo el código de `tsxv` 0.1.5 y `arch`)

1. **El paquete pip se llama `timeseries-cv`**, no `tsxv`. `pip install tsxv` falla. El import sí es `from tsxv.splitTrainVal import ...`.
2. **Los parámetros reales son posicionales:** `f(sequence, numInputs, numOutputs, numJumps)`. La llamada del borrador con `n_steps_input=...` produce `TypeError`. Hay que envolverla en una función propia.
3. **`arch` no tiene `bds`** (`from arch.bootstrap import bds` falla). El test BDS está en `statsmodels.tsa.stattools.bds(x, max_dim=2)`, que devuelve `(stat, pvalue)` con un valor por dimensión. Por eso `statsmodels` debe ir en requirements.
4. **Forward Chaining da 1 sola ventana de validación por fold**, y el número de folds ≈ (N − L − H)/`numJumps`. Con N ≈ 2.600 y `numJumps=1` salen ~2.500 folds de 1 muestra cada uno, lo que hace imposible calcular BDS por fold o correr la grilla por fold.
5. **K-Fold también da 1 ventana de validación por fold** (con `numJumps=1`, ~N folds) y entrena con todas las ventanas restantes, solapadas con la de validación. En la prueba, el 100 % del target de validación aparecía también en train. Es la fuga que el profesor pide discutir. Además, la función es O(N²) y lenta.
6. **Group K-Fold da 5 folds fijos.** Cada 5.ª ventana es de validación (intercaladas, no un bloque contiguo). Con `numJumps=1`, ~97–100 % del target de validación aparece en train por el solape de ventanas.
7. En Forward Chaining, si H > L, el target de validación se solapa con los targets de las últimas ventanas de train.

## 10. Decisiones

### Tomadas (Jose, 30-nov-2026)

| # | Decisión | Valor | Detalle |
|---|---|---|---|
| D0 | Modelo | **MLP Keras multisalida** con la grilla del profesor | `MLPRegressor(64, 32)` solo como baseline |
| D4 | Hold-out | **10 %**, regla del borrador `n_hold = max(int(N·0.10), 2·28)` | **292 días, 2025-03-15 → 2025-12-31**. Tramo CV: 2.630 días, 2018-01-01 → 2025-03-14. Close CV 3.212–106.144 USD y hold-out 76.322–124.659 USD: el hold-out sigue superando el máximo de CV en ~17 % (riesgo de extrapolación, ver D5) |
| D6 | Dropout | **Solo 0.5** | No se exploran 0.2 ni 0.3 |
| D7 | Volatilidad | **Solo inspección en el EDA**, no se modela | `vol_30d_ann = std rolling 30 · √365`, ya calculada en `btc_cv.csv` |
| D9 | Early stopping (Jose) | **Sí, estilo brent**: el train de cada fold se parte cronológicamente 80/20 (con purga); el 20 % final monitorea `val_loss`; paciencia 20, tolerancia 1e-5, máx. 300 épocas, batch 32; se restauran los mejores pesos | Sustituye las "30 épocas fijas" del borrador (que el profesor da *por ejemplo*). La validación del fold no interviene en el entrenamiento: solo se registra su curva (`val_curve`). `best_val_rmse` = mín. de `val_curve` (definición del profesor); `last_train_rmse` = RMSE de train en la época restaurada. Todo es configurable (`Config` y flags `--max-epochs --batch-size --patience --tolerance --es-frac`). El baseline `MLPRegressor` va sin early stopping (el de sklearn baraja su validación interna) |
| D8 | Partición en disco | Rehecha con `python -m scripts.make_split` | Ver §11 |

### Confirmadas por Jose (30-nov-2026)

| # | Decisión | Propuesta | Por qué |
|---|---|---|---|
| D1/D2 | Estrategia principal (búsqueda + modelo final) | **Forward Chaining por bloques con embargo**: las ventanas de `split_train_val_forwardChaining` se agrupan en K = 5 bloques contiguos de validación. El train del bloque k son todas las ventanas anteriores (ventana expansiva). Se descartan las primeras `ceil(H/jump)` ventanas de validación de cada bloque (embargo) para que ningún target de validación aparezca en train | Es el mismo esquema que el walk-forward de brent (`warmup` + `embargo` + ventana expansiva), pero sobre la librería que exige el profesor. FC crudo da 2.609 folds de 1 muestra (L = 7, H = 7, jump = 1), con lo que el BDS por fold y la grilla por fold son imposibles. En bloques (warmup 50 %) queda en 5 folds de ~260 ventanas de validación |
| D1 | `n_steps_jump` | 1 en las tres estrategias | Usa todas las ventanas. El solape se controla con el embargo en FC; en GK y KF el solape **es** el hallazgo que hay que discutir |
| — | Group K-Fold y K-Fold | Solo como comparación obligatoria, nunca para seleccionar | GK pone una de cada 5 ventanas en validación, intercaladas en toda la serie, y la ventana de train siguiente empieza justo donde empieza el target de validación, así que el input de train contiene el target de validación. Entrena con futuro, igual que KF. Esperamos que salgan optimistas frente a FC |
| D3 | Alcance de la búsqueda (hay poco tiempo) | 1) Barrido rápido de las 16 configuraciones con el baseline `MLPRegressor` en FC por bloques para elegir el mejor lag por H. 2) Grilla completa de 584 modelos en esas **4 configuraciones (lag\*, H)**. Total: 2.336 entrenamientos en vez de 9.344 | Una arquitectura por H es justo lo que necesita la API (`model_h{H}.keras`). Se documenta como "configuración representativa por horizonte", que el profesor permite si se justifica |
| D5 | Representación | Precio en niveles + `StandardScaler` por fold (como el borrador). Si el hold-out sale muy mal por extrapolación, se prueba la normalización por el último precio de la ventana | Primero lo obligatorio; la mejora después |

## 11. Partición en disco (vigente)

| Archivo | Contenido |
|---|---|
| `data/processed/btc_cv.csv` | Tramo CV (2.630 días) con OHLCV + `log_returns`, `squared_returns`, `vol_30d_ann` |
| `data/processed/btc_holdout.csv` | Hold-out (292 días), solo OHLCV crudo. No se usa hasta la evaluación final |
| `data/processed/split_meta.json` | Fechas, tamaños y rangos de cada tramo |
| `data/processed/legacy_70_30/` | Partición anterior 70/30 del EDA (archivada, no usar para modelar) |

Código: `src/data/loader.py` (carga y validación), `src/data/holdout.py` (regla del hold-out) y `scripts/make_split.py`.

**Nota sobre el EDA:** `1_eda.ipynb` se hizo con el 70 % (2018 → 2023-08-07) y su última celda vuelve a escribir los archivos 70/30 si se re-ejecuta. Opciones: dejarlo así y declararlo en el informe, o re-ejecutarlo sobre `btc_cv.csv` (hasta 2025-03-14) y actualizar el texto. Además le faltan la ACF de r² y la volatilidad rolling.
