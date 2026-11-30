# 2.21. Proyecto Integrador de Deep Learning

> **Documento de contexto del proyecto.** Transcripción fiel a Markdown de las instrucciones entregadas por el profesor. El contenido y los requisitos no se han resumido ni modificado; solo se ha corregido el formato y las entidades HTML.
>
> **Nota sobre símbolos reconstruidos:** el texto original perdió varios símbolos matemáticos al copiarse. Donde se han reconstruido se marcan con **[R]** (ver [Notas de transcripción](#notas-de-transcripción) al final).

---

## Índice

1. [Objetivo](#objetivo)
2. [Contexto](#contexto)
3. [Datasets recomendados](#datasets-recomendados)
4. [Actividades a desarrollar](#actividades-a-desarrollar)
   1. [Análisis Exploratorio de Datos (EDA)](#1-análisis-exploratorio-de-datos-eda)
   2. [Preprocesamiento y cálculo de features](#2-preprocesamiento-y-cálculo-de-features)
   3. [Split temporal y validación cruzada (tres estrategias)](#3-split-temporal-y-validación-cruzada-tres-estrategias)
   4. [Búsqueda de la mejor arquitectura MLP](#4-búsqueda-de-la-mejor-arquitectura-mlp-basada-en-architectures_dropoutipynb)
   5. [Modelado con Deep Learning](#5-modelado-con-deep-learning)
   6. [Métricas obligatorias](#6-métricas-obligatorias-tablas-por-tamaño-de-input-y-por-horizonte-de-predicción)
   7. [Diagnóstico de residuos](#7-diagnóstico-de-residuos)
   8. [Visualización y análisis](#8-visualización-y-análisis)
   9. [Documentación y deployment](#9-documentación-y-deployment)
5. [Código borrador de referencia](#código-borrador-de-referencia)
6. [Instrucciones para el entorno de MLOps](#instrucciones-para-el-entorno-de-mlops)
7. [Notas de transcripción](#notas-de-transcripción)

---

## Objetivo

El proyecto busca predecir una variable temporal de interés, como el precio de cierre de criptomonedas o la velocidad del viento, utilizando exclusivamente su histórico temporal (por ejemplo, fecha y valores observados). Para ello, se emplea la librería **timeseries-cv**, junto con estrategias de validación temporal, una red neuronal tipo **MLP** y un análisis riguroso de residuos. La validación se realiza comparando tres estrategias de partición temporal: `split_train_val_groupKFold`, `split_train_val_forwardChaining` y `split_train_val_kFold` (las tres de `tsxv.splitTrainVal`, que particionan en train / validación).

Adicionalmente, se propone construir, validar y desplegar un modelo robusto de deep learning, orientado tanto a la predicción del nivel de la serie como a la modelación de su volatilidad o variabilidad, partiendo únicamente de observaciones históricas.

El proyecto debe evaluar **múltiples horizontes de predicción: 7, 14, 21 y 28 días** (antes solo se consideraba un horizonte de 7 días). Cada horizonte se combina con cada tamaño de ventana de entrada (**lags de 7, 14, 21 y 28 días**), generando una **matriz de experimentos lag × horizonte (4 × 4 = 16 configuraciones)**.

Además, el proyecto exige encontrar la **mejor arquitectura de MLP** mediante una búsqueda sistemática de arquitecturas (número de capas, neuronas por capa y uso de dropout por capa), siguiendo la metodología del notebook `architectures_dropout.ipynb`, y justificar la selección con criterios de error de validación y control de sobreajuste (gap entre train y validación).

El flujo de trabajo incluye:

- Exploración y caracterización de la variabilidad de la serie
- Construcción de ventanas temporales
- Generación de targets multi-step para los horizontes 7, 14, 21 y 28 días
- Validación cruzada para datos secuenciales con tres estrategias: Group K-Fold, Forward Chaining y K-Fold (timeseries-cv)
- Búsqueda de la mejor arquitectura MLP (capas, neuronas y dropout)
- Evaluación mediante métricas específicas (por lag y por horizonte)
- Análisis de residuos

Todo ello con el objetivo final de su despliegue en un entorno de **MLOps**.

---

## Contexto

Las series temporales asociadas a criptomonedas y a variables ambientales como la velocidad del viento comparten características fundamentales como:

- Alta variabilidad
- No linealidad
- Dependencia temporal compleja
- Posibles cambios de régimen

Estas propiedades representan tanto un desafío como una oportunidad para el desarrollo de modelos predictivos avanzados. En el caso de las criptomonedas, la alta volatilidad impacta directamente en:

- Trading algorítmico
- Gestión de portafolios
- Estimación de riesgos

Por su parte, en el ámbito energético y ambiental, la predicción de la velocidad del viento es clave para:

- Planificación de sistemas de generación eólica
- Optimización operativa
- Gestión de incertidumbre en energías renovables

En ambos contextos, si bien la predicción puntual de la serie es relevante, modelar y anticipar la variabilidad o volatilidad proporciona una base más robusta para la toma de decisiones bajo incertidumbre.

Por ello, el forecasting de series temporales, cuando se aborda de manera rigurosa, reproducible y orientada a datos reales, se consolida como una tarea central en la ciencia de datos aplicada tanto a sistemas financieros como a sistemas energéticos y ambientales.

---

## Datasets recomendados

### Opción 1: Criptomonedas (Binance Public API)

**Fuente:** Binance Public API. API gratuita, sin registro, y es la fuente más citada en literatura académica de alta frecuencia. Seleccione la criptomoneda de su interés para esta tarea o el dataset de velocidad del viento.

**Ejemplo de uso de la API de Binance:**

```python
import requests, pandas as pd, time
from datetime import datetime

def get_binance_1m(symbol="BTCUSDT", start="2024-01-01", end="2024-01-31"):
    url = "https://api.binance.com/api/v3/klines"
    start_ms = int(datetime.strptime(start, "%Y-%m-%d").timestamp() * 1000)
    end_ms   = int(datetime.strptime(end,   "%Y-%m-%d").timestamp() * 1000)
    all_data = []

    while start_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": "1m",
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": 1000
        }
        r = requests.get(url, params=params)
        data = r.json()
        if not data: break
        all_data.extend(data)
        start_ms = data[-1][0] + 60000  # avanza 1 minuto
        time.sleep(0.1)  # evita rate limit

    df = pd.DataFrame(all_data, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","quote_volume","trades",
        "taker_buy_base","taker_buy_quote","ignore"
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df[["open","high","low","close","volume"]] = \
        df[["open","high","low","close","volume"]].astype(float)
    return df[["open_time","open","high","low","close","volume","trades"]]

df = get_binance_1m("BTCUSDT", "2024-01-01", "2024-03-31")
df.to_csv("btc_1m_Q1_2024.csv", index=False)
print(df.shape)
```

- **Frecuencia:** 1 minuto.
- **Variable clave:** Precio de Cierre (`Close`).

#### Cálculo de la volatilidad: definición formal y ejemplo

La volatilidad es una medida de dispersión de los rendimientos de un activo financiero.

Para una ventana de tamaño $n$ **[R]**:

$$
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
\qquad
\sigma_t^{(n)} = \sqrt{\frac{1}{n-1}\sum_{i=0}^{n-1}\left(r_{t-i} - \bar{r}_t\right)^2}
\qquad
\bar{r}_t = \frac{1}{n}\sum_{i=0}^{n-1} r_{t-i}
$$

**[R]** (fórmulas reconstruidas; en el código de referencia la volatilidad además se anualiza multiplicando por $\sqrt{365}$).

Donde:

- $P_t$: Precio de cierre en el día $t$ **[R]**
- $r_t$: Retorno logarítmico diario **[R]**
- $\sigma_t^{(n)}$: Volatilidad histórica realizada en ventana de $n$ días **[R]**
- $\bar{r}_t$: Promedio de los retornos en la ventana **[R]**

### Opción 2: Velocidad del viento (INMET)

Datos del **INMET** (National Institute of Meteorology) relacionados con velocidad del viento. La variable respuesta en este caso es la velocidad de viento suministrada de forma horaria por INMET.

> **Debe seleccionar solo un dataset:** el de velocidad del viento o el de criptomonedas.

---

## Actividades a desarrollar

> Cada resultado debe ir acompañado de **análisis, justificación y visualización/tablas** cuando sea relevante.

### 1. Análisis Exploratorio de Datos (EDA)

- Estadísticas descriptivas de precios y retornos.
- Visualizaciones: serie de precios, retornos diarios, histograma de retornos, autocorrelación (ACF) y ACF de cuadrados (para heterocedasticidad).

### 2. Preprocesamiento y cálculo de features

- Cálculo de retornos logarítmicos.
- Cálculo de volatilidad histórica (rolling std) para inspección (variable objetivo alternativa).
- Generación de lags del precio (ventanas previas) para los siguientes tamaños: **7, 14, 21, 28 días**.
- Generación de targets multi-step para cada uno de los siguientes horizontes de predicción: **7, 14, 21 y 28 días** (salida multisalida de longitud $H$ **[R]**). Es decir, se debe construir una matriz de experimentos **lag × horizonte** (4 tamaños de input × 4 horizontes = 16 configuraciones), usando `n_steps_input` $\in$ **[R]** `[7, 14, 21, 28]` y `n_steps_forecast` $\in$ **[R]** `[7, 14, 21, 28]`.

### 3. Split temporal y validación cruzada (tres estrategias)

Se deben implementar y comparar tres estrategias de validación cruzada de la librería **timeseries-cv / tsxv**, todas del módulo `tsxv.splitTrainVal`, con la misma interfaz y parametrizadas con `n_steps_input` (lag), `n_steps_forecast` (horizonte $H$ **[R]**) y `n_steps_jump`:

| Estrategia       | Función                           | Módulo              | Retorna            |
|------------------|-----------------------------------|---------------------|--------------------|
| Group K-Fold     | `split_train_val_groupKFold`      | `tsxv.splitTrainVal` | `X, y, Xcv, ycv`  |
| Forward Chaining | `split_train_val_forwardChaining` | `tsxv.splitTrainVal` | `X, y, Xcv, ycv`  |
| K-Fold           | `split_train_val_kFold`           | `tsxv.splitTrainVal` | `X, y, Xcv, ycv`  |

Las tres estrategias particionan la serie **solo en train (`X`, `y`) y validación (`Xcv`, `ycv`)**; no generan conjunto de test.

- **Group K-Fold** (`split_train_val_groupKFold`): divide la serie en grupos contiguos de observaciones y, en cada fold, un grupo actúa como validación y el resto como entrenamiento.
- **Forward Chaining** (`split_train_val_forwardChaining`): walk-forward con ventana de entrenamiento expansiva; en cada fold el train crece y la validación siempre queda en el futuro inmediato (la estrategia que mejor respeta la causalidad temporal).
- **K-Fold** (`split_train_val_kFold`): partición en k bloques de la serie. Debe discutirse explícitamente su limitación temporal: algunos folds de validación quedan antes del train (se entrena con datos futuros para predecir el pasado), por lo que puede introducir optimismo en el error.

**Evaluación sobre validación:** como ninguna de las tres estrategias entrega test, las métricas (MAPE, MAE, RMSE, MSE, BDS) se calculan sobre el conjunto de validación de cada fold (`Xcv`, `ycv`). Debe indicarse claramente en cada tabla y gráfica que las métricas corresponden a **validación**.

**Hold-out temporal final (recomendado):** como las métricas de validación también se usan para elegir la arquitectura y la estrategia, existe riesgo de sesgo optimista. Por ello, antes de aplicar cualquiera de las tres estrategias, se debe reservar un tramo final de la serie (por ejemplo, los últimos 10–15 % de las observaciones, nunca menor a $2 \cdot H_{\max}$ **[R]** días) como hold-out temporal, que **no participe** en la validación cruzada, en la búsqueda de arquitectura ni en el ajuste de los scalers. Con el modelo final (mejor arquitectura + mejor estrategia, reentrenado con toda la serie previa al hold-out) se reporta una evaluación definitiva en el hold-out.

**Comparación entre estrategias:** para cada configuración lag × horizonte, comparar el RMSE, MAPE y p-value BDS obtenidos con las tres estrategias, y analizar cuál es más realista y cuál es más optimista, justificando la elección de la estrategia final.

**Escalado:** fit del scaler **solo con el train** en cada fold; transformar la validación (y el hold-out) con ese scaler (aplica a las tres estrategias).

### 4. Búsqueda de la mejor arquitectura MLP (basada en `architectures_dropout.ipynb`)

Antes del entrenamiento final se debe encontrar la mejor arquitectura de MLP mediante una búsqueda exhaustiva (**grid search**) sobre la topología de la red y el uso de dropout por capa, siguiendo la metodología del notebook `architectures_dropout.ipynb`:

#### Espacio de búsqueda de arquitecturas

- Neuronas por capa: `neuronas = [32, 64, 128, 256]`.
- Número de capas ocultas: de 1 hasta `max_capas` (mínimo 3; se recomienda 3 o 4 si el costo computacional lo permite).
- Todas las combinaciones con repetición: `itertools.product(neuronas, repeat=num_capas)` (por ejemplo `(32,)`, `(64, 32)`, `(256, 128, 256)`, etc.).

#### Espacio de búsqueda de dropout

- Para cada arquitectura de $n$ **[R]** capas se prueban las $2^n$ **[R]** máscaras booleanas de dropout (activar/desactivar `Dropout` después de cada capa oculta), por ejemplo `(False, True, False)`. Se recomienda usar `Dropout(0.5)` como en el notebook de referencia, y opcionalmente explorar tasas adicionales (0.2, 0.3).

#### Modelo Keras a construir (salida multisalida de tamaño $H$ **[R]**)

- `Input(shape=(n_steps_input,))` → `Dense(units, activation="relu")` [+ `Dropout`] por cada capa oculta → `Dense(H)` (en lugar de `Dense(1)`, ya que el modelo es multisalida con $H \in \{7, 14, 21, 28\}$ **[R]**).
- Compilar con `optimizer="adam"`, `loss="mse"` y métrica `RootMeanSquaredError`.

#### Protocolo de evaluación de cada candidato

- Entrenar (por ejemplo 30 épocas, `batch_size=32`) con validación temporal **sin shuffle** (usando los splits de `split_train_val_groupKFold`, `split_train_val_forwardChaining` o `split_train_val_kFold`; **no usar `train_test_split` con mezcla aleatoria**). La búsqueda se hace con una estrategia principal (se recomienda Forward Chaining o Group K-Fold) y la arquitectura ganadora se re-evalúa con las otras dos estrategias. Se debe respetar el escalado con fit solo sobre train.
- Registrar por candidato: `best_val_rmse` (mínimo del RMSE de validación), `last_train_rmse`, `gap = |last_train_rmse - best_val_rmse|`, `holdout_rmse` (RMSE en el hold-out temporal, solo como evidencia final) y las curvas de aprendizaje (`train_curve`, `val_curve`).
- Calcular `gap_ratio = gap / best_val_rmse` como indicador de sobreajuste.

#### Criterio de selección automática de la mejor arquitectura

- Filtrar candidatos balanceados: `gap_ratio < 0.15`.
- Ordenar los candidatos por `best_val_rmse` ascendente y seleccionar la mejor arquitectura (la selección se hace con **validación, nunca con el hold-out**, para evitar data leakage; el `holdout_rmse` solo se reporta como evidencia final).
- Reportar el **Top-5** de arquitecturas candidatas (tabla con `arquitectura`, `dropout_mask`, `best_val_rmse`, `holdout_rmse`) y graficar las curvas de aprendizaje (Train RMSE vs Val RMSE por época) del **Top-3**.

#### Alcance de la búsqueda

- La búsqueda debe realizarse para cada combinación lag × horizonte (o, como mínimo, justificar y documentar si se realiza sobre una configuración representativa y luego se reutiliza la arquitectura en las demás). Se debe entregar una tabla resumen con la mejor arquitectura por cada (lag, horizonte) y analizar si la arquitectura óptima cambia al aumentar el horizonte (7 → 14 → 21 → 28 días).
- Guardar la tabla completa de resultados de la búsqueda en `results/architecture_search_lag{L}_h{H}.csv`.

#### Discusión requerida

Analizar el efecto del número de capas, del ancho de las capas y del dropout sobre el error de validación y sobre el gap train–val, y justificar la arquitectura finalmente elegida.

### 5. Modelado con Deep Learning

- Entrenar el MLP multisalida con la mejor arquitectura encontrada (Keras MLP con salida $H$ **[R]**; `MLPRegressor` de scikit-learn solo como baseline de referencia) fold a fold, para cada horizonte $H$ **[R]** y para cada una de las tres estrategias de validación (Group K-Fold, Forward Chaining y K-Fold).
- Guardar por fold: predicciones para train y val (todas las muestras del fold) y, para el modelo final, también para el hold-out.
- Evaluación: calcular métricas por horizonte ($h = 1, \dots, H$ **[R]**) y agregadas (promedio sobre horizontes), para cada $H$ **[R]**.

### 6. Métricas obligatorias: tablas por tamaño de input y por horizonte de predicción

> Calculadas sobre **validación**; el hold-out se reporta aparte para el modelo final.

Por cada tamaño de input (7, 14, 21, 28) y por cada horizonte de predicción $H$ **[R]** (7, 14, 21, 28) se debe entregar una tabla (en el conjunto de validación) que incluya, idealmente por fold y con su promedio (y std):

- **MAPE** (Mean Absolute Percentage Error) — por horizonte y promedio.
- **MAE** (Mean Absolute Error).
- **RMSE** (Root Mean Squared Error).
- **MSE** (Mean Squared Error).
- **$p$-value BDS** **[R]** test aplicado a los residuos del primer horizonte ($h = 1$ **[R]**) (por fold) — y su promedio.

**Formato recomendado de la tabla (por lag y por horizonte $H$ [R]):**

- Filas = folds (Fold 1, Fold 2, … , Mean ± Std).
- Columnas = métricas por paso de horizonte ($h = 1, \dots, H$ **[R]**) o resumen por horizonte + columna con `BDS_pvalue_h1`.

Además, incluir una **tabla consolidada** (lag × horizonte $H$ **[R]**) con el RMSE/MAPE promedio de validación, para comparar el desempeño a 7, 14, 21 y 28 días.

Incluir una **tabla comparativa por estrategia de validación** (Group K-Fold vs Forward Chaining vs K-Fold) con columnas: `estrategia`, `lag`, `horizonte H`, `RMSE`, `MAPE`, `MAE`, `MSE`, `BDS_pvalue_h1`.

### 7. Diagnóstico de residuos

- En cada fold, calcular residuos en validación $e_t = y_t - \hat{y}_t$ **[R]** (y, para el modelo final, también en el hold-out).
- Aplicar **BDS test** a los residuos del horizonte 1 (test de independencia serial / no-iid), para cada una de las tres estrategias de validación (sobre validación; y sobre el hold-out para el modelo final).
- Reportar el $p$-value **[R]**.
- **Interpretación:** $p > 0.05$ **[R]** → no rechazo de iid (mejor señal de independencia residual).

### 8. Visualización y análisis

Para cada tamaño de input y para cada horizonte de predicción $H$ **[R]**:

- Dibujar una curva (time series) que muestre **train / val / hold-out** (con sus timestamps) y las predicciones correspondientes (por lo menos para el **mejor fold**, el **peor fold** y el **fold mediano** por RMSE).
- Etiquetar claramente: *train actual*, *train predicho*, *val actual*, *val predicho*, *hold-out actual*, *hold-out predicho*.
- Gráfica de RMSE por fold (e.g., barras) y RMSE promedio por paso de horizonte (líneas con $H$ **[R]** puntos: 7, 14, 21 o 28 según el caso).
- Gráfica comparativa de RMSE promedio vs. horizonte de predicción $H$ **[R]** (7, 14, 21, 28) para cada tamaño de lag, analizando cómo se degrada el desempeño al aumentar el horizonte.
- Tabla resumen comparativa de los 4 tamaños de lag × 4 horizontes con las métricas solicitadas (MAPE, MAE, RMSE, MSE, p-value BDS).
- Gráfica comparativa del RMSE por fold para las tres estrategias de validación (una línea/barra por estrategia), y esquema ilustrativo de cómo cada estrategia particiona la serie (qué tramo es train y cuál es validación en cada fold, y el hold-out final reservado).
- Visualización de la búsqueda de arquitectura: curvas de aprendizaje del Top-3 y tabla Top-5 de arquitecturas candidatas.
- Guardar figuras en `notebooks/figs/` y las tablas en `results/` (CSV).

### 9. Documentación y deployment

- Entregar **notebook reproducible** con todo el pipeline (EDA → features → CV → entrenamiento → evaluación → residuos → plots).
- Entregar **API** (`app/api.py`) que reciba lags y el horizonte deseado (`horizon` $\in \{7, 14, 21, 28\}$ **[R]**) y devuelva $H$ **[R]** predicciones (lista de floats de longitud igual al horizonte solicitado), usando el modelo con la mejor arquitectura MLP encontrada para cada horizonte.
- Incluir **Dockerfile**, **tests unitarios** y **README** con instrucciones de uso.

---

## Código borrador de referencia

> Utilice las siguientes instrucciones **solo como borrador**; para más detalles ver la librería timeseries-cv y las instrucciones dadas anteriormente.

### Descarga y preparación de datos

```python
import yfinance as yf
import pandas as pd
import numpy as np

import pandas as pd
btc = pd.read_csv('btc_1d_data_2018_to_2025.csv')
btc = btc[['Date', 'Close']].dropna().reset_index(drop=True)
btc['Close'] = btc['Close'].astype(float)

btc['LogReturn'] = np.log(btc['Close'] / btc['Close'].shift(1))

window_size = 30 #Editar de acuerdo al problema
btc['Volatility'] = btc['LogReturn'].rolling(window=window_size).std() * np.sqrt(365)  # Anualizada

btc = btc.dropna().reset_index(drop=True)

y_full = btc['Close'].values
volatility_full = btc['Volatility'].values

print(btc[['Date', 'Close', 'LogReturn', 'Volatility']].head())
```

### Validación cruzada de series de tiempo (timeseries-cv)

```python
from tsxv.splitTrainVal import (
    split_train_val_groupKFold,
    split_train_val_forwardChaining,
    split_train_val_kFold,
)

lags_list = [7, 14, 21, 28]        # Diferentes ventanas de entrada a probar
horizons_list = [7, 14, 21, 28]    # Diferentes horizontes de predicción (días adelante)
n_steps_jump = 1                   # Saltar de a 1 ventana

# Hold-out temporal final: NO participa en CV, búsqueda de arquitectura ni scalers
holdout_frac = 0.10
n_hold = max(int(len(y_full) * holdout_frac), 2 * max(horizons_list))
serie_cv = y_full[:-n_hold]        # serie usada en la validación cruzada
serie_holdout = y_full[-n_hold:]   # evaluación definitiva del modelo final

split_functions = {
    "groupKFold": split_train_val_groupKFold,
    "forwardChaining": split_train_val_forwardChaining,
    "kFold": split_train_val_kFold,
}
strategies = list(split_functions.keys())

def get_splits(strategy, timeSeries, n_steps_input, n_steps_forecast, n_steps_jump):
    """Las tres estrategias comparten interfaz y retornan (X, y, Xcv, ycv)."""
    return split_functions[strategy](
        timeSeries,
        n_steps_input=n_steps_input,
        n_steps_forecast=n_steps_forecast,
        n_steps_jump=n_steps_jump,
    )

# results_lags[(estrategia, lag, horizonte)] -> métricas de esa configuración (sobre VALIDACIÓN)
results_lags = {}

for strategy in strategies:
    for n_steps_input in lags_list:
        for n_steps_forecast in horizons_list:
            print(f"\n===== {strategy} | Input: {n_steps_input} días | Horizonte: {n_steps_forecast} días =====")
            X, y, Xcv, ycv = get_splits(
                strategy, serie_cv,   # Reemplazar serie_cv por lo que corresponda
                n_steps_input, n_steps_forecast, n_steps_jump)

            rmse_fold = []
            bds_p_fold = []

            for fold in range(len(X)):
                # Escalar solo con train
                scaler_x = StandardScaler().fit(X[fold])
                scaler_y = StandardScaler().fit(y[fold])
                X_train = scaler_x.transform(X[fold])
                X_val   = scaler_x.transform(Xcv[fold])
                y_train = scaler_y.transform(y[fold])
                y_val   = scaler_y.transform(ycv[fold])

                # Modelo MLP multistep (salida = n_steps_forecast)
                # Baseline con sklearn; el modelo final debe usar la MEJOR ARQUITECTURA
                # encontrada en la búsqueda (ver sección "Búsqueda de la mejor arquitectura MLP")
                model = MLPRegressor(hidden_layer_sizes=(64,32), max_iter=300, random_state=fold)
                model.fit(X_train, y_train)

                yhat_val = scaler_y.inverse_transform(model.predict(X_val))
                y_real = scaler_y.inverse_transform(y_val)

                # RMSE por cada paso del horizonte (h = 1..n_steps_forecast)
                rmse_h = np.sqrt(np.mean((y_real - yhat_val)**2, axis=0))
                rmse_fold.append(np.mean(rmse_h))

                # Test BDS (solo horizonte 1) sobre residuos de validación
                resid_h1 = y_real[:,0] - yhat_val[:,0]
                bds_result = bds(resid_h1, max_dim=2)
                pval = bds_result.iloc[1]['p-value'] if hasattr(bds_result, 'iloc') else bds_result['p-value'][1]
                bds_p_fold.append(pval)

            # Guardar resultados por (estrategia, lag, horizonte)
            results_lags[(strategy, n_steps_input, n_steps_forecast)] = {
                'rmse_fold': rmse_fold,
                'rmse_avg': np.mean(rmse_fold),
                'bds_p_fold': bds_p_fold,
                'bds_p_avg': np.mean(bds_p_fold)
            }
            print(f"[val] RMSE promedio: {np.mean(rmse_fold):.4f} | BDS p-valor (h1): {np.mean(bds_p_fold):.4f}")


# RMSE por fold: una fila por estrategia, un panel por horizonte
fig, axes = plt.subplots(len(strategies), len(horizons_list),
                         figsize=(5*len(horizons_list), 3.5*len(strategies)))
for r, strategy in enumerate(strategies):
    for c, H in enumerate(horizons_list):
        ax = axes[r, c]
        for n_steps_input in lags_list:
            ax.plot(results_lags[(strategy, n_steps_input, H)]['rmse_fold'], label=f'{n_steps_input} lags')
        ax.set_title(f"{strategy} (H={H})")
        ax.set_xlabel("Fold"); ax.set_ylabel("RMSE val ($)")
        ax.legend()
plt.tight_layout(); plt.show()

# RMSE promedio vs horizonte de predicción, por lag y estrategia
fig, axes = plt.subplots(1, len(strategies), figsize=(6*len(strategies), 4), sharey=True)
for ax, strategy in zip(axes, strategies):
    for n_steps_input in lags_list:
        ax.plot(horizons_list,
                [results_lags[(strategy, n_steps_input, H)]['rmse_avg'] for H in horizons_list],
                marker='o', label=f'{n_steps_input} lags')
    ax.set_title(strategy); ax.set_xlabel("Horizonte H (días)"); ax.set_ylabel("RMSE val promedio ($)")
    ax.legend()
plt.tight_layout(); plt.show()

import pandas as pd

# Tabla comparativa por estrategia de validación (métricas sobre validación)
tabla_summary = pd.DataFrame(
    [[s, n, H, results_lags[(s, n, H)]['rmse_avg'], results_lags[(s, n, H)]['bds_p_avg']]
     for s in strategies for n in lags_list for H in horizons_list],
    columns=['estrategia', '# lags', 'Horizonte H', 'avg RMSE val', 'avg BDS p-valor (h1)']
)
print(tabla_summary)
```

### Búsqueda de la mejor arquitectura MLP (adaptado de `architectures_dropout.ipynb`)

```python
import numpy as np
import itertools
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# =========================
# 1. Espacio de búsqueda: arquitecturas + dropout
# =========================
neuronas = [32, 64, 128, 256]
max_capas = 3   # sube a 4 si el costo computacional lo permite
arquitecturas = []
for num_capas in range(1, max_capas + 1):
    for comb in itertools.product(neuronas, repeat=num_capas):
        arquitecturas.append(comb)

def dropout_configs(n_capas):
    # Genera las 2^n máscaras booleanas de dropout para n capas
    for mask in range(2**n_capas):
        yield tuple(bool((mask >> i) & 1) for i in range(n_capas))

# =========================
# 2. Modelo Keras MULTISALIDA (n_outputs = horizonte H)
# =========================
def construir_modelo(arquitectura, dropout_mask, input_dim, n_outputs, dropout_rate=0.5):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for idx, units in enumerate(arquitectura):
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        if dropout_mask[idx]:
            model.add(tf.keras.layers.Dropout(dropout_rate))
    model.add(tf.keras.layers.Dense(n_outputs))   # salida = H (7, 14, 21 o 28)
    model.compile(optimizer="adam", loss="mse",
                  metrics=[tf.keras.metrics.RootMeanSquaredError()])
    return model

# =========================
# 3. Búsqueda para un (lag, horizonte) dado, usando validación TEMPORAL (sin shuffle)
#    X_train, y_train, X_val, y_val provienen de split_train_val_forwardChaining
#    (o groupKFold / kFold) y ya están escalados (fit del scaler solo con train).
#    X_hold, y_hold: hold-out temporal (escalado con el scaler del train); solo evidencia final.
# =========================
def buscar_mejor_arquitectura(X_train, y_train, X_val, y_val, X_hold, y_hold,
                              n_steps_input, n_steps_forecast, epochs=30, batch_size=32):
    resultados = []
    for arch in arquitecturas:
        for dmask in dropout_configs(len(arch)):
            print(f"Entrenando arquitectura={arch}, dropout_mask={dmask}")
            model = construir_modelo(arch, dmask, input_dim=n_steps_input,
                                     n_outputs=n_steps_forecast)
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs, batch_size=batch_size,
                shuffle=False,           # respetar el orden temporal
                verbose=0
            )
            train_rmse = history.history["root_mean_squared_error"]
            val_rmse   = history.history["val_root_mean_squared_error"]

            best_val   = np.min(val_rmse)
            last_train = train_rmse[-1]
            gap        = abs(last_train - best_val)

            y_pred = model.predict(X_hold, verbose=0)
            holdout_rmse = np.sqrt(mean_squared_error(y_hold, y_pred))

            resultados.append({
                "arquitectura": arch, "dropout_mask": dmask,
                "best_val_rmse": best_val, "last_train_rmse": last_train,
                "gap": gap, "holdout_rmse": holdout_rmse,
                "train_curve": train_rmse, "val_curve": val_rmse
            })

    df = pd.DataFrame(resultados)
    df["gap_ratio"] = df["gap"] / df["best_val_rmse"]

    # Selección automática: candidatos balanceados (poco sobreajuste) y menor val RMSE
    candidatos = df[df["gap_ratio"] < 0.15].sort_values("best_val_rmse")
    print("\nModelos candidatos (balanceados):")
    print(candidatos[["arquitectura", "dropout_mask", "best_val_rmse", "holdout_rmse"]].head(5))

    # Curvas de aprendizaje del Top-3
    for _, row in candidatos.head(3).iterrows():
        plt.figure(figsize=(6, 4))
        plt.plot(row["train_curve"], label="Train RMSE")
        plt.plot(row["val_curve"], label="Val RMSE")
        plt.title(f"Arq={row['arquitectura']} Dropout={row['dropout_mask']} "
                  f"(lag={n_steps_input}, H={n_steps_forecast})")
        plt.xlabel("Época"); plt.ylabel("RMSE"); plt.legend(); plt.show()

    df.drop(columns=["train_curve", "val_curve"]).to_csv(
        f"results/architecture_search_lag{n_steps_input}_h{n_steps_forecast}.csv", index=False)
    return df, candidatos

# =========================
# 4. Ejecutar la búsqueda para cada combinación (lag, horizonte)
# =========================
mejor_arquitectura = {}   # (lag, H) -> (arquitectura, dropout_mask)
for n_steps_input in lags_list:
    for n_steps_forecast in horizons_list:
        # 1) Obtener splits con get_splits("forwardChaining", serie_cv, ...) (n_steps_input, n_steps_forecast)
        # 2) Escalar (fit del scaler solo con train)
        # 3) df_busqueda, candidatos = buscar_mejor_arquitectura(
        #        X_train, y_train, X_val, y_val, X_hold, y_hold,
        #        n_steps_input, n_steps_forecast)
        # 4) best = candidatos.iloc[0]
        #    mejor_arquitectura[(n_steps_input, n_steps_forecast)] = (best["arquitectura"], best["dropout_mask"])
        pass

# Tabla resumen: mejor arquitectura por (lag, horizonte)

# Re-evaluar la arquitectura ganadora con las otras dos estrategias
# (groupKFold y kFold) usando get_splits(...) y comparar RMSE de validación.
```

### Test BDS de independencia serial en residuos de validación / hold-out

```python
from arch.bootstrap import bds

for ix in range(len(X_train)):
    resid = dict_rmse[str(ix)]['resid_val']   # o 'resid_holdout' para el modelo final
    resultado_bds = bds(resid, max_dim=2)
    print(f"Test BDS residuos - Fold {ix+1}:\n{resultado_bds}\n")
    # Si p-value > 0.05: residuos independientes (buen modelo temporal)
```

### Visualización de desempeño

```python
import matplotlib.pyplot as plt

rmse_train_list = [dict_rmse[str(i)]['rmse_train'] for i in range(len(dict_rmse))]
rmse_val_list = [dict_rmse[str(i)]['rmse_val'] for i in range(len(dict_rmse))]
rmse_holdout = dict_rmse_final['rmse_holdout']   # evaluación definitiva del modelo final

plt.plot(rmse_train_list, label='Train')
plt.plot(rmse_val_list, label='Val')
plt.axhline(rmse_holdout, color='k', linestyle='--', label='Hold-out (modelo final)')
plt.xlabel('Fold')
plt.ylabel('RMSE ($)')
plt.title("RMSE por fold (Solo series históricas, univariadas)")
plt.legend()
plt.show()
```

Muestra, en un fold de validación, la predicción vs el valor real:

```python
ix = np.argmin(rmse_val_list)
plt.plot(dict_rmse[str(ix)]['y_val_real'], label='Real')
plt.plot(dict_rmse[str(ix)]['y_val_pred'], label='MLP Predicho (solo lags precio)')
plt.legend()
plt.title(f"Real vs Predicho - Mejor Fold Validación (ix={ix}) (Solo Precio)")
plt.show()
```

---

## Instrucciones para el entorno de MLOps

Para construir el entorno de MLOps correspondiente al problema planteado (predicción multistep del nivel y/o volatilidad de una serie temporal, como el precio de criptomonedas o la velocidad del viento), es necesario instalar las bibliotecas asociadas al modelado temporal, deep learning, validación cruzada temporal y análisis de residuos.

```bash
python -m pip install --force-reinstall pydantic
python -m pip install fastapi[all]
python -m pip install joblib
python -m pip install pandas
python -m pip install scikit-learn
python -m pip install matplotlib
python -m pip install tsxv
python -m pip install arch
python -m pip install tensorflow
```

### Estructura general del proyecto

```text
time-series-mlops/
├── data/
│   └── dataset.csv                     # Serie temporal (crypto o viento)
├── notebooks/
│   ├── 1_eda.ipynb                    # Exploración y análisis de la serie
│   ├── 2_architecture_search.ipynb    # Búsqueda de la mejor arquitectura MLP (capas/neuronas/dropout)
│   ├── 3_model_training.ipynb         # Entrenamiento MLP (lags x horizontes x 3 estrategias de CV) + hold-out final
│   ├── 4_residual_analysis.ipynb      # Diagnóstico de residuos
├── app/
│   ├── api.py                         # API para inferencia
│   ├── schemas.py                     # Modelos Pydantic
│   ├── model_h7.keras                 # Mejor MLP multi-output para horizonte 7
│   ├── model_h14.keras                # Mejor MLP multi-output para horizonte 14
│   ├── model_h21.keras                # Mejor MLP multi-output para horizonte 21
│   ├── model_h28.keras                # Mejor MLP multi-output para horizonte 28
│   └── scalers_h{H}.joblib            # Scalers (x, y) ajustados con train, por horizonte
├── tests/
│   ├── test_api.py                    # Pruebas unitarias de la API
│   └── test_model.py                  # Validación del modelo
├── results/                           # CSV de métricas y de la búsqueda de arquitectura
├── Dockerfile
├── requirements.txt
├── .github/workflows/
│   └── ci.yml                         # CI/CD
└── README.md
```

### API con FastAPI (`api.py`)

La API debe aceptar el horizonte de predicción (`horizon` ∈ {7, 14, 21, 28}) y cargar el modelo con la mejor arquitectura MLP encontrada para ese horizonte.

```python
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import tensorflow as tf

app = FastAPI()

VALID_HORIZONS = (7, 14, 21, 28)

# Un modelo (mejor arquitectura MLP) y un par de scalers por horizonte
models = {H: tf.keras.models.load_model(f"app/model_h{H}.keras") for H in VALID_HORIZONS}
scalers = {H: joblib.load(f"app/scalers_h{H}.joblib") for H in VALID_HORIZONS}  # {"x": scaler_x, "y": scaler_y}

class TimeSeriesData(BaseModel):
    lags: list[float]                    # Ventanas históricas (ej. últimos valores observados)
    horizon: Literal[7, 14, 21, 28] = 7  # Horizonte de predicción en días

@app.post("/predict")
def predict(data: TimeSeriesData):
    H = data.horizon
    scaler_x, scaler_y = scalers[H]["x"], scalers[H]["y"]
    features = np.array(data.lags).reshape(1, -1)
    if features.shape[1] != scaler_x.n_features_in_:
        raise HTTPException(status_code=422,
                            detail=f"Se esperaban {scaler_x.n_features_in_} lags, se recibieron {features.shape[1]}")
    pred_scaled = models[H].predict(scaler_x.transform(features), verbose=0)
    prediction = scaler_y.inverse_transform(pred_scaled)[0]
    return {"horizon": H, "prediction": prediction.tolist()}
```

### Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/ ./data/

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `requirements.txt`

```text
fastapi>=0.95.0
uvicorn
scikit-learn
pandas
numpy
joblib
matplotlib
tsxv
arch
tensorflow
```

### CI/CD con GitHub Actions

```yaml
name: CI Pipeline
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: 3.10
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest flake8
      - name: Run Linter
        run: flake8 app/ --ignore=E501,W503
      - name: Run Tests
        run: pytest tests/
```

### Pruebas unitarias del modelo

```python
import joblib
import numpy as np
import pytest
import tensorflow as tf

HORIZONS = [7, 14, 21, 28]

@pytest.mark.parametrize("H", HORIZONS)
def test_model_prediction_shape(H):
    model = tf.keras.models.load_model(f"app/model_h{H}.keras")
    n_lags = model.input_shape[1]
    X_test = np.random.rand(5, n_lags)
    y_pred = model.predict(X_test, verbose=0)
    assert y_pred.shape == (5, H)

@pytest.mark.parametrize("H", HORIZONS)
def test_prediction_values(H):
    model = tf.keras.models.load_model(f"app/model_h{H}.keras")
    n_lags = model.input_shape[1]
    X = np.random.rand(1, n_lags)
    y_pred = model.predict(X, verbose=0)[0]
    assert len(y_pred) == H
    assert all(isinstance(v, (float, np.floating)) for v in y_pred)
```

### Pruebas unitarias de la API

```python
import pytest
from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)

N_LAGS = 7  # ajustar al tamaño de ventana usado por el modelo desplegado

@pytest.mark.parametrize("H", [7, 14, 21, 28])
def test_predict_endpoint(H):
    lags = [1.0, 1.2, 1.1, 1.3, 1.25, 1.28, 1.35][:N_LAGS]
    response = client.post("/predict", json={"lags": lags, "horizon": H})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], list)
    assert len(data["prediction"]) == H

def test_invalid_horizon():
    response = client.post("/predict", json={"lags": [1.0] * 7, "horizon": 10})
    assert response.status_code == 422
```

### Prueba local con `curl`

```bash
# Horizonte de 14 días
curl -X POST http://localhost:8000/predict \
   -H "Content-Type: application/json" \
   -d '{"lags": [1.0, 1.2, 1.1, 1.3, 1.25, 1.28, 1.35], "horizon": 14}'
```

Salida esperada (para `horizon = 14` se devuelven 14 valores; para 7, 21 o 28 la lista tendrá 7, 21 o 28 valores respectivamente):

```json
{
  "horizon": 14,
  "prediction": [
    0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06,
    0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03
  ]
}
```

---

## Notas de transcripción

Estas notas no forman parte de las instrucciones del profesor; documentan qué se hizo al pasar el texto a Markdown.

1. **Entidades HTML corregidas:** `&#34;` → `"`, `&#39;` → `'`, `&lt;` → `<`, `&gt;` → `>`, `&amp;` → `&`.
2. **Símbolos reconstruidos [R]:** el texto pegado perdió los símbolos matemáticos. Se reconstruyeron así, a partir del contexto y del código de referencia:
   - **Fórmula de volatilidad:** tamaño de ventana $n$, precio $P_t$, retorno logarítmico $r_t = \ln(P_t/P_{t-1})$, volatilidad $\sigma_t^{(n)}$ como desviación estándar muestral de los retornos en la ventana y media $\bar{r}_t$. Es la definición estándar y coincide con `rolling(window).std()` de pandas (que usa $n-1$). En el código de referencia además se anualiza con $\sqrt{365}$.
   - **$H$:** longitud de la salida multisalida / horizonte, con $H \in \{7, 14, 21, 28\}$.
   - **$\in$:** pertenencia en `n_steps_input ∈ [7, 14, 21, 28]`, `n_steps_forecast ∈ [7, 14, 21, 28]` y `horizon ∈ {7, 14, 21, 28}`.
   - **$n$ capas y $2^n$ máscaras de dropout:** coincide con el comentario del código (`# Genera las 2^n máscaras booleanas de dropout para n capas`).
   - **Tamaño mínimo del hold-out, $2 \cdot H_{\max}$ días:** reconstruido a partir del código `n_hold = max(int(len(y_full) * holdout_frac), 2 * max(horizons_list))`, es decir, $2 \times 28 = 56$ días.
   - **$h = 1, \dots, H$:** pasos del horizonte; **$h = 1$:** primer horizonte usado en el BDS (`BDS_pvalue_h1`).
   - **$e_t = y_t - \hat{y}_t$:** residuos de validación.
   - **$p$-value y $p > 0.05$:** coincide con el comentario del código (`# Si p-value > 0.05: residuos independientes`).
3. **Código:** se transcribió tal cual, sin corregirlo. Algunos detalles a tener en cuenta al implementar (sin cambiar los requisitos):
   - En el bloque de validación cruzada faltan imports que se dan por supuestos: `StandardScaler`, `MLPRegressor`, `bds` (`from arch.bootstrap import bds`) y `matplotlib.pyplot as plt`.
   - En el YAML de CI, `python-version: 3.10` sin comillas se interpreta como `3.1`; conviene escribir `"3.10"`.
   - El borrador de datos usa un CSV diario (`btc_1d_data_2018_to_2025.csv`), mientras que el ejemplo de Binance descarga datos de 1 minuto; habrá que agregar a frecuencia diaria si se usa la API.
