# Time Series Theory for AQI Prediction

A structured syllabus covering the time series theory needed for an end-to-end AQI (Air Quality Index) forecasting and MLOps project. It assumes prior knowledge of classical machine learning and focuses on what is different about time series data.

## Table of Contents

1. [Foundations](#1-foundations)
2. [Time Series Decomposition](#2-time-series-decomposition)
3. [Stationarity](#3-stationarity)
4. [White Noise and Random Walk](#4-white-noise-and-random-walk)
5. [Data Preprocessing](#5-data-preprocessing)
6. [EDA and Plotting](#6-eda-and-plotting)
7. [Smoothing Methods](#7-smoothing-methods)
8. [Autocorrelation (ACF and PACF)](#8-autocorrelation-acf-and-pacf)
9. [Granger Causality](#9-granger-causality)
10. [Train/Test Splitting and Validation](#10-traintest-splitting-and-validation)
11. [Baseline Models](#11-baseline-models)
12. [Forecasting Models](#12-forecasting-models)
13. [Evaluation Metrics](#13-evaluation-metrics)
14. [MLOps for Time Series](#14-mlops-for-time-series)
15. [Out of Scope](#15-out-of-scope)

---

## 1. Foundations

- **What is time series data and time series analysis**
  - Definition
  - Real-life examples
  - Key characteristics of time series data
  - Goals of time series analysis (description, explanation, forecasting, monitoring)
- **Why time series is different:** observations are ordered and correlated, so random shuffling and i.i.d. assumptions break. Treating AQI as ordinary tabular data leaks the future into training.
- **Forecasting setups:**
  - One-step vs multi-step (forecast horizon)
  - Univariate vs multivariate
  - Exogenous variables (weather, wind, temperature, humidity)
- **AQI specifics:** the AQI index is computed from pollutant concentrations (PM2.5, PM10, NO₂, etc.). Decide whether to forecast pollutants and then convert, or forecast the AQI directly.

## 2. Time Series Decomposition

- **Components:**
  - Trend
  - Seasonality (daily, weekly, yearly)
  - Cyclic (economic cycles, business cycles; rarely relevant for hourly AQI, but know the difference from seasonality)
  - Residuals
- **Types of decomposition model:**
  - Additive
  - Multiplicative
- **STL decomposition** (Seasonal and Trend decomposition using LOESS)
  - How it differs from classical decomposition
  - Choosing the right decomposition method

## 3. Stationarity

- Why do we need stationarity?
- **Types of stationarity:**
  - Strict stationarity
  - Weak stationarity
- **Testing for weak stationarity:**
  - Augmented Dickey-Fuller (ADF) test
  - Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test
- Testing for strict stationarity
- Which test to choose, and how to read them together
- **Making a time series stationary:**
  - Differencing (first order, second order, seasonal)
  - Transformation (logarithmic, power, Box-Cox)
  - De-trending (linear, moving average)
  - Seasonal adjustment
  - Choosing the right method

## 4. White Noise and Random Walk

- **White noise:** characteristics
- **Random walk:** characteristics
- Identifying white noise and random walk in real data

## 5. Data Preprocessing

- Handling missing values (missing timestamps, interpolation strategies)
- Handling outliers (sensor outliers and spikes)
- Resampling (up-sampling, down-sampling, aggregation)
- Making data stationary (see [Stationarity](#3-stationarity))

## 6. EDA and Plotting

- Line plot of the raw series, then zoomed-in views
- Decomposition plots (STL)
- Seasonal plots and box plots by hour, day of week and month
- Lag plots
- Rolling mean and rolling standard deviation
- ACF and PACF plots (see [Autocorrelation](#8-autocorrelation-acf-and-pacf))

## 7. Smoothing Methods

- Importance of smoothing
- **Moving average:**
  - Simple moving average (SMA)
  - Weighted moving average (WMA)
  - Exponential moving average (EMA)
- **Exponential smoothing (ES):**
  - Selecting alpha
  - Single exponential smoothing (SES)
  - Double exponential smoothing / Holt's linear (DES)
  - Triple exponential smoothing / Holt-Winters (TES)
- Difference between EMA and ES

## 8. Autocorrelation (ACF and PACF)

- ACF
- PACF
- Key differences between ACF and PACF
- Order of models (p, d, q, m)
- Identifying models from ACF and PACF patterns

## 9. Granger Causality

- What the test does and what it does not prove
- Using it to select useful exogenous variables (weather features vs pollutants)

## 10. Train/Test Splitting and Validation

- Chronological split only, never random
- Walk-forward validation (rolling and expanding window)
- `TimeSeriesSplit` in scikit-learn
- A gap between train and test sets to avoid leakage
- **Leakage traps:**
  - Fitting scalers on the full dataset
  - Lag or rolling features computed using future rows
- Backtesting

## 11. Baseline Models

Every model must be compared against these first:

| Baseline | Idea |
|---|---|
| Naive | The last observed value is the forecast |
| Seasonal naive | The value from the same hour yesterday, or the same day last week |
| Moving average | Mean of the last *k* observations |
| Simple exponential smoothing | Exponentially weighted average of past values |

If a model cannot beat seasonal naive, it is not adding value.

## 12. Forecasting Models

| Tier | Models |
|---|---|
| Statistical (univariate) | Autoregressive (AR), Moving Average (MA), ARMA, ARIMA, SARIMA, ETS / Holt-Winters |
| Statistical with exogenous variables | SARIMAX |
| Statistical (multivariate) | Vector AutoRegressive (VAR) |
| Statistical (multivariate, optional) | VMA, VARMA, VARIMA |
| ML with feature engineering | Lag features, rolling statistics, calendar features (hour, month, holiday, season), then XGBoost, LightGBM, Random Forest |
| Modern libraries | Prophet, Darts, sktime |
| Deep learning | LSTM / GRU, 1D CNN, Temporal Fusion Transformer, N-BEATS, PatchTST |

Suggested progression: baselines → AR/MA → ARIMA/SARIMA → SARIMAX → LightGBM → LSTM, compared fairly on the same validation scheme.

## 13. Evaluation Metrics

- **MAE, MSE, RMSE:** primary error metrics; MAE and RMSE are in the same units as AQI
- **MAPE / sMAPE:** easy to interpret, but MAPE breaks down near zero values
- **MASE:** error scaled against the naive baseline; a value below 1 means the model beats naive
- **AIC and BIC:** model selection criteria for statistical models such as ARIMA
- **R²:** use with caution for time series
- **Residual analysis:** residuals should resemble white noise (ACF of residuals, Ljung-Box test)
- **AQI-specific:**
  - Classification accuracy on AQI category (Good, Moderate, Poor, etc.)
  - Error during high-pollution episodes, since averages hide the spikes that matter
- **Horizon-wise error:** how error grows from 1 hour to 24 hours to 72 hours ahead

## 14. MLOps for Time Series

- **Drift:** data drift and concept drift (seasonal shifts, policy changes)
- **Retraining:** scheduled vs triggered, using a rolling window
- **Monitoring:** live error tracked against the baseline
- **Tooling:** MLflow (experiment tracking), DVC (data versioning), a prediction API and a scheduler

## 15. Out of Scope

Topics intentionally excluded to keep the focus on the project:

- State-space models and Kalman filters
- VECM and cointegration
- Bayesian structural time series
- Transformer-heavy architectures beyond the models listed above
