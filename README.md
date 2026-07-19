# Short-Term Electricity Demand Forecasting for New England: A Comprehensive Machine Learning Benchmark with Weather, Calendar, and COVID-19 Indicators

This repository contains all data and code for the paper. We benchmark 10 machine learning models — from gradient-boosted trees to hybrid Transformer+tree pipelines — on daily New England electricity demand (February 2020 – February 2023), with CatBoost achieving the best test performance (RMSE 8,316 MWh, MAPE 1.87%, R² 0.917).

## Citation

If you use this code or data, please cite:

```bibtex
@article{ghanavati2026shortterm,
  title   = {Short-Term Electricity Demand Forecasting for New England: A Comprehensive Machine Learning Benchmark with Weather, Calendar, and COVID-19 Indicators},
  author  = {Ghanavati, Reza and Mosallaei, Behrooz},
  journal = {arXiv preprint arXiv:2606.20918},
  year    = {2026},
  doi     = {10.48550/arXiv.2606.20918},
  url     = {https://arxiv.org/abs/2606.20918}
}
```

> **Note:** The DOI will be updated upon journal publication.

## Data Description

| File | Description |
|---|---|
| `data/demand_2018_2023.csv` | Daily ISO-NE electricity demand (MWh), 2018–2023 |
| `data/COVID19_NE.csv` | Daily COVID-19 cases, deaths, 7/14-day rolling averages for New England |
| `data/date_status_Feb_2020_Mar_2023.csv` | Calendar status flags: holiday, weekend, workday, between-holiday |
| `data/weather/Boston_weather_new_2018_2023.csv` | Daily weather for Boston, MA |
| `data/weather/Bridgeport_weather_new_2018_2023.csv` | Daily weather for Bridgeport, CT |
| `data/weather/Burlington_weather_new_2018_2023.csv` | Daily weather for Burlington, VT |
| `data/weather/Concord_weather_new_2018_2023.csv` | Daily weather for Concord, NH |
| `data/weather/Portland_weather_new_2018_2023.csv` | Daily weather for Portland, ME |
| `data/weather/Providence_weather_new_2018_2023.csv` | Daily weather for Providence, RI |

Weather variables: temperature (max/avg/min), dew point, humidity, wind speed, pressure, precipitation.

## Environment Setup

```bash
pip install -r requirements.txt
```

Key dependencies: `catboost`, `xgboost`, `lightgbm`, `scikit-learn`, `torch`, `optuna`, `shap`, `pandas`, `numpy`, `matplotlib`.

## Step-by-Step Execution

### Step 1 — Benchmark all 10 models

```bash
python scripts/01_benchmark_all_models.py
```

Trains and evaluates all 10 models (Random Forest, LightGBM, CatBoost, XGBoost, LSTM, Transformer encoder, Hybrid Transformer+XGBoost, Hybrid Transformer+LightGBM, Hybrid Transformer+CatBoost, Hybrid Transformer+RF) using 300 Optuna trials each, under a chronological 70/15/15 split (train: Feb 1 2020 – Mar 11 2022; val: Mar 12 – Aug 23 2022; test: Aug 24 2022 – Feb 4 2023).

Output: `results/benchmark_300trials_results.json`

### Step 2 — Full CatBoost run with best hyperparameters

```bash
python scripts/02_catboost_full_run.py
```

Retrains CatBoost with the optimal hyperparameters (iterations=3000, learning_rate=0.03284, depth=4, l2_leaf_reg=2.991, subsample=0.816, colsample_bylevel=0.826) and generates Figures 1–9.

Output: `results/catboost_best_params.json`, `figures/Fig1_actual_vs_predicted.png` – `figures/Fig9_optuna_history.png`

### Step 3 — SHAP feature importance (training + test sets)

```bash
python scripts/03_catboost_shap.py
```

Computes SHAP values on both the training and test sets using the trained CatBoost model, enabling the COVID-19 temporal validity decay analysis.

Output: `results/catboost_shap_values.json` (contains `train_ranks`, `train_shap_mwh`, `test_ranks`, `test_shap_mwh` for all 118 features), `figures/Fig6_SHAP_bar.png`, `figures/Fig7_SHAP_beeswarm.png`

### Step 4 — Ablation study: CatBoost

```bash
python scripts/04_ablation_catboost.py
```

Runs four ablation conditions for CatBoost:
- C0: Full feature set (118 features) — baseline
- C1: No COVID-19 features (110 features)
- C2: No demand lags (114 features)
- C3: Weather and calendar features only (106 features)

Output: `results/catboost_ablation_results.json`

### Step 5 — Ablation study: XGBoost, Hybrid XGBoost, Hybrid CatBoost

```bash
python scripts/05_ablation_other_models.py
```

Runs the same four ablation conditions for the three other top-performing models.

Output: `results/ablation_three_models_results.json`

### Step 6 — Optuna optimization history figures

```bash
python scripts/06_optuna_history_figures.py
```

Loads cached Optuna trial data and generates the optimization history figure (trial RMSE in blue, best-so-far in orange) and hyperparameter importance figure. If no cache exists, re-runs Optuna (~30 minutes).

Output: `figures/Fig9_optuna_history.png`, `figures/Fig10_optuna_importance.png`

### Step 7 — Regenerate all figures

```bash
python scripts/07_generate_figures.py
```

Regenerates all figures from saved result JSON files. No model retraining required.

## Results Summary

| Model | Test RMSE (MWh) | MAPE (%) | R² |
|---|---|---|---|
| **CatBoost** | **8,316** | **1.87** | **0.917** |
| XGBoost | 9,066 | 2.06 | 0.901 |
| Hybrid Transformer+CatBoost | 9,068 | 2.14 | 0.901 |
| Hybrid Transformer+XGBoost | 9,208 | 2.09 | 0.898 |
| LightGBM | 9,861 | 2.33 | 0.883 |
| Hybrid Transformer+LightGBM | 10,606 | 2.48 | 0.865 |
| Random Forest | 11,835 | 2.87 | 0.832 |
| Hybrid Transformer+RF | 11,645 | 2.75 | 0.837 |
| Standalone Transformer | 21,294 | 5.39 | 0.456 |
| LSTM | 22,808 | 5.43 | 0.376 |

All models trained with seed=42, 300 Optuna trials, chronological 70/15/15 split.

### Key findings

- **Demand lags are the dominant predictive component.** Removing them degrades CatBoost test RMSE from 8,316 to 11,310 MWh (+36%). Weather and calendar features alone still explain 86% of demand variance (R² = 0.864).
- **COVID-19 features exhibit temporal validity decay.** Removing them improves test RMSE from 8,316 to 8,177 MWh (−1.7%) while reducing training RMSE by 17.3%, confirming pandemic-era overfitting. SHAP analysis shows 3 of 8 COVID features rank higher on the post-acute test set than during pandemic-active training, meaning the model over-applies learned pandemic patterns after behavioral adaptation was complete.
- **Hybrid Transformer models are competitive but not superior.** The best hybrid (Hybrid Transformer+CatBoost, RMSE 9,068 MWh) closely matches tabular XGBoost (9,066 MWh), confirming the Transformer's value is as a temporal feature extractor rather than an end-to-end forecaster on this daily time series.

## Selected Figures

**Figure 1 — Actual vs. Predicted Daily Electricity Demand (CatBoost, test set)**

![Actual vs Predicted](figures/Fig1_actual_vs_predicted.png)

**Figure 6 — SHAP Feature Importance (CatBoost, Top 20)**

![SHAP Feature Importance](figures/Fig6_SHAP_bar.png)

**Figure 8 — Cross-Model SHAP Feature Rank Heatmap**

![SHAP Heatmap](figures/Fig8_SHAP_heatmap.png)

## Data Availability

All data and code used in this study are available in this repository. The repository includes daily New England electricity demand data, COVID-19 epidemiological indicators, six-city weather observations, and all Python scripts required to reproduce the benchmark, ablation study, SHAP analysis, and figures reported in the paper.
