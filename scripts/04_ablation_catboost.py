from pathlib import Path
"""
Ablation study for the New England electricity demand forecasting models.

Loads saved train/val/test splits and reruns XGBoost with fixed hyperparameters
(from Optuna) after dropping one feature group at a time. No Optuna re-run needed.

Experiments
-----------
Hybrid model:
  A0  Full hybrid (loaded from saved model â€” no retraining)
  A1  No Transformer embeddings  (drop ts_emb_0..31)
  A2  No COVID features          (drop 8 covid_* variables)
  A3  No demand lags             (drop demand_lag_1/7/14/30)
  A4  Weather + calendar only    (drop ts_emb + COVID + lags)

XGBoost-only model:
  B0  Full XGBoost-only (loaded from saved model â€” no retraining)
  B1  No COVID features          (drop 8 covid_* variables)
  B2  No demand lags             (drop demand_lag_1/7/14/30)
  B3  Weather + calendar only    (drop COVID + lags)

Output
------
  ablation_results.txt   â€” human-readable ranked table
  ablation_results.xlsx  â€” for article/ESI table
"""

import os, json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

# â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DIR     = os.path.dirname(os.path.abspath(__file__))
XGB_DIR = os.path.join(DIR, "xgboost_only")

def p(f):  return os.path.join(DIR, f)
def px(f): return os.path.join(XGB_DIR, f)

# â”€â”€ Load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Loading data...")
X_train_h = pd.read_excel(p("xtrain.xlsx"), index_col=0)
y_train_h = pd.read_excel(p("ytrain.xlsx"), index_col=0).squeeze()
X_val_h   = pd.read_excel(p("xval.xlsx"),   index_col=0)
y_val_h   = pd.read_excel(p("yval.xlsx"),   index_col=0).squeeze()
X_test_h  = pd.read_excel(p("xtest.xlsx"),  index_col=0)
y_test_h  = pd.read_excel(p("ytest.xlsx"),  index_col=0).squeeze()

X_train_b = pd.read_excel(px("xtrain.xlsx"), index_col=0)
y_train_b = pd.read_excel(px("ytrain.xlsx"), index_col=0).squeeze()
X_val_b   = pd.read_excel(px("xval.xlsx"),   index_col=0)
y_val_b   = pd.read_excel(px("yval.xlsx"),   index_col=0).squeeze()
X_test_b  = pd.read_excel(px("xtest.xlsx"),  index_col=0)
y_test_b  = pd.read_excel(px("ytest.xlsx"),  index_col=0).squeeze()

with open(p("scaler_params.json")) as f:
    sp_h = json.load(f)
with open(px("scaler_params.json")) as f:
    sp_b = json.load(f)

# â”€â”€ Feature groups â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
TS_EMB_COLS = [f"ts_emb_{i}" for i in range(32)]
COVID_COLS  = ["covid_case_growth", "covid_death_growth", "cases", "deaths",
               "covid_case_roll_7", "covid_case_roll_14",
               "covid_death_roll_7", "covid_death_roll_14"]
LAG_COLS    = ["demand_lag_1", "demand_lag_7", "demand_lag_14", "demand_lag_30"]

# â”€â”€ Best hyperparameters from Optuna (hybrid) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
HYBRID_PARAMS = dict(
    reg_lambda        = 0.03874635572936672,
    reg_alpha         = 2.9159101112332516e-05,
    gamma             = 8.948216295630955e-08,
    max_delta_step    = 5,
    colsample_bytree  = 0.26155501141169973,
    colsample_bylevel = 0.6975617444476931,
    subsample         = 0.453473315098945,
    learning_rate     = 0.04185389476251079,
    n_estimators      = 1721,
    max_depth         = 3,
    min_child_weight  = 11,
    objective         = "reg:squarederror",
    tree_method       = "hist",
    random_state      = 42,
    early_stopping_rounds = 50,
    eval_metric       = "rmse",
)

# â”€â”€ Best hyperparameters from Optuna (XGBoost-only) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
XGB_ONLY_PARAMS = dict(
    reg_lambda        = 1.8891055051654585e-08,
    reg_alpha         = 6.618764997116484e-08,
    gamma             = 0.0006157071844641436,
    max_delta_step    = 1,
    colsample_bytree  = 0.4930842191488804,
    colsample_bylevel = 0.2446869367354804,
    subsample         = 0.573855760203315,
    learning_rate     = 0.021089895403203055,
    n_estimators      = 1128,
    max_depth         = 5,
    min_child_weight  = 18,
    objective         = "reg:squarederror",
    tree_method       = "hist",
    random_state      = 42,
    early_stopping_rounds = 50,
    eval_metric       = "rmse",
)

# â”€â”€ Helper: drop columns that exist in the dataframe â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def drop(df, cols):
    present = [c for c in cols if c in df.columns]
    return df.drop(columns=present)

# â”€â”€ Helper: train XGBoost and evaluate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def run_experiment(label, X_tr, y_tr, X_vl, y_vl, X_te, y_te, params, sp,
                   saved_model_path=None):
    mean_d = sp["mean_demand"]
    std_d  = sp["std_demand"]

    if saved_model_path:
        # Use the pre-trained saved model (no retraining)
        model = xgb.XGBRegressor()
        model.load_model(saved_model_path)
        # Predict only on the columns the model was trained on
        y_pred_test  = model.predict(X_te)
        y_pred_train = model.predict(X_tr)
    else:
        # Retrain with fixed hyperparameters, early stopping on validation
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_vl, y_vl)],
            verbose=False
        )
        y_pred_test  = model.predict(X_te)
        y_pred_train = model.predict(X_tr)

    # Inverse-transform to original MWh
    y_te_mwh  = np.array(y_te)         * std_d + mean_d
    y_tr_mwh  = np.array(y_tr)         * std_d + mean_d
    yp_te_mwh = y_pred_test             * std_d + mean_d
    yp_tr_mwh = y_pred_train            * std_d + mean_d

    rmse  = np.sqrt(mean_squared_error(y_te_mwh, yp_te_mwh))
    mape  = mean_absolute_percentage_error(y_te_mwh, yp_te_mwh) * 100
    r2_te = r2_score(y_te, y_pred_test)
    r2_tr = r2_score(y_tr, y_pred_train)
    n_feat = X_te.shape[1]

    print(f"  {label:<45s}  RMSE={rmse:8.1f}  MAPE={mape:.3f}%  RÂ²={r2_te:.4f}  feats={n_feat}")
    return {"Experiment": label, "Features": n_feat,
            "RMSE (MWh)": round(rmse, 1), "MAPE (%)": round(mape, 3),
            "RÂ² test": round(r2_te, 4), "RÂ² train": round(r2_tr, 4)}

# â”€â”€ Run all experiments â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
results = []
print("\n=== HYBRID MODEL ABLATIONS ===")

# A0: Full hybrid (saved model, no retraining)
results.append(run_experiment(
    "A0  Full hybrid (Transformer + XGBoost)",
    X_train_h, y_train_h, X_val_h, y_val_h, X_test_h, y_test_h,
    HYBRID_PARAMS, sp_h,
    saved_model_path=p("demand (MWh)_XGBoost_best_model.txt")
))

# A1: No Transformer embeddings (drop ts_emb_*)
Xtr1 = drop(X_train_h, TS_EMB_COLS)
Xvl1 = drop(X_val_h,   TS_EMB_COLS)
Xte1 = drop(X_test_h,  TS_EMB_COLS)
results.append(run_experiment(
    "A1  Hybrid â€” no Transformer embeddings",
    Xtr1, y_train_h, Xvl1, y_val_h, Xte1, y_test_h,
    HYBRID_PARAMS, sp_h
))

# A2: No COVID features
Xtr2 = drop(X_train_h, COVID_COLS)
Xvl2 = drop(X_val_h,   COVID_COLS)
Xte2 = drop(X_test_h,  COVID_COLS)
results.append(run_experiment(
    "A2  Hybrid â€” no COVID features",
    Xtr2, y_train_h, Xvl2, y_val_h, Xte2, y_test_h,
    HYBRID_PARAMS, sp_h
))

# A3: No demand lags
Xtr3 = drop(X_train_h, LAG_COLS)
Xvl3 = drop(X_val_h,   LAG_COLS)
Xte3 = drop(X_test_h,  LAG_COLS)
results.append(run_experiment(
    "A3  Hybrid â€” no demand lags",
    Xtr3, y_train_h, Xvl3, y_val_h, Xte3, y_test_h,
    HYBRID_PARAMS, sp_h
))

# A4: Weather + calendar only (drop ts_emb + COVID + lags)
drop_all_h = TS_EMB_COLS + COVID_COLS + LAG_COLS
Xtr4 = drop(X_train_h, drop_all_h)
Xvl4 = drop(X_val_h,   drop_all_h)
Xte4 = drop(X_test_h,  drop_all_h)
results.append(run_experiment(
    "A4  Hybrid â€” weather + calendar only",
    Xtr4, y_train_h, Xvl4, y_val_h, Xte4, y_test_h,
    HYBRID_PARAMS, sp_h
))

print("\n=== XGBOOST-ONLY MODEL ABLATIONS ===")

# B0: Full XGBoost-only (saved model, no retraining)
results.append(run_experiment(
    "B0  Full XGBoost-only",
    X_train_b, y_train_b, X_val_b, y_val_b, X_test_b, y_test_b,
    XGB_ONLY_PARAMS, sp_b,
    saved_model_path=px("demand (MWh)_XGBoost_only_best_model.txt")
))

# B1: No COVID features
Xtr5 = drop(X_train_b, COVID_COLS)
Xvl5 = drop(X_val_b,   COVID_COLS)
Xte5 = drop(X_test_b,  COVID_COLS)
results.append(run_experiment(
    "B1  XGBoost-only â€” no COVID features",
    Xtr5, y_train_b, Xvl5, y_val_b, Xte5, y_test_b,
    XGB_ONLY_PARAMS, sp_b
))

# B2: No demand lags
Xtr6 = drop(X_train_b, LAG_COLS)
Xvl6 = drop(X_val_b,   LAG_COLS)
Xte6 = drop(X_test_b,  LAG_COLS)
results.append(run_experiment(
    "B2  XGBoost-only â€” no demand lags",
    Xtr6, y_train_b, Xvl6, y_val_b, Xte6, y_test_b,
    XGB_ONLY_PARAMS, sp_b
))

# B3: Weather + calendar only (drop COVID + lags)
drop_all_b = COVID_COLS + LAG_COLS
Xtr7 = drop(X_train_b, drop_all_b)
Xvl7 = drop(X_val_b,   drop_all_b)
Xte7 = drop(X_test_b,  drop_all_b)
results.append(run_experiment(
    "B3  XGBoost-only â€” weather + calendar only",
    Xtr7, y_train_b, Xvl7, y_val_b, Xte7, y_test_b,
    XGB_ONLY_PARAMS, sp_b
))

# â”€â”€ Save results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
df_results = pd.DataFrame(results)

# Text file
txt_path = p("ablation_results.txt")
with open(txt_path, "w") as f:
    f.write("Ablation Study Results â€” New England Electricity Demand Forecasting\n")
    f.write("=" * 75 + "\n\n")
    f.write(f"{'Experiment':<45}  {'Feats':>5}  {'RMSE (MWh)':>10}  {'MAPE (%)':>8}  {'RÂ² test':>7}  {'RÂ² train':>8}\n")
    f.write("-" * 95 + "\n")
    for _, row in df_results.iterrows():
        f.write(f"{row['Experiment']:<45}  {row['Features']:>5}  "
                f"{row['RMSE (MWh)']:>10.1f}  {row['MAPE (%)']:>8.3f}  "
                f"{row['RÂ² test']:>7.4f}  {row['RÂ² train']:>8.4f}\n")
    f.write("\nNote: A0/B0 use the saved model (no retraining). All others retrain\n")
    f.write("XGBoost with the same Optuna-optimal hyperparameters and early stopping.\n")
    f.write("RMSE and MAPE are computed in original MWh units (inverse-transformed).\n")

# Excel file
xlsx_path = p("ablation_results.xlsx")
df_results.to_excel(xlsx_path, index=False)

print(f"\nResults saved to:\n  {txt_path}\n  {xlsx_path}")


