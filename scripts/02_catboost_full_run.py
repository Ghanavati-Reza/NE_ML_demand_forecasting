from pathlib import Path
"""
Full CatBoost run: Optuna HPO + all diagnostic plots + SHAP +
two-panel comparison figures (CatBoost vs Transformer+XGBoost) +
cross-model SHAP feature ranking figure.
"""
import sys, os, warnings, random
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.image import imread
import shap
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BASE  = str(Path(__file__).resolve().parent.parent)
OUT   = os.path.join(BASE, "catboost_figures")
OUT2P = os.path.join(BASE, "two_panel_figures")
os.makedirs(OUT,   exist_ok=True)
os.makedirs(OUT2P, exist_ok=True)

path_covid    = BASE + r"\COVID19_NE.csv"
path_demand   = BASE + r"\demand_2018_2023.csv"
path_holidays = BASE + r"\date_status_Feb_2020_Mar_2023.csv"
path_weather  = BASE + r"\weather\\"

cities_files = {
    "Boston":     "Boston_weather_new_2018_2023.csv",
    "Bridgeport": "Bridgeport_weather_new_2018_2023.csv",
    "Burlington": "Burlington_weather_new_2018_2023.csv",
    "Portland":   "Portland_weather_new_2018_2023.csv",
    "Providence": "Providence_weather_new_2018_2023.csv",
    "Concord":    "Concord_weather_new_2018_2023.csv",
}
weather_cols = [
    'Temperature_max (Â°F)', 'Temperature_avg (Â°F)', 'Temperature_min (Â°F)',
    'Dew Point_max (Â°F)', 'Dew Point_avg (Â°F)', 'Dew Point_min (Â°F)',
    'Humidity_max (%)', 'Humidity_avg (%)', 'Humidity_min (%)',
    'Wind Speed_max (mph)', 'Wind Speed_avg (mph)', 'Wind Speed_min (mph)',
    'Pressure_max (in)', 'Pressure_avg (in)', 'Pressure_min (in)',
    'Precipitation (in)',
]
covid_cols = [
    "cases", "deaths",
    "covid_case_roll_7", "covid_case_roll_14", "covid_case_growth",
    "covid_death_roll_7", "covid_death_roll_14", "covid_death_growth",
]

# â”€â”€ load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
file_demand = pd.read_csv(path_demand)
file_covid  = pd.read_csv(path_covid)
holidays    = pd.read_csv(path_holidays)

file_demand["date"] = pd.to_datetime(
    file_demand["year"].astype(str)+"-"+file_demand["month"]+"-"+file_demand["day"].astype(str),
    format="%Y-%b-%d")
file_covid["date"] = pd.to_datetime(
    file_covid["year"].astype(str)+"-"+file_covid["month"]+"-"+file_covid["day"].astype(str),
    format="%Y-%b-%d")
holidays["date"] = pd.to_datetime(holidays["date"])
holidays["is_holiday"] = (holidays["status"]=="Holiday").astype(int)
holidays["is_weekend"] = (holidays["status"]=="Weekend").astype(int)
holidays["is_workday"] = (holidays["status"]=="Workday").astype(int)
holidays["is_between_holiday_weekend"] = (holidays["status"]=="Weekday_between_break").astype(int)
holidays = holidays[["date","is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]]

start_date, end_date = "2020-02-01", "2023-03-23"
file_demand = file_demand.query("date >= @start_date and date <= @end_date")
file_covid  = file_covid.query("date >= @start_date and date <= @end_date")

file_covid["covid_case_roll_7"]   = file_covid["cases"].rolling(7).mean()
file_covid["covid_case_roll_14"]  = file_covid["cases"].rolling(14).mean()
file_covid["covid_case_growth"]   = file_covid["cases"].pct_change()
file_covid["covid_death_roll_7"]  = file_covid["deaths"].rolling(7).mean()
file_covid["covid_death_roll_14"] = file_covid["deaths"].rolling(14).mean()
file_covid["covid_death_growth"]  = file_covid["deaths"].pct_change()
file_covid.replace([np.inf, -np.inf], np.nan, inplace=True)

cities = {}
for city, fname in cities_files.items():
    df = pd.read_csv(path_weather + fname)
    df["date"] = pd.to_datetime(
        df["year"].astype(str)+"-"+df["month"]+"-"+df["day"].astype(str), format="%Y-%b-%d")
    cities[city] = df.query("date >= @start_date and date <= @end_date")

feature_blocks = pd.concat([
    cities["Boston"][weather_cols].add_prefix("Boston_"),
    cities["Bridgeport"][weather_cols].add_prefix("Bridgeport_"),
    cities["Burlington"][weather_cols].add_prefix("Burlington_"),
    cities["Portland"][weather_cols].add_prefix("Portland_"),
    cities["Providence"][weather_cols].add_prefix("Providence_"),
    cities["Concord"][weather_cols].add_prefix("Concord_"),
], axis=1)
feature_blocks["date"] = cities["Boston"]["date"].values
feature_blocks = feature_blocks.merge(file_covid[covid_cols+["date"]], on="date", how="inner")

y_raw = file_demand["demand_MWh"].reset_index(drop=True)
df = pd.concat([feature_blocks, y_raw], axis=1)
for l in [1,7,14,30]:
    df[f"demand_lag_{l}"] = df["demand_MWh"].shift(l)
df.dropna(inplace=True)

file_demand = file_demand.reset_index(drop=True)
dates_series = file_demand.loc[df.index,"date"].reset_index(drop=True)
df = df.reset_index(drop=True)
df["date"] = dates_series
df = df.merge(holidays, on="date", how="left")
df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]] = \
    df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]].fillna(0)

cal = pd.to_datetime(df["date"])
df["month"]       = cal.dt.month
df["day_of_week"] = cal.dt.dayofweek
df["day_of_year"] = cal.dt.dayofyear
df["season"]      = ((cal.dt.month % 12) // 3 + 1)
df["is_summer"]   = cal.dt.month.isin([6,7,8]).astype(int)
df["is_winter"]   = cal.dt.month.isin([12,1,2]).astype(int)

# keep dates for plotting before dropping
date_col = df["date"].copy()
df.drop(columns=["date"], inplace=True)

n = len(df)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

TARGET   = "demand_MWh"
features = [c for c in df.columns if c != TARGET]

X_train_r = df[features].iloc[:train_end].values;  y_train_r = df[TARGET].iloc[:train_end].values
X_val_r   = df[features].iloc[train_end:val_end].values; y_val_r = df[TARGET].iloc[train_end:val_end].values
X_test_r  = df[features].iloc[val_end:].values;    y_test_r  = df[TARGET].iloc[val_end:].values
dates_test = date_col.iloc[val_end:].reset_index(drop=True)
months_test = df["month"].iloc[val_end:].values

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_r)
X_val   = scaler.transform(X_val_r)
X_test  = scaler.transform(X_test_r)

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 1 â€” CatBoost Optuna HPO (200 trials)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("=== CatBoost Optuna HPO (200 trials) ===")

def cb_objective(trial):
    params = dict(
        iterations       = trial.suggest_int("iterations", 200, 3000),
        learning_rate    = trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        depth            = trial.suggest_int("depth", 3, 8),
        l2_leaf_reg      = trial.suggest_float("l2_leaf_reg", 1, 10),
        subsample        = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bylevel= trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        random_seed=SEED, verbose=0,
    )
    m = CatBoostRegressor(**params)
    m.fit(X_train, y_train_r, eval_set=(X_val, y_val_r), early_stopping_rounds=50)
    return np.sqrt(mean_squared_error(y_val_r, m.predict(X_val)))

sampler = optuna.samplers.TPESampler(multivariate=True, seed=SEED)
study_cb = optuna.create_study(direction="minimize", sampler=sampler,
                                pruner=optuna.pruners.MedianPruner())
study_cb.optimize(cb_objective, n_trials=200, show_progress_bar=True)
best_cb = study_cb.best_params
print(f"Best val RMSE: {study_cb.best_value:.0f} MWh")
print("Best params:", best_cb)

# Train final CatBoost with best params
cb_model = CatBoostRegressor(**best_cb, random_seed=SEED, verbose=0)
cb_model.fit(X_train, y_train_r, eval_set=(X_val, y_val_r),
             early_stopping_rounds=50)
cb_model.save_model(os.path.join(BASE, "catboost_best_model.cbm"))

preds_cb   = cb_model.predict(X_test)
preds_train_cb = cb_model.predict(X_train)
preds_val_cb   = cb_model.predict(X_val)

rmse_cb = np.sqrt(mean_squared_error(y_test_r, preds_cb))
mape_cb = mape(y_test_r, preds_cb)
r2_cb   = r2_score(y_test_r, preds_cb)
print(f"\nCatBoost test: RMSE={rmse_cb:,.0f} MWh  MAPE={mape_cb:.3f}%  RÂ²={r2_cb:.4f}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 2 â€” CatBoost diagnostic figures (same set as XGBoost-only in ESI)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n=== Generating CatBoost diagnostic figures ===")

BLUE  = "#2563EB"; RED  = "#DC2626"; GREY = "#6B7280"
LBLUE = "#BFDBFE"; VIOL = "#A78BFA"; STBL = "#075985"
plt.rcParams.update({"figure.dpi":150,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False})

# Fig CB1 â€” actual vs predicted
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(dates_test, y_test_r, color=BLUE, lw=1.5, label="Actual")
ax.plot(dates_test, preds_cb, color=RED, lw=1.2, ls="--", label="Predicted")
ax.set_ylabel("Demand (MWh)"); ax.set_xlabel("Date")
ax.set_title("CatBoost: Actual vs. Predicted Daily Electricity Demand (Test Set)")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT, "cb_01_target_vs_predict.png"), dpi=150)
plt.close(); print("  cb_01 done")

# Fig CB2 â€” parity plot
all_splits = [
    (X_train, y_train_r, preds_train_cb, LBLUE, "Training"),
    (X_val,   y_val_r,   preds_val_cb,   VIOL,  "Validation"),
    (X_test,  y_test_r,  preds_cb,       STBL,  "Test"),
]
fig, ax = plt.subplots(figsize=(5,5))
for _, yt, yp, col, lbl in all_splits:
    ax.scatter(yt, yp, s=8, alpha=0.5, color=col, label=lbl)
mn = min(y_train_r.min(), y_test_r.min()); mx = max(y_train_r.max(), y_test_r.max())
ax.plot([mn,mx],[mn,mx],"k--",lw=1)
fit = np.polyfit(y_test_r, preds_cb, 1)
ax.plot([mn,mx], np.polyval(fit,[mn,mx]), "r--", lw=1)
ax.set_xlabel("Actual (MWh)"); ax.set_ylabel("Predicted (MWh)")
ax.set_title("CatBoost: Parity Plot"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_02_parity_plot.png"),dpi=150)
plt.close(); print("  cb_02 done")

# Fig CB3 â€” residuals over time
resid = y_test_r - preds_cb
fig, ax = plt.subplots(figsize=(10,4))
ax.bar(range(len(resid)), resid, color=[RED if r<0 else BLUE for r in resid], alpha=0.7, width=1)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Test Day Index"); ax.set_ylabel("Residual (MWh)")
ax.set_title("CatBoost: Residuals Over Time")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_03_residuals_over_time.png"),dpi=150)
plt.close(); print("  cb_03 done")

# Fig CB4 â€” residual distribution
fig, ax = plt.subplots(figsize=(6,4))
ax.hist(resid, bins=25, color=BLUE, edgecolor="white", alpha=0.85)
ax.axvline(0, color=RED, ls="--", lw=1.2)
ax.set_xlabel("Residual (MWh)"); ax.set_ylabel("Count")
ax.set_title("CatBoost: Residual Distribution")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_04_residual_distribution.png"),dpi=150)
plt.close(); print("  cb_04 done")

# Fig CB5 â€” residuals vs predicted
fig, ax = plt.subplots(figsize=(6,5))
ax.scatter(preds_cb, resid, s=10, alpha=0.6, color=STBL)
ax.axhline(0, color=RED, ls="--", lw=1)
ax.set_xlabel("Predicted (MWh)"); ax.set_ylabel("Residual (MWh)")
ax.set_title("CatBoost: Residuals vs. Predicted")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_05_residuals_vs_predicted.png"),dpi=150)
plt.close(); print("  cb_05 done")

# Fig CB6 â€” MAPE by month
month_names = {10:"Oct",11:"Nov",12:"Dec",1:"Jan",2:"Feb",3:"Mar"}
abs_pct = np.abs(resid / y_test_r) * 100
mape_df = pd.DataFrame({"month": months_test, "abs_pct": abs_pct})
mape_by_m = mape_df.groupby("month")["abs_pct"].mean()
ordered = [m for m in [10,11,12,1,2,3] if m in mape_by_m.index]
vals = [mape_by_m[m] for m in ordered]; labels = [month_names[m] for m in ordered]
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(labels, vals, color=BLUE, edgecolor="white", alpha=0.85)
ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
ax.set_ylabel("MAPE (%)"); ax.set_title("CatBoost: MAPE by Month (Test Set)")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_06_mape_by_month.png"),dpi=150)
plt.close(); print("  cb_06 done")

# Fig CB7 â€” Optuna history
trials_df = study_cb.trials_dataframe()
fig, ax = plt.subplots(figsize=(8,4))
ax.scatter(trials_df["number"], trials_df["value"], s=8, alpha=0.5, color=BLUE)
running_min = trials_df["value"].cummin()
ax.plot(trials_df["number"], running_min, color=RED, lw=1.5)
ax.set_xlabel("Trial"); ax.set_ylabel("Val RMSE (MWh)")
ax.set_title("CatBoost: Optuna Optimization History (200 trials)")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_07_optuna_history.png"),dpi=150)
plt.close(); print("  cb_07 done")

# Fig CB8 â€” Optuna param importance
importances = optuna.importance.get_param_importances(study_cb)
imp_names = list(importances.keys()); imp_vals = list(importances.values())
fig, ax = plt.subplots(figsize=(7,4))
ax.barh(imp_names[::-1], imp_vals[::-1], color=BLUE, alpha=0.85)
ax.set_xlabel("Importance"); ax.set_title("CatBoost: HPO Parameter Importance")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_08_optuna_param_importance.png"),dpi=150)
plt.close(); print("  cb_08 done")

# â”€â”€ SHAP for CatBoost â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n=== Computing CatBoost SHAP values ===")
explainer_cb = shap.TreeExplainer(cb_model)
shap_cb = explainer_cb.shap_values(X_test)
mean_abs_cb = np.abs(shap_cb).mean(axis=0)
shap_df_cb = pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs_cb})
shap_df_cb = shap_df_cb.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
shap_df_cb.index += 1
shap_df_cb.to_csv(os.path.join(BASE,"shap_catboost.csv"))
print("  SHAP computed")

# Fig CB9 â€” SHAP bar
top20 = shap_df_cb.head(20)
fig, ax = plt.subplots(figsize=(8,6))
ax.barh(top20["feature"][::-1], top20["mean_abs_shap"][::-1], color=BLUE, alpha=0.85)
ax.set_xlabel("Mean |SHAP Value|")
ax.set_title("CatBoost: Top-20 Features by SHAP Importance (Test Set)")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_09_SHAP_bar_plot.png"),dpi=150)
plt.close(); print("  cb_09 done")

# Fig CB10 â€” SHAP beeswarm
shap_exp = shap.Explanation(values=shap_cb,
                             data=pd.DataFrame(X_test, columns=features).values,
                             feature_names=features)
fig = plt.figure(figsize=(8,6))
shap.plots.beeswarm(shap_exp, max_display=20, show=False)
plt.title("CatBoost: SHAP Beeswarm (Top-20 Features, Test Set)")
plt.tight_layout(); plt.savefig(os.path.join(OUT,"cb_10_SHAP_beeswarm.png"),dpi=150)
plt.close(); print("  cb_10 done")

# Fig CB11 â€” CatBoost native feature importance
feat_imp = pd.Series(cb_model.get_feature_importance(), index=features).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8,6))
ax.barh(feat_imp.index[:20][::-1], feat_imp.values[:20][::-1], color=BLUE, alpha=0.85)
ax.set_xlabel("Feature Importance (PredictionValuesChange)")
ax.set_title("CatBoost: Top-20 Feature Importance")
fig.tight_layout(); fig.savefig(os.path.join(OUT,"cb_11_feature_importance.png"),dpi=150)
plt.close(); print("  cb_11 done")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 3 â€” Two-panel comparison figures (CatBoost | Transformer+XGBoost)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n=== Creating two-panel comparison figures ===")
HYBRID = BASE  # hybrid figures are in BASE

def two_panel(img_cb, img_hybrid, title, fname):
    """Side-by-side panel: left=CatBoost, right=Transformer+XGBoost."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, img_path, label in zip(axes,
                                    [img_cb, img_hybrid],
                                    ["(a) CatBoost", "(b) Transformer + XGBoost"]):
        if os.path.exists(img_path):
            ax.imshow(imread(img_path))
        else:
            ax.text(0.5, 0.5, "Figure not found", ha="center", va="center")
        ax.axis("off")
        ax.set_title(label, fontsize=12, fontweight="bold", pad=8)
    fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT2P, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {fname}")

# Hybrid figure filenames (from original run in BASE)
H = lambda s: os.path.join(HYBRID, f"demand (MWh)_{s}")

two_panel(
    os.path.join(OUT, "cb_01_target_vs_predict.png"),
    H("01_target_vs_predict.png"),
    "Actual vs. Predicted Daily Electricity Demand â€” Test Set",
    "panel_01_actual_vs_predicted.png")

two_panel(
    os.path.join(OUT, "cb_02_parity_plot.png"),
    H("02_parity_plot.png"),
    "Parity Plot â€” Actual vs. Predicted (All Splits)",
    "panel_02_parity_plot.png")

two_panel(
    os.path.join(OUT, "cb_03_residuals_over_time.png"),
    H("03_residuals_over_time.png"),
    "Residuals Over Time â€” Test Set",
    "panel_03_residuals_over_time.png")

two_panel(
    os.path.join(OUT, "cb_04_residual_distribution.png"),
    H("04_residual_distribution.png"),
    "Residual Distribution â€” Test Set",
    "panel_04_residual_distribution.png")

two_panel(
    os.path.join(OUT, "cb_06_mape_by_month.png"),
    H("06_mape_by_month.png"),
    "MAPE by Month â€” Test Set",
    "panel_05_mape_by_month.png")

two_panel(
    os.path.join(OUT, "cb_09_SHAP_bar_plot.png"),
    H("09_SHAP_bar_plot.png"),
    "Top-20 Features by SHAP Importance (Test Set)",
    "panel_06_SHAP_bar.png")

two_panel(
    os.path.join(OUT, "cb_10_SHAP_beeswarm.png"),
    H("10_SHAP_beeswarm.png"),
    "SHAP Beeswarm Plot â€” Top-20 Features (Test Set)",
    "panel_07_SHAP_beeswarm.png")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 4 â€” Cross-model SHAP feature ranking figure
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n=== Cross-model SHAP feature ranking figure ===")

# Load hybrid XGBoost SHAP from saved txt
shap_hybrid_df = pd.read_csv(
    os.path.join(BASE, "shap_feature_importance.txt"),
    sep=r"\s+", header=None, names=["rank","feature","shap_val"], skiprows=0,
    engine="python", on_bad_lines="skip"
)
# fallback: read as plain text
hybrid_ranks = {}
try:
    import re as _re
    with open(os.path.join(BASE, "shap_feature_importance.txt"), encoding="utf-8") as f:
        rank = 0
        for line in f:
            # match lines like:  1.  feature name here   0.161151
            m = _re.match(r'^\s*\d+\.\s+(.+?)\s+([\d.]+)\s*$', line)
            if m:
                rank += 1
                hybrid_ranks[m.group(1).strip()] = rank
except Exception as e:
    print(f"  Warning loading hybrid shap: {e}")

# CatBoost ranks from our fresh run
cb_ranks = {row["feature"]: idx+1 for idx, row in shap_df_cb.iterrows()}

# Also compute LightGBM SHAP (tabular-only) for a third column
print("  Computing LightGBM SHAP...")
lgb_tr_d = lgb.Dataset(X_train, label=y_train_r)
lgb_vl_d = lgb.Dataset(X_val, label=y_val_r, reference=lgb_tr_d)
lgb_params = dict(objective="regression", metric="rmse", learning_rate=0.05,
                  num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                  min_child_samples=10, verbose=-1, seed=SEED)
lgb_m = lgb.train(lgb_params, lgb_tr_d, num_boost_round=2000,
                  valid_sets=[lgb_vl_d],
                  callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(-1)])
explainer_lgb = shap.TreeExplainer(lgb_m)
shap_lgb = explainer_lgb.shap_values(X_test)
mean_abs_lgb = np.abs(shap_lgb).mean(axis=0)
shap_df_lgb = pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs_lgb})
shap_df_lgb = shap_df_lgb.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
lgb_ranks = {row["feature"]: idx+1 for idx, row in shap_df_lgb.iterrows()}

# Union of top-20 features from CatBoost + hybrid
top_feats_cb  = set(shap_df_cb["feature"].head(20))
top_feats_hyb = set(list(hybrid_ranks.keys())[:20]) if hybrid_ranks else set()
top_feats_lgb = set(shap_df_lgb["feature"].head(20))
top_feats = sorted(top_feats_cb | top_feats_hyb | top_feats_lgb,
                   key=lambda f: cb_ranks.get(f, 999))[:25]

# Build rank matrix
models = ["CatBoost", "Transformer+XGBoost", "LightGBM"]
rank_mat = np.zeros((len(top_feats), 3))
for i, feat in enumerate(top_feats):
    rank_mat[i,0] = cb_ranks.get(feat, len(features)+1)
    rank_mat[i,1] = hybrid_ranks.get(feat, len(features)+1) if hybrid_ranks else len(features)+1
    rank_mat[i,2] = lgb_ranks.get(feat, len(features)+1)

# Mean rank for sorting
mean_rank = rank_mat.mean(axis=1)
sort_idx  = np.argsort(mean_rank)
top_feats  = [top_feats[i] for i in sort_idx]
rank_mat   = rank_mat[sort_idx]

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(rank_mat.T, aspect="auto", cmap="RdYlGn_r", vmin=1, vmax=50)
ax.set_yticks(range(3)); ax.set_yticklabels(models, fontsize=10)
ax.set_xticks(range(len(top_feats)))
ax.set_xticklabels(top_feats, rotation=45, ha="right", fontsize=8)
for i in range(len(top_feats)):
    for j in range(3):
        v = int(rank_mat[i,j])
        txt = str(v) if v <= 150 else "â€”"
        ax.text(i, j, txt, ha="center", va="center", fontsize=7,
                color="white" if v <= 10 else "black")
plt.colorbar(im, ax=ax, label="Feature Rank (lower = more important)")
ax.set_title("Cross-Model SHAP Feature Importance Ranking\n"
             "(Top-25 features; rank among all features in each model)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT2P, "cross_model_shap_ranking.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  cross_model_shap_ranking.png saved")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 5 â€” Save best HPO params
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
import json
result = {
    "model": "CatBoost",
    "test_RMSE": rmse_cb, "test_MAPE": mape_cb, "test_R2": r2_cb,
    "best_params": best_cb,
    "best_val_RMSE": study_cb.best_value,
}
with open(os.path.join(BASE, "catboost_results.json"), "w") as f:
    json.dump(result, f, indent=2)

print(f"\n=== ALL DONE ===")
print(f"CatBoost test: RMSE={rmse_cb:,.0f} MWh  MAPE={mape_cb:.3f}%  RÂ²={r2_cb:.4f}")
print(f"Figures in:  {OUT}")
print(f"Panels in:   {OUT2P}")


