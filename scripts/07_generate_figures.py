from pathlib import Path
"""
Generate all diagnostic figures for CatBoost (best model, 300-trial Optuna)
+ cross-model SHAP feature ranking (CatBoost vs XGBoost vs LightGBM)
"""
import sys, os, warnings, random, json
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import shap
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats

SEED = 42
random.seed(SEED); np.random.seed(SEED)

BASE = str(Path(__file__).resolve().parent.parent)
OUT  = os.path.join(BASE, "catboost_figures")
os.makedirs(OUT, exist_ok=True)

# â”€â”€ Best hyperparameters from 300-trial Optuna run â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
CB_BEST = {
    "iterations":        3000,   # FINAL_ITER (trial best was 739)
    "learning_rate":     0.03284014662414894,
    "depth":             4,
    "l2_leaf_reg":       2.9906809215707293,
    "subsample":         0.8156106039147867,
    "colsample_bylevel": 0.825804563066432,
}
XGB_BEST = {
    "n_estimators":    3000,
    "learning_rate":   0.028168355568302286,
    "max_depth":       3,
    "subsample":       0.4057354685993501,
    "colsample_bytree":0.9883536280863621,
    "reg_alpha":       2.5741382060161935e-07,
    "reg_lambda":      3.1211592819616385e-07,
}
LGB_BEST = {
    "num_leaves":       76,
    "learning_rate":    0.04378926764444521,
    "subsample":        0.9706718893565415,
    "colsample_bytree": 0.8114174386455691,
    "min_child_samples":29,
    "reg_alpha":        0.06873078507248187,
    "reg_lambda":       9.922120412704976,
}

ES_ROUNDS = 50

# â”€â”€ Data pipeline (identical to benchmark_300trials.py) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
covid_cols = ["cases","deaths","covid_case_roll_7","covid_case_roll_14",
              "covid_case_growth","covid_death_roll_7","covid_death_roll_14","covid_death_growth"]

print("Loading data...")
file_demand = pd.read_csv(path_demand)
file_covid  = pd.read_csv(path_covid)
holidays    = pd.read_csv(path_holidays)

for df_, cols in [(file_demand,["year","month","day"]), (file_covid,["year","month","day"])]:
    df_["date"] = pd.to_datetime(
        df_["year"].astype(str)+"-"+df_["month"]+"-"+df_["day"].astype(str), format="%Y-%b-%d")
holidays["date"] = pd.to_datetime(holidays["date"])
for s in ["Holiday","Weekend","Workday","Weekday_between_break"]:
    col = "is_holiday" if s=="Holiday" else ("is_weekend" if s=="Weekend" else
          ("is_workday" if s=="Workday" else "is_between_holiday_weekend"))
    holidays[col] = (holidays["status"]==s).astype(int)
holidays = holidays[["date","is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]]

start_date, end_date = "2020-02-01", "2023-03-23"
file_demand = file_demand.query("date>=@start_date and date<=@end_date")
file_covid  = file_covid.query("date>=@start_date and date<=@end_date")
for w in [7,14]:
    file_covid[f"covid_case_roll_{w}"]  = file_covid["cases"].rolling(w).mean()
    file_covid[f"covid_death_roll_{w}"] = file_covid["deaths"].rolling(w).mean()
file_covid["covid_case_growth"]  = file_covid["cases"].pct_change()
file_covid["covid_death_growth"] = file_covid["deaths"].pct_change()
file_covid.replace([np.inf,-np.inf], np.nan, inplace=True)

cities = {}
for city, fname in cities_files.items():
    d = pd.read_csv(path_weather+fname)
    d["date"] = pd.to_datetime(d["year"].astype(str)+"-"+d["month"]+"-"+d["day"].astype(str),format="%Y-%b-%d")
    cities[city] = d.query("date>=@start_date and date<=@end_date")

feat_blocks = pd.concat([cities[c][weather_cols].add_prefix(c+"_") for c in cities], axis=1)
feat_blocks["date"] = cities["Boston"]["date"].values
feat_blocks = feat_blocks.merge(file_covid[covid_cols+["date"]], on="date", how="inner")

y_raw = file_demand["demand_MWh"].reset_index(drop=True)
df = pd.concat([feat_blocks, y_raw], axis=1)
for l in [1,7,14,30]: df[f"demand_lag_{l}"] = df["demand_MWh"].shift(l)
df.dropna(inplace=True)

fd = file_demand.reset_index(drop=True)
df = df.reset_index(drop=True)
df["date"] = fd["date"].iloc[:len(df)].values
df = df.merge(holidays, on="date", how="left")
df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]] = \
    df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]].fillna(0)

cal = pd.to_datetime(df["date"])
df["month"]=cal.dt.month; df["day_of_week"]=cal.dt.dayofweek; df["day_of_year"]=cal.dt.dayofyear
df["season"]=((cal.dt.month%12)//3+1)
df["is_summer"]=cal.dt.month.isin([6,7,8]).astype(int)
df["is_winter"]=cal.dt.month.isin([12,1,2]).astype(int)
months_all = df["month"].values.copy()
dates_all  = cal.values.copy()
df.drop(columns=["date"], inplace=True)

n = len(df); train_end=int(n*0.70); val_end=int(n*0.85)
TARGET = "demand_MWh"
features = [c for c in df.columns if c!=TARGET]

Xtr = df[features].iloc[:train_end].values
ytr = df[TARGET].iloc[:train_end].values
Xvl = df[features].iloc[train_end:val_end].values
yvl = df[TARGET].iloc[train_end:val_end].values
Xte = df[features].iloc[val_end:].values
yte = df[TARGET].iloc[val_end:].values
dates_te = dates_all[val_end:]
months_te = months_all[val_end:]

scaler = StandardScaler().fit(Xtr)
Xtr_s = scaler.transform(Xtr)
Xvl_s = scaler.transform(Xvl)
Xte_s = scaler.transform(Xte)

# â”€â”€ Train CatBoost â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Training CatBoost (final model)...")
cb = CatBoostRegressor(**CB_BEST, random_seed=SEED, verbose=0)
cb.fit(Xtr_s, ytr, eval_set=(Xvl_s, yvl), early_stopping_rounds=ES_ROUNDS)
ypred_cb = cb.predict(Xte_s)

rmse_cb = np.sqrt(mean_squared_error(yte, ypred_cb))
mape_cb = np.mean(np.abs((yte - ypred_cb) / yte)) * 100
r2_cb   = r2_score(yte, ypred_cb)
print(f"  CatBoost  RMSE={rmse_cb:,.1f}  MAPE={mape_cb:.3f}%  RÂ²={r2_cb:.4f}")

# â”€â”€ Train XGBoost â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Training XGBoost (for SHAP comparison)...")
xgb_m = xgb.XGBRegressor(**XGB_BEST, early_stopping_rounds=ES_ROUNDS,
                           tree_method="hist", random_state=SEED, verbosity=0)
xgb_m.fit(Xtr_s, ytr, eval_set=[(Xvl_s,yvl)], verbose=False)
ypred_xgb = xgb_m.predict(Xte_s)

# â”€â”€ Train LightGBM â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Training LightGBM (for SHAP comparison)...")
p_lgb = dict(**LGB_BEST, objective="regression", metric="rmse", verbose=-1, seed=SEED)
d_tr = lgb.Dataset(Xtr_s, label=ytr); d_vl = lgb.Dataset(Xvl_s, label=yvl, reference=d_tr)
lgb_m = lgb.train(p_lgb, d_tr, num_boost_round=3000, valid_sets=[d_vl],
                  callbacks=[lgb.early_stopping(ES_ROUNDS,verbose=False), lgb.log_evaluation(-1)])
ypred_lgb = lgb_m.predict(Xte_s)

# â”€â”€ SHAP values â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Computing SHAP values...")
shap_cb  = shap.TreeExplainer(cb).shap_values(Xte_s)
shap_xgb = shap.TreeExplainer(xgb_m).shap_values(Xte_s)
shap_lgb = shap.TreeExplainer(lgb_m).shap_values(Xte_s)

mean_abs_cb  = np.abs(shap_cb).mean(0)
mean_abs_xgb = np.abs(shap_xgb).mean(0)
mean_abs_lgb = np.abs(shap_lgb).mean(0)

def ranks(arr):
    order = np.argsort(-arr)
    r = np.empty_like(order); r[order] = np.arange(1, len(arr)+1)
    return r

rank_cb  = ranks(mean_abs_cb)
rank_xgb = ranks(mean_abs_xgb)
rank_lgb = ranks(mean_abs_lgb)

# â”€â”€ Style helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BLUE   = "#1F77B4"
ORANGE = "#FF7F0E"
GRAY   = "#7F7F7F"
GREEN  = "#2CA02C"

def savefig(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 1: Actual vs Predicted over time
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(dates_te, yte,      color=BLUE,   lw=1.2, label="Actual")
ax.plot(dates_te, ypred_cb, color=ORANGE, lw=1.0, alpha=0.85, label="CatBoost")
ax.set_xlabel("Date"); ax.set_ylabel("Demand (MWh)")
ax.set_title(f"Figure 1 â€” Actual vs. Predicted  (RMSE={rmse_cb:,.0f} MWh, RÂ²={r2_cb:.3f})", fontsize=11)
ax.legend(); fig.tight_layout()
savefig(fig, "01_target_vs_predict.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 2: Parity plot
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(yte, ypred_cb, s=12, alpha=0.5, color=BLUE)
mn, mx = yte.min(), yte.max()
ax.plot([mn,mx],[mn,mx], "r--", lw=1.2, label="Perfect fit")
ax.set_xlabel("Actual demand (MWh)"); ax.set_ylabel("Predicted demand (MWh)")
ax.set_title("Figure 2 â€” Parity Plot"); ax.legend()
fig.tight_layout()
savefig(fig, "02_parity_plot.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 3: Residuals over time
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
resid = yte - ypred_cb
fig, ax = plt.subplots(figsize=(12, 3))
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.scatter(dates_te, resid, s=8, alpha=0.5, color=BLUE)
ax.set_xlabel("Date"); ax.set_ylabel("Residual (MWh)")
ax.set_title("Figure 3 â€” Residuals Over Time"); fig.tight_layout()
savefig(fig, "03_residuals_over_time.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 4: Residual distribution
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(resid, bins=40, color=BLUE, edgecolor="white")
axes[0].set_xlabel("Residual (MWh)"); axes[0].set_ylabel("Count")
axes[0].set_title("Residual Distribution")
stats.probplot(resid, dist="norm", plot=axes[1])
axes[1].set_title("Q-Q Plot"); fig.suptitle("Figure 4 â€” Residual Diagnostics", fontsize=11)
fig.tight_layout()
savefig(fig, "04_residual_distribution.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 5: MAPE by month
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
mape_by_month = {}
for m in range(1, 13):
    mask = months_te == m
    if mask.sum() > 0:
        mape_by_month[m] = np.mean(np.abs((yte[mask]-ypred_cb[mask])/yte[mask]))*100

fig, ax = plt.subplots(figsize=(9, 4))
months_list = sorted(mape_by_month.keys())
vals = [mape_by_month[m] for m in months_list]
bars = ax.bar([month_names[m-1] for m in months_list], vals, color=BLUE, edgecolor="white")
ax.set_xlabel("Month"); ax.set_ylabel("MAPE (%)"); ax.set_title("Figure 5 â€” MAPE by Month")
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=8)
fig.tight_layout()
savefig(fig, "05_mape_by_month.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 6: SHAP bar plot (top 20)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
top20_idx = np.argsort(-mean_abs_cb)[:20]
top20_names = [features[i] for i in top20_idx]
top20_vals  = mean_abs_cb[top20_idx]

fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(range(20), top20_vals[::-1], color=BLUE)
ax.set_yticks(range(20)); ax.set_yticklabels(top20_names[::-1], fontsize=8)
ax.set_xlabel("Mean |SHAP| (MWh)"); ax.set_title("Figure 6 â€” SHAP Feature Importance (CatBoost, Top 20)")
fig.tight_layout()
savefig(fig, "06_SHAP_bar_plot.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 7: SHAP beeswarm (top 20)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig = plt.figure(figsize=(9, 7))
shap_exp = shap.Explanation(values=shap_cb, data=Xte_s, feature_names=features)
shap.plots.beeswarm(shap_exp, max_display=20, show=False)
plt.title("Figure 7 â€” SHAP Beeswarm (CatBoost, Top 20)")
plt.tight_layout()
savefig(fig, "07_SHAP_beeswarm.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 8: CatBoost native feature importance
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fi = cb.get_feature_importance()
top_idx = np.argsort(-fi)[:20]

fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(range(20), fi[top_idx][::-1], color=GREEN)
ax.set_yticks(range(20)); ax.set_yticklabels([features[i] for i in top_idx][::-1], fontsize=8)
ax.set_xlabel("Feature Importance (%)"); ax.set_title("Figure 8 â€” CatBoost Feature Importance (Top 20)")
fig.tight_layout()
savefig(fig, "08_catboost_feature_importance.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 9: Learning curve (train vs val loss)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
evals = cb.get_evals_result()
tr_loss = evals.get("learn",{}).get("RMSE",[])
vl_loss = evals.get("validation",{}).get("RMSE",[])

if tr_loss and vl_loss:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(tr_loss, color=BLUE,   label="Train RMSE")
    ax.plot(vl_loss, color=ORANGE, label="Val RMSE")
    ax.set_xlabel("Iteration"); ax.set_ylabel("RMSE (MWh)")
    ax.set_title("Figure 9 â€” CatBoost Learning Curve"); ax.legend()
    fig.tight_layout()
    savefig(fig, "09_learning_curve.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 10: Cross-model SHAP ranking (CatBoost vs XGBoost vs LightGBM)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Building cross-model SHAP ranking figure...")
# Get top 25 features by CatBoost SHAP rank
top25_idx   = np.argsort(-mean_abs_cb)[:25]
top25_names = [features[i] for i in top25_idx]

rank_cb_top  = rank_cb[top25_idx]
rank_xgb_top = rank_xgb[top25_idx]
rank_lgb_top = rank_lgb[top25_idx]

# Sort by CatBoost rank (ascending = most important at top)
sort_order = np.argsort(rank_cb_top)
top25_names_s  = [top25_names[i]  for i in sort_order]
rank_cb_s  = rank_cb_top[sort_order]
rank_xgb_s = rank_xgb_top[sort_order]
rank_lgb_s = rank_lgb_top[sort_order]

fig, ax = plt.subplots(figsize=(10, 9))
x = np.arange(25)
w = 0.25
ax.barh(x - w, rank_cb_s[::-1],  w, label="CatBoost",  color="#2196F3")
ax.barh(x,     rank_xgb_s[::-1], w, label="XGBoost",   color="#FF9800")
ax.barh(x + w, rank_lgb_s[::-1], w, label="LightGBM",  color="#4CAF50")
ax.set_yticks(x); ax.set_yticklabels(top25_names_s[::-1], fontsize=8)
ax.set_xlabel("Feature Rank (lower = more important)")
ax.set_title("Figure 10 â€” Cross-Model SHAP Feature Ranking (Top 25 by CatBoost)", fontsize=11)
ax.legend(loc="upper left")
ax.invert_xaxis()
fig.tight_layout()
savefig(fig, "10_cross_model_SHAP_ranking.png")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Figure 11: Heatmap version of cross-model SHAP ranking
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
import matplotlib.colors as mcolors

rank_matrix = np.column_stack([rank_cb_s, rank_xgb_s, rank_lgb_s])  # shape (25,3)

fig, ax = plt.subplots(figsize=(5, 9))
im = ax.imshow(rank_matrix, aspect="auto", cmap="RdYlGn_r",
               vmin=1, vmax=len(features))
ax.set_xticks([0,1,2])
ax.set_xticklabels(["CatBoost","XGBoost","LightGBM"], fontsize=10, fontweight="bold")
ax.set_yticks(range(25))
ax.set_yticklabels(top25_names_s, fontsize=8)
for i in range(25):
    for j, r in enumerate([rank_cb_s[i], rank_xgb_s[i], rank_lgb_s[i]]):
        ax.text(j, i, str(int(r)), ha="center", va="center", fontsize=7,
                color="white" if r > 60 else "black")
plt.colorbar(im, ax=ax, label="Feature rank")
ax.set_title("Figure 11 â€” SHAP Rank Heatmap\n(Top 25 features by CatBoost)", fontsize=10)
fig.tight_layout()
savefig(fig, "11_cross_model_SHAP_heatmap.png")

# â”€â”€ Save CatBoost best params for Table 1 â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
cb_params_out = {
    "model": "CatBoost",
    "RMSE_MWh": round(rmse_cb, 1),
    "MAPE_pct":  round(mape_cb, 3),
    "R2":        round(r2_cb, 4),
    "best_params": {
        "iterations (final)": 3000,
        "learning_rate":       round(CB_BEST["learning_rate"], 5),
        "depth":               CB_BEST["depth"],
        "l2_leaf_reg":         round(CB_BEST["l2_leaf_reg"], 4),
        "subsample":           round(CB_BEST["subsample"], 4),
        "colsample_bylevel":   round(CB_BEST["colsample_bylevel"], 4),
    },
    "top10_features_by_shap": [
        {"rank": int(i+1), "feature": features[idx], "mean_abs_shap": round(float(mean_abs_cb[idx]), 4)}
        for i, idx in enumerate(np.argsort(-mean_abs_cb)[:10])
    ]
}
with open(os.path.join(BASE, "catboost_best_params.json"), "w") as f:
    json.dump(cb_params_out, f, indent=2)
print(f"\nParams saved to catboost_best_params.json")

print(f"\nAll figures saved to {OUT}")
print(f"  CatBoost final: RMSE={rmse_cb:,.1f} MWh  MAPE={mape_cb:.3f}%  RÂ²={r2_cb:.4f}")


