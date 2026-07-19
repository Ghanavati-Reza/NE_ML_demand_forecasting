from pathlib import Path
"""Extract CatBoost test-set SHAP rankings for manuscript paragraphs."""
import sys, warnings, random, json
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import shap
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42; random.seed(SEED); np.random.seed(SEED)
BASE = str(Path(__file__).resolve().parent.parent)

CB_BEST = dict(iterations=3000, learning_rate=0.03284014662414894,
               depth=4, l2_leaf_reg=2.9906809215707293,
               subsample=0.8156106039147867, colsample_bylevel=0.825804563066432)

path_covid    = BASE + r"\COVID19_NE.csv"
path_demand   = BASE + r"\demand_2018_2023.csv"
path_holidays = BASE + r"\date_status_Feb_2020_Mar_2023.csv"
path_weather  = BASE + r"\weather\\"
cities_files = {"Boston":"Boston_weather_new_2018_2023.csv",
                "Bridgeport":"Bridgeport_weather_new_2018_2023.csv",
                "Burlington":"Burlington_weather_new_2018_2023.csv",
                "Portland":"Portland_weather_new_2018_2023.csv",
                "Providence":"Providence_weather_new_2018_2023.csv",
                "Concord":"Concord_weather_new_2018_2023.csv"}
weather_cols = ['Temperature_max (Â°F)','Temperature_avg (Â°F)','Temperature_min (Â°F)',
    'Dew Point_max (Â°F)','Dew Point_avg (Â°F)','Dew Point_min (Â°F)',
    'Humidity_max (%)','Humidity_avg (%)','Humidity_min (%)',
    'Wind Speed_max (mph)','Wind Speed_avg (mph)','Wind Speed_min (mph)',
    'Pressure_max (in)','Pressure_avg (in)','Pressure_min (in)','Precipitation (in)']
covid_cols = ["cases","deaths","covid_case_roll_7","covid_case_roll_14",
              "covid_case_growth","covid_death_roll_7","covid_death_roll_14","covid_death_growth"]

print("Loading data...")
start_date, end_date = "2020-02-01","2023-03-23"
file_demand = pd.read_csv(path_demand)
file_covid  = pd.read_csv(path_covid)
holidays    = pd.read_csv(path_holidays)
for df_ in [file_demand, file_covid]:
    df_["date"] = pd.to_datetime(df_["year"].astype(str)+"-"+df_["month"]+"-"+df_["day"].astype(str), format="%Y-%b-%d")
holidays["date"] = pd.to_datetime(holidays["date"])
for s in ["Holiday","Weekend","Workday","Weekday_between_break"]:
    col = {"Holiday":"is_holiday","Weekend":"is_weekend","Workday":"is_workday",
           "Weekday_between_break":"is_between_holiday_weekend"}[s]
    holidays[col] = (holidays["status"]==s).astype(int)
holidays = holidays[["date","is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]]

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
    d["date"] = pd.to_datetime(d["year"].astype(str)+"-"+d["month"]+"-"+d["day"].astype(str), format="%Y-%b-%d")
    cities[city] = d.query("date>=@start_date and date<=@end_date")

feat_blocks = pd.concat([cities[c][weather_cols].add_prefix(c+"_") for c in cities], axis=1)
feat_blocks["date"] = cities["Boston"]["date"].values
feat_blocks = feat_blocks.merge(file_covid[covid_cols+["date"]], on="date", how="inner")
y_raw = file_demand["demand_MWh"].reset_index(drop=True)
df = pd.concat([feat_blocks, y_raw], axis=1)
for l in [1,7,14,30]:
    df[f"demand_lag_{l}"] = df["demand_MWh"].shift(l)
df.dropna(inplace=True)
fd = file_demand.reset_index(drop=True)
df = df.reset_index(drop=True)
df["date"] = fd["date"].iloc[:len(df)].values
df = df.merge(holidays, on="date", how="left")
df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]] = \
    df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]].fillna(0)
cal = pd.to_datetime(df["date"])
df["month"]=cal.dt.month; df["day_of_week"]=cal.dt.dayofweek
df["day_of_year"]=cal.dt.dayofyear; df["season"]=((cal.dt.month%12)//3+1)
df["is_summer"]=cal.dt.month.isin([6,7,8]).astype(int)
df["is_winter"]=cal.dt.month.isin([12,1,2]).astype(int)
df.drop(columns=["date"], inplace=True)

TARGET = "demand_MWh"
features = [c for c in df.columns if c != TARGET]
n = len(df); tr = int(n*0.70); va = int(n*0.85)

X_tr = df[features].values[:tr];  y_tr = df[TARGET].values[:tr]
X_va = df[features].values[tr:va]; y_va = df[TARGET].values[tr:va]
X_te = df[features].values[va:];  y_te = df[TARGET].values[va:]

sc = StandardScaler().fit(X_tr)
X_tr_s, X_va_s, X_te_s = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)

print("Training CatBoost...")
cb = CatBoostRegressor(**CB_BEST, eval_metric='RMSE', random_seed=SEED, verbose=200)
cb.fit(X_tr_s, y_tr, eval_set=(X_va_s, y_va), early_stopping_rounds=50)

print("Computing SHAP on test set...")
explainer = shap.TreeExplainer(cb)
sv_te = explainer.shap_values(X_te_s)
mean_abs_te = np.abs(sv_te).mean(axis=0)

order_te = np.argsort(-mean_abs_te)
ranks_te = {features[i]: int(r+1) for r, i in enumerate(order_te)}
shap_te  = {features[i]: float(mean_abs_te[i]) for i in range(len(features))}

print("Computing SHAP on training set...")
sv_tr = explainer.shap_values(X_tr_s)
mean_abs_tr = np.abs(sv_tr).mean(axis=0)

order_tr = np.argsort(-mean_abs_tr)
ranks_tr = {features[i]: int(r+1) for r, i in enumerate(order_tr)}
shap_tr  = {features[i]: float(mean_abs_tr[i]) for i in range(len(features))}

print("\n=== TOP 30 TEST-SET SHAP FEATURES (CatBoost) ===")
for r, idx in enumerate(order_te[:30]):
    fn = features[idx]
    print(f"  Rank {r+1:3d}: {fn:50s}  SHAP={mean_abs_te[idx]:8.1f} MWh")

print("\n=== COVID FEATURES â€” TRAIN vs TEST SHAP ===")
for c in covid_cols:
    if c in ranks_te:
        delta = ranks_tr[c] - ranks_te[c]
        sign = f"+{delta}" if delta > 0 else str(delta)
        print(f"  {c:35s}  train_rank={ranks_tr[c]:3d} ({shap_tr[c]:.1f} MWh)  "
              f"test_rank={ranks_te[c]:3d} ({shap_te[c]:.1f} MWh)  delta={sign}")

out = {"feature_cols": features,
       "train_ranks": ranks_tr, "train_shap_mwh": shap_tr,
       "test_ranks":  ranks_te, "test_shap_mwh":  shap_te}
with open(BASE + r"\catboost_shap_values.json","w") as f:
    json.dump(out, f, indent=2)
print("\nSaved catboost_shap_values.json")


