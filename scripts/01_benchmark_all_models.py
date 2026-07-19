from pathlib import Path
"""
Unified benchmark: ALL 10 models with 300 Optuna trials, seed=42.
Tabular-only: RF, LightGBM, CatBoost, XGBoost (118 features)
Sequence-only: LSTM, Standalone Transformer
Hybrid (150 = 118 + 32 Transformer embeddings): XGBoost, LightGBM, CatBoost, RF
"""
import sys, os, warnings, random, json, time
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

SEED = 42; N_TRIALS = 300
# Same early stopping as original paper (Transformer patience=10, XGBoost rounds=50)
ES_ROUNDS  = 50   # tree model early stopping rounds (same as paper XGBoost HPO)
ES_PATIENCE = 10  # neural model patience (same as paper Transformer)
MAX_EPOCHS  = 50  # max epochs per trial (same as paper EPOCHS=50)
# Cap trial iterations to keep HPO fast; final models use higher limit
TRIAL_ITER  = 1000
FINAL_ITER  = 3000
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BASE = str(Path(__file__).resolve().parent.parent)
DEVICE = "cpu"

# â”€â”€ data pipeline (identical to original paper) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
df["date"] = fd.loc[df.index, "date"].values if "date" not in df.columns else df["date"]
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
df.drop(columns=["date"], inplace=True)

n = len(df); train_end=int(n*0.70); val_end=int(n*0.85)
TARGET = "demand_MWh"
features = [c for c in df.columns if c!=TARGET]

Xtr = df[features].iloc[:train_end].values;    ytr = df[TARGET].iloc[:train_end].values
Xvl = df[features].iloc[train_end:val_end].values; yvl = df[TARGET].iloc[train_end:val_end].values
Xte = df[features].iloc[val_end:].values;     yte = df[TARGET].iloc[val_end:].values
months_test = months_all[val_end:]

sc = StandardScaler()
Xtr_s = sc.fit_transform(Xtr); Xvl_s = sc.transform(Xvl); Xte_s = sc.transform(Xte)

scy = StandardScaler()
ytr_s = scy.fit_transform(ytr.reshape(-1,1)).ravel()
yvl_s = scy.transform(yvl.reshape(-1,1)).ravel()
yte_s = scy.transform(yte.reshape(-1,1)).ravel()

def inv_y(a): return scy.inverse_transform(a.reshape(-1,1)).ravel()
def rmse(a,b): return float(np.sqrt(mean_squared_error(a,b)))
def mape(a,b): return float(np.mean(np.abs((a-b)/a))*100)
def report(label, yt, yp):
    r=rmse(yt,yp); m=mape(yt,yp); r2=r2_score(yt,yp)
    print(f"  {label:<45}  RMSE={r:>9,.1f}  MAPE={m:.3f}%  RÂ²={r2:.4f}")
    return r, m, float(r2)

all_results = {}
sampler = lambda: optuna.samplers.TPESampler(multivariate=True, seed=SEED)
pruner  = lambda: optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=0)

def run_study(name, objective_fn, n_trials=N_TRIALS):
    print(f"\n{'='*60}\n  {name} â€” {n_trials} Optuna trials\n{'='*60}")
    s = optuna.create_study(direction="minimize", sampler=sampler(), pruner=pruner())
    s.optimize(objective_fn, n_trials=n_trials, show_progress_bar=True)
    print(f"  Best val RMSE: {s.best_value:,.0f} MWh  params: {s.best_params}")
    return s

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 1. Random Forest
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def rf_obj(trial):
    p = dict(
        n_estimators     = trial.suggest_int("n_estimators", 100, 800),
        max_features     = trial.suggest_float("max_features", 0.1, 1.0),
        max_depth        = trial.suggest_int("max_depth", 3, 20, log=True),
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10),
        n_jobs=-1, random_state=SEED
    )
    m = RandomForestRegressor(**p)
    m.fit(Xtr_s, ytr)
    return rmse(yvl, m.predict(Xvl_s))

s = run_study("Random Forest (tabular)", rf_obj)
rf_params = {k: v for k, v in s.best_params.items() if k != "n_estimators"}
rf_best = RandomForestRegressor(**rf_params, n_estimators=1000,
                                 n_jobs=-1, random_state=SEED)
rf_best.fit(Xtr_s, ytr)
all_results["Random Forest"] = report("Random Forest", yte, rf_best.predict(Xte_s))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 2. LightGBM
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def lgb_obj(trial):
    p = dict(
        num_leaves       = trial.suggest_int("num_leaves", 15, 127),
        learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample        = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_samples= trial.suggest_int("min_child_samples", 5, 50),
        reg_alpha        = trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        reg_lambda       = trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
        objective="regression", metric="rmse", verbose=-1, seed=SEED
    )
    d_tr = lgb.Dataset(Xtr_s, label=ytr)
    d_vl = lgb.Dataset(Xvl_s, label=yvl, reference=d_tr)
    m = lgb.train(p, d_tr, num_boost_round=TRIAL_ITER, valid_sets=[d_vl],
                  callbacks=[lgb.early_stopping(ES_ROUNDS,verbose=False), lgb.log_evaluation(-1)])
    return rmse(yvl, m.predict(Xvl_s))

s = run_study("LightGBM (tabular)", lgb_obj)
p = dict(**s.best_params, objective="regression", metric="rmse", verbose=-1, seed=SEED)
d_tr = lgb.Dataset(Xtr_s, label=ytr); d_vl = lgb.Dataset(Xvl_s, label=yvl, reference=d_tr)
lgb_best = lgb.train(p, d_tr, num_boost_round=FINAL_ITER, valid_sets=[d_vl],
                     callbacks=[lgb.early_stopping(ES_ROUNDS,verbose=False), lgb.log_evaluation(-1)])
all_results["LightGBM"] = report("LightGBM", yte, lgb_best.predict(Xte_s))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 3. CatBoost
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def cb_obj(trial):
    p = dict(
        iterations        = trial.suggest_int("iterations", 200, TRIAL_ITER),
        learning_rate     = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        depth             = trial.suggest_int("depth", 3, 8),
        l2_leaf_reg       = trial.suggest_float("l2_leaf_reg", 1, 10),
        subsample         = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bylevel = trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        random_seed=SEED, verbose=0
    )
    m = CatBoostRegressor(**p)
    m.fit(Xtr_s, ytr, eval_set=(Xvl_s, yvl), early_stopping_rounds=ES_ROUNDS)
    return rmse(yvl, m.predict(Xvl_s))

s = run_study("CatBoost (tabular)", cb_obj)
cb_params = {k: v for k, v in s.best_params.items() if k != "iterations"}
cb_best = CatBoostRegressor(**cb_params, iterations=FINAL_ITER, random_seed=SEED, verbose=0)
cb_best.fit(Xtr_s, ytr, eval_set=(Xvl_s, yvl), early_stopping_rounds=ES_ROUNDS)
all_results["CatBoost"] = report("CatBoost", yte, cb_best.predict(Xte_s))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 4. XGBoost (tabular-only baseline)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def xgb_obj(trial):
    p = dict(
        n_estimators    = trial.suggest_int("n_estimators", 200, TRIAL_ITER),
        learning_rate   = trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        max_depth       = trial.suggest_int("max_depth", 3, 8),
        subsample       = trial.suggest_float("subsample", 0.4, 1.0),
        colsample_bytree= trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_alpha       = trial.suggest_float("reg_alpha", 1e-8, 2.0, log=True),
        reg_lambda      = trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
        tree_method="hist", random_state=SEED, verbosity=0
    )
    m = xgb.XGBRegressor(**p, early_stopping_rounds=ES_ROUNDS)
    m.fit(Xtr_s, ytr, eval_set=[(Xvl_s,yvl)], verbose=False)
    return rmse(yvl, m.predict(Xvl_s))

s = run_study("XGBoost (tabular)", xgb_obj)
xgb_params = {k: v for k, v in s.best_params.items() if k != "n_estimators"}
xgb_tab = xgb.XGBRegressor(**xgb_params, n_estimators=FINAL_ITER,
                             early_stopping_rounds=ES_ROUNDS,
                             tree_method="hist", random_state=SEED, verbosity=0)
xgb_tab.fit(Xtr_s, ytr, eval_set=[(Xvl_s,yvl)], verbose=False)
all_results["XGBoost"] = report("XGBoost", yte, xgb_tab.predict(Xte_s))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# 5 & 6. LSTM / Standalone Transformer â€” sequence models
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
SEQ_LEN = 30
ts_idx = [features.index(c) for c in covid_cols +
          ["demand_lag_1","demand_lag_7","demand_lag_14","demand_lag_30"] if c in features]

Xs_all = np.vstack([Xtr_s, Xvl_s, Xte_s])[:, ts_idx]
ys_all = np.concatenate([ytr_s, yvl_s, yte_s])

def build_seqs(Xd, yd, L):
    Xs_, ys_ = [], []
    for i in range(L, len(Xd)):
        Xs_.append(Xd[i-L:i]); ys_.append(yd[i])
    return np.array(Xs_,dtype=np.float32), np.array(ys_,dtype=np.float32)

X_seq, y_seq = build_seqs(Xs_all, ys_all, SEQ_LEN)
s_tr = train_end - SEQ_LEN; s_vl = val_end - SEQ_LEN

Xst = torch.tensor(X_seq[:s_tr]);     yst_ = torch.tensor(y_seq[:s_tr])
Xsv = torch.tensor(X_seq[s_tr:s_vl]); ysv_ = torch.tensor(y_seq[s_tr:s_vl])
Xse = torch.tensor(X_seq[s_vl:])
yte_seq = yte[-len(X_seq[s_vl:]):]

IN_DIM = len(ts_idx)

class PE(nn.Module):
    def __init__(self, d, mx=300):
        super().__init__()
        pe = torch.zeros(mx,d); pos=torch.arange(mx).unsqueeze(1).float()
        div=torch.exp(torch.arange(0,d,2).float()*(-np.log(10000)/d))
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer("pe",pe.unsqueeze(0))
    def forward(self,x): return x+self.pe[:,:x.size(1)]

class TFModel(nn.Module):
    def __init__(self, d, nh, nl, dr):
        super().__init__()
        self.proj=nn.Linear(IN_DIM,d); self.pe=PE(d)
        enc=nn.TransformerEncoderLayer(d,nh,dropout=dr,batch_first=True)
        self.enc=nn.TransformerEncoder(enc,nl)
        self.fc=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.fc(self.enc(self.pe(self.proj(x)))[:,-1]).squeeze(-1)

class LSTMModel(nn.Module):
    def __init__(self, h, nl, dr):
        super().__init__()
        self.lstm=nn.LSTM(IN_DIM,h,nl,batch_first=True,dropout=dr if nl>1 else 0)
        self.fc=nn.Linear(h,1)
    def forward(self,x): return self.fc(self.lstm(x)[0][:,-1]).squeeze(-1)

def train_seq_model(model, lr, epochs=MAX_EPOCHS, patience=ES_PATIENCE):
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    lf=nn.MSELoss()
    loader=DataLoader(TensorDataset(Xst,yst_),batch_size=32,shuffle=False)
    best,no_imp,best_sd=1e9,0,None
    for ep in range(epochs):
        model.train()
        for xb,yb in loader:
            p=model(xb); l=lf(p,yb); opt.zero_grad(); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl=lf(model(Xsv),ysv_).item()
        if vl<best: best=vl; best_sd={k:v.clone() for k,v in model.state_dict().items()}; no_imp=0
        else: no_imp+=1
        if no_imp>=patience: break
    model.load_state_dict(best_sd)
    return best

# LSTM Optuna
def lstm_obj(trial):
    h  = trial.suggest_categorical("hidden", [64,128,256])
    nl = trial.suggest_int("num_layers", 1, 3)
    dr = trial.suggest_float("dropout", 0.0, 0.4)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    m  = LSTMModel(h, nl, dr)
    vl = train_seq_model(m, lr)
    return vl

s = run_study("LSTM", lstm_obj)
bp = s.best_params
lstm_final = LSTMModel(bp["hidden"], bp["num_layers"], bp["dropout"])
train_seq_model(lstm_final, bp["lr"], epochs=100, patience=ES_PATIENCE)
lstm_final.eval()
with torch.no_grad():
    preds_lstm = inv_y(lstm_final(Xse).numpy())
all_results["LSTM"] = report("LSTM", yte_seq, preds_lstm)

# Standalone Transformer Optuna
def tf_obj(trial):
    d  = trial.suggest_categorical("d_model", [32,64,128])
    nh = trial.suggest_categorical("nhead", [2,4,8])
    nl = trial.suggest_int("num_layers", 1, 4)
    dr = trial.suggest_float("dropout", 0.0, 0.4)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    if d % nh != 0: return 1e9  # invalid
    m  = TFModel(d, nh, nl, dr)
    vl = train_seq_model(m, lr)
    return vl

s = run_study("Standalone Transformer", tf_obj)
bp = s.best_params
d=bp["d_model"]; nh=bp["nhead"]
if d % nh != 0: d = nh * (d // nh)
tf_final = TFModel(d, nh, bp["num_layers"], bp["dropout"])
train_seq_model(tf_final, bp["lr"], epochs=100, patience=ES_PATIENCE)
tf_final.eval()
with torch.no_grad():
    preds_tf = inv_y(tf_final(Xse).numpy())
all_results["Standalone Transformer"] = report("Standalone Transformer", yte_seq, preds_tf)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# HYBRID MODELS â€” train Transformer encoder once, then Optuna-tune regressor
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n" + "="*60)
print("  Training Transformer encoder for hybrid features...")
print("="*60)

EMBED_DIM = 32

class TFEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(IN_DIM,64); self.pe=PE(64)
        enc=nn.TransformerEncoderLayer(64,nhead=4,dropout=0.1,batch_first=True)
        self.enc=nn.TransformerEncoder(enc,num_layers=2)
        self.emb=nn.Linear(64,EMBED_DIM)
        self.head=nn.Linear(EMBED_DIM,1)
    def encode(self,x): return self.emb(self.enc(self.pe(self.proj(x)))[:,-1])
    def forward(self,x): return self.head(self.encode(x)).squeeze(-1)

enc_model = TFEncoder()
train_seq_model(enc_model, lr=1e-3, epochs=100, patience=ES_PATIENCE)
enc_model.eval()

X_seq_all_t = torch.tensor(X_seq, dtype=torch.float32)
with torch.no_grad():
    emb_all = enc_model.encode(X_seq_all_t).numpy()   # (N-SEQ_LEN, 32)

# Align tabular with embedding rows
tab_all = np.vstack([Xtr_s, Xvl_s, Xte_s])[SEQ_LEN:]
y_all_r = np.concatenate([ytr, yvl, yte])[SEQ_LEN:]
Xh = np.hstack([tab_all, emb_all])   # 150 features

htr = train_end - SEQ_LEN; hvl = val_end - SEQ_LEN
Xhtr = Xh[:htr];    yhtr = y_all_r[:htr]
Xhvl = Xh[htr:hvl]; yhvl = y_all_r[htr:hvl]
Xhte = Xh[hvl:];    yhte = y_all_r[hvl:]
print(f"  Hybrid feature matrix: {Xh.shape[1]} | Train={htr} Val={hvl-htr} Test={len(Xhte)}")

# â”€â”€ Hybrid XGBoost â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def hxgb_obj(trial):
    p = dict(
        n_estimators    = trial.suggest_int("n_estimators", 200, 3000),
        learning_rate   = trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        max_depth       = trial.suggest_int("max_depth", 2, 8),
        subsample       = trial.suggest_float("subsample", 0.4, 1.0),
        colsample_bytree= trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_alpha       = trial.suggest_float("reg_alpha", 1e-8, 2.0, log=True),
        reg_lambda      = trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
        tree_method="hist", random_state=SEED, verbosity=0
    )
    m = xgb.XGBRegressor(**p, early_stopping_rounds=ES_ROUNDS)
    m.fit(Xhtr, yhtr, eval_set=[(Xhvl,yhvl)], verbose=False)
    return rmse(yhvl, m.predict(Xhvl))

s = run_study("Hybrid XGBoost", hxgb_obj)
hxgb_params = {k: v for k, v in s.best_params.items() if k != "n_estimators"}
hxgb = xgb.XGBRegressor(**hxgb_params, n_estimators=FINAL_ITER,
                          early_stopping_rounds=ES_ROUNDS,
                          tree_method="hist", random_state=SEED, verbosity=0)
hxgb.fit(Xhtr, yhtr, eval_set=[(Xhvl,yhvl)], verbose=False)
all_results["Hybrid XGBoost"] = report("Hybrid XGBoost", yhte, hxgb.predict(Xhte))

# â”€â”€ Hybrid LightGBM â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def hlgb_obj(trial):
    p = dict(
        num_leaves       = trial.suggest_int("num_leaves", 15, 127),
        learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample        = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_samples= trial.suggest_int("min_child_samples", 5, 50),
        reg_alpha        = trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        reg_lambda       = trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
        objective="regression", metric="rmse", verbose=-1, seed=SEED
    )
    d_tr = lgb.Dataset(Xhtr, label=yhtr); d_vl = lgb.Dataset(Xhvl, label=yhvl, reference=d_tr)
    m = lgb.train(p, d_tr, num_boost_round=TRIAL_ITER, valid_sets=[d_vl],
                  callbacks=[lgb.early_stopping(ES_ROUNDS,verbose=False), lgb.log_evaluation(-1)])
    return rmse(yhvl, m.predict(Xhvl))

s = run_study("Hybrid LightGBM", hlgb_obj)
p = dict(**s.best_params, objective="regression", metric="rmse", verbose=-1, seed=SEED)
d_tr = lgb.Dataset(Xhtr,label=yhtr); d_vl = lgb.Dataset(Xhvl,label=yhvl,reference=d_tr)
hlgb = lgb.train(p, d_tr, num_boost_round=FINAL_ITER, valid_sets=[d_vl],
                 callbacks=[lgb.early_stopping(ES_ROUNDS,verbose=False), lgb.log_evaluation(-1)])
all_results["Hybrid LightGBM"] = report("Hybrid LightGBM", yhte, hlgb.predict(Xhte))

# â”€â”€ Hybrid CatBoost â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def hcb_obj(trial):
    p = dict(
        iterations        = trial.suggest_int("iterations", 200, 2000),
        learning_rate     = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        depth             = trial.suggest_int("depth", 3, 8),
        l2_leaf_reg       = trial.suggest_float("l2_leaf_reg", 1, 10),
        subsample         = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bylevel = trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        random_seed=SEED, verbose=0
    )
    m = CatBoostRegressor(**p)
    m.fit(Xhtr, yhtr, eval_set=(Xhvl,yhvl), early_stopping_rounds=ES_ROUNDS)
    return rmse(yhvl, m.predict(Xhvl))

s = run_study("Hybrid CatBoost", hcb_obj)
hcb_params = {k: v for k, v in s.best_params.items() if k != "iterations"}
hcb = CatBoostRegressor(**hcb_params, iterations=FINAL_ITER, random_seed=SEED, verbose=0)
hcb.fit(Xhtr, yhtr, eval_set=(Xhvl,yhvl), early_stopping_rounds=ES_ROUNDS)
all_results["Hybrid CatBoost"] = report("Hybrid CatBoost", yhte, hcb.predict(Xhte))

# â”€â”€ Hybrid Random Forest â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def hrf_obj(trial):
    p = dict(
        n_estimators     = trial.suggest_int("n_estimators", 100, 1000),
        max_features     = trial.suggest_float("max_features", 0.1, 1.0),
        max_depth        = trial.suggest_int("max_depth", 3, 20, log=True),
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10),
        n_jobs=-1, random_state=SEED
    )
    m = RandomForestRegressor(**p)
    m.fit(Xhtr, yhtr)
    return rmse(yhvl, m.predict(Xhvl))

s = run_study("Hybrid Random Forest", hrf_obj)
hrf = RandomForestRegressor(**s.best_params, n_jobs=-1, random_state=SEED)
hrf.fit(Xhtr, yhtr)
all_results["Hybrid Random Forest"] = report("Hybrid Random Forest", yhte, hrf.predict(Xhte))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# FINAL SUMMARY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n\n" + "="*75)
print(f"  {'Model':<40}  {'RMSE (MWh)':>12}  {'MAPE (%)':>10}  {'RÂ²':>8}")
print("="*75)
for name, (r, m, r2) in sorted(all_results.items(), key=lambda x: x[1][0]):
    print(f"  {name:<40}  {r:>12,.1f}  {m:>10.3f}  {r2:>8.4f}")
print("="*75)

out = {k: {"RMSE": v[0], "MAPE": v[1], "R2": v[2]} for k,v in all_results.items()}
with open(os.path.join(BASE, "benchmark_300trials_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved benchmark_300trials_results.json")


