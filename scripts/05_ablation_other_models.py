from pathlib import Path
"""
Ablation study â€” XGBoost, Hybrid XGBoost, Hybrid CatBoost.
Same 4 conditions as CatBoost ablation: full / no COVID / no lags / weather+calendar only.
Uses Optuna-optimal hyperparameters from ablation_study.py / catboost_best_params.json.
"""
import sys, os, warnings, random, json
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
BASE = str(Path(__file__).resolve().parent.parent)

# â”€â”€ Hyperparameters (Optuna-optimal from prior runs) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
XGB_PARAMS = dict(
    reg_lambda=1.8891055051654585e-08, reg_alpha=6.618764997116484e-08,
    gamma=0.0006157071844641436, max_delta_step=1,
    colsample_bytree=0.4930842191488804, colsample_bylevel=0.2446869367354804,
    subsample=0.573855760203315, learning_rate=0.021089895403203055,
    max_depth=5, min_child_weight=18, objective="reg:squarederror",
    tree_method="hist", random_state=SEED, verbosity=0,
    n_estimators=3000, early_stopping_rounds=50,
)

HXGB_PARAMS = dict(
    reg_lambda=0.03874635572936672, reg_alpha=2.9159101112332516e-05,
    gamma=8.948216295630955e-08, max_delta_step=5,
    colsample_bytree=0.26155501141169973, colsample_bylevel=0.6975617444476931,
    subsample=0.453473315098945, learning_rate=0.04185389476251079,
    max_depth=3, min_child_weight=11, objective="reg:squarederror",
    tree_method="hist", random_state=SEED, verbosity=0,
    n_estimators=3000, early_stopping_rounds=50,
)

HCB_PARAMS = dict(
    iterations=3000, learning_rate=0.03284014662414894,
    depth=4, l2_leaf_reg=2.9906809215707293,
    subsample=0.8156106039147867, colsample_bylevel=0.825804563066432,
    random_seed=SEED, verbose=0,
)

# â”€â”€ Data paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
path_covid    = BASE + r"\COVID19_NE.csv"
path_demand   = BASE + r"\demand_2018_2023.csv"
path_holidays = BASE + r"\date_status_Feb_2020_Mar_2023.csv"
path_weather  = BASE + r"\weather" + "\\"
cities_files  = {"Boston":"Boston_weather_new_2018_2023.csv",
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
lag_cols   = ["demand_lag_1","demand_lag_7","demand_lag_14","demand_lag_30"]

# â”€â”€ Load & build feature matrix â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("Loading data...")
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

s0, e0 = "2020-02-01","2023-03-23"
file_demand = file_demand.query("date>=@s0 and date<=@e0")
file_covid  = file_covid.query("date>=@s0 and date<=@e0")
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
    cities[city] = d.query("date>=@s0 and date<=@e0")

feat_blocks = pd.concat([cities[c][weather_cols].add_prefix(c+"_") for c in cities], axis=1)
feat_blocks["date"] = cities["Boston"]["date"].values
feat_blocks = feat_blocks.merge(file_covid[covid_cols+["date"]], on="date", how="inner")
y_raw = file_demand["demand_MWh"].reset_index(drop=True)
df = pd.concat([feat_blocks, y_raw], axis=1)
for l in [1,7,14,30]: df[f"demand_lag_{l}"] = df["demand_MWh"].shift(l)
df.dropna(inplace=True); df = df.reset_index(drop=True)
df["date"] = file_demand["date"].iloc[:len(df)].values
df = df.merge(holidays, on="date", how="left")
df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]] = \
    df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]].fillna(0)
cal = pd.to_datetime(df["date"])
df["month"]=cal.dt.month; df["day_of_week"]=cal.dt.dayofweek
df["day_of_year"]=cal.dt.dayofyear; df["season"]=((cal.dt.month%12)//3+1)
df["is_summer"]=cal.dt.month.isin([6,7,8]).astype(int)
df["is_winter"]=cal.dt.month.isin([12,1,2]).astype(int)
df.drop(columns=["date"], inplace=True)

TARGET   = "demand_MWh"
features = [c for c in df.columns if c != TARGET]
n = len(df); tr = int(n*0.70); va = int(n*0.85)

Xtr_raw = df[features].values[:tr];    ytr = df[TARGET].values[:tr]
Xvl_raw = df[features].values[tr:va];  yvl = df[TARGET].values[tr:va]
Xte_raw = df[features].values[va:];    yte = df[TARGET].values[va:]

sc = StandardScaler().fit(Xtr_raw)
Xtr_s = sc.transform(Xtr_raw)
Xvl_s = sc.transform(Xvl_raw)
Xte_s = sc.transform(Xte_raw)

# â”€â”€ Transformer encoder for hybrid models â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
SEQ_LEN = 30; EMBED_DIM = 32; DEVICE = "cpu"

ts_idx = [features.index(c) for c in covid_cols + lag_cols if c in features]
X_all_s = np.vstack([Xtr_s, Xvl_s, Xte_s])
ts_data = X_all_s[:, ts_idx]

def build_seqs(data, L):
    return np.array([data[i-L:i] for i in range(L, len(data))], dtype=np.float32)

X_seq = build_seqs(ts_data, SEQ_LEN)
seq_tr = tr - SEQ_LEN; seq_va = va - SEQ_LEN

class PosEnc(nn.Module):
    def __init__(self, d, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0)/d))
        pe[:,0::2] = torch.sin(pos*div); pe[:,1::2] = torch.cos(pos*div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class TransEnc(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, 64); self.pos = PosEnc(64)
        enc = nn.TransformerEncoderLayer(64, nhead=4, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=2)
        self.fc  = nn.Linear(64, EMBED_DIM); self.head = nn.Linear(EMBED_DIM, 1)
    def encode(self, x):
        x = self.proj(x); x = self.pos(x); x = self.enc(x)
        return self.fc(x[:, -1, :])
    def forward(self, x): return self.head(self.encode(x)).squeeze(-1)

print("Training Transformer encoder...")
sc_y = StandardScaler().fit(ytr.reshape(-1,1))
y_all_s = sc_y.transform(np.concatenate([ytr,yvl,yte]).reshape(-1,1)).ravel()
y_seq = y_all_s[SEQ_LEN:]

Xst = torch.tensor(X_seq[:seq_tr]); yst = torch.tensor(y_seq[:seq_tr], dtype=torch.float32)
Xsv = torch.tensor(X_seq[seq_tr:seq_va]); ysv = torch.tensor(y_seq[seq_tr:seq_va], dtype=torch.float32)

enc = TransEnc(len(ts_idx)).to(DEVICE)
opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loader = DataLoader(TensorDataset(Xst, yst), batch_size=32, shuffle=False)
best_val = 1e9; patience = 15; no_imp = 0
enc_path = os.path.join(BASE, "ablation_encoder_tmp.pt")
for epoch in range(1, 101):
    enc.train()
    for xb, yb in loader:
        p = enc(xb); loss = loss_fn(p, yb); opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad(): vl = loss_fn(enc(Xsv), ysv).item()
    if vl < best_val:
        best_val = vl; torch.save(enc.state_dict(), enc_path); no_imp = 0
    else:
        no_imp += 1
    if no_imp >= patience:
        print(f"  Encoder stopped at epoch {epoch}, best val={best_val:.4f}"); break

enc.load_state_dict(torch.load(enc_path)); enc.eval()
with torch.no_grad():
    emb_all = enc.encode(torch.tensor(X_seq, dtype=torch.float32)).cpu().numpy()

# Align: emb_all[i] corresponds to original row i+SEQ_LEN
tab_aligned = X_all_s[SEQ_LEN:]
y_aligned   = np.concatenate([ytr, yvl, yte])[SEQ_LEN:]
X_hybrid    = np.hstack([tab_aligned, emb_all])
emb_names   = [f"ts_emb_{i}" for i in range(EMBED_DIM)]
features_h  = features + emb_names

tr_h = tr - SEQ_LEN; va_h = va - SEQ_LEN
Xhtr = X_hybrid[:tr_h];      yhtr = y_aligned[:tr_h]
Xhvl = X_hybrid[tr_h:va_h];  yhvl = y_aligned[tr_h:va_h]
Xhte = X_hybrid[va_h:];      yhte = y_aligned[va_h:]

print(f"Tabular features: {len(features)}, Hybrid features: {len(features_h)}")
print(f"Train={len(yhtr)}, Val={len(yhvl)}, Test={len(yhte)}\n")

# â”€â”€ Metrics helper â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def metrics(label, y_true, y_pred, y_train_true, y_train_pred, n_feats):
    rmse_te = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rmse_tr = float(np.sqrt(mean_squared_error(y_train_true, y_train_pred)))
    mape_te = float(np.mean(np.abs((y_true - y_pred)/y_true))*100)
    r2_te   = float(r2_score(y_true, y_pred))
    print(f"  {label:<50s}  feats={n_feats:3d}  RMSE_tr={rmse_tr:8,.0f}  RMSE_te={rmse_te:8,.0f}  MAPE={mape_te:.2f}%  RÂ²={r2_te:.3f}")
    return {"label":label, "feats":n_feats,
            "rmse_train":round(rmse_tr), "rmse_test":round(rmse_te),
            "mape_test":round(mape_te,2), "r2_test":round(r2_te,3)}

def drop_cols(arr, feat_list, drop_names):
    idx = [i for i,f in enumerate(feat_list) if f not in drop_names]
    return arr[:, idx], [feat_list[i] for i in idx]

results = []

# Scale y for XGBoost models (hyperparams were tuned on scaled y)
sc_y_xgb = StandardScaler().fit(ytr.reshape(-1,1))
ytr_s = sc_y_xgb.transform(ytr.reshape(-1,1)).ravel()
yvl_s = sc_y_xgb.transform(yvl.reshape(-1,1)).ravel()

def inv_xgb(arr): return sc_y_xgb.inverse_transform(arr.reshape(-1,1)).ravel()

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# XGBoost (tabular)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("=== XGBoost (tabular) ===")

def run_xgb(label, Xtr, Xvl, Xte, feat_list):
    m = xgb.XGBRegressor(**XGB_PARAMS)
    m.fit(Xtr, ytr_s, eval_set=[(Xvl, yvl_s)], verbose=False)
    pred_te = inv_xgb(m.predict(Xte))
    pred_tr = inv_xgb(m.predict(Xtr))
    return metrics(label, yte, pred_te, ytr, pred_tr, len(feat_list))

results.append(run_xgb("X0  XGBoost â€” full (118)", Xtr_s, Xvl_s, Xte_s, features))

Xtr1,f1 = drop_cols(Xtr_s, features, covid_cols)
Xvl1,_  = drop_cols(Xvl_s, features, covid_cols)
Xte1,_  = drop_cols(Xte_s, features, covid_cols)
results.append(run_xgb("X1  XGBoost â€” no COVID", Xtr1, Xvl1, Xte1, f1))

Xtr2,f2 = drop_cols(Xtr_s, features, lag_cols)
Xvl2,_  = drop_cols(Xvl_s, features, lag_cols)
Xte2,_  = drop_cols(Xte_s, features, lag_cols)
results.append(run_xgb("X2  XGBoost â€” no lags", Xtr2, Xvl2, Xte2, f2))

Xtr3,f3 = drop_cols(Xtr_s, features, covid_cols+lag_cols)
Xvl3,_  = drop_cols(Xvl_s, features, covid_cols+lag_cols)
Xte3,_  = drop_cols(Xte_s, features, covid_cols+lag_cols)
results.append(run_xgb("X3  XGBoost â€” weather+calendar only", Xtr3, Xvl3, Xte3, f3))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Hybrid XGBoost (tabular + embeddings)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n=== Hybrid XGBoost (150 features) ===")

sc_y_hxgb = StandardScaler().fit(yhtr.reshape(-1,1))
yhtr_s = sc_y_hxgb.transform(yhtr.reshape(-1,1)).ravel()
yhvl_s = sc_y_hxgb.transform(yhvl.reshape(-1,1)).ravel()
def inv_hxgb(arr): return sc_y_hxgb.inverse_transform(arr.reshape(-1,1)).ravel()

def run_hxgb(label, Xtr, Xvl, Xte, feat_list):
    m = xgb.XGBRegressor(**HXGB_PARAMS)
    m.fit(Xtr, yhtr_s, eval_set=[(Xvl, yhvl_s)], verbose=False)
    pred_te = inv_hxgb(m.predict(Xte))
    pred_tr = inv_hxgb(m.predict(Xtr))
    return metrics(label, yhte, pred_te, yhtr, pred_tr, len(feat_list))

results.append(run_hxgb("H0  Hybrid XGBoost â€” full (150)", Xhtr, Xhvl, Xhte, features_h))

Xhtr1,fh1 = drop_cols(Xhtr, features_h, covid_cols)
Xhvl1,_   = drop_cols(Xhvl, features_h, covid_cols)
Xhte1,_   = drop_cols(Xhte, features_h, covid_cols)
results.append(run_hxgb("H1  Hybrid XGBoost â€” no COVID (142)", Xhtr1, Xhvl1, Xhte1, fh1))

Xhtr2,fh2 = drop_cols(Xhtr, features_h, lag_cols)
Xhvl2,_   = drop_cols(Xhvl, features_h, lag_cols)
Xhte2,_   = drop_cols(Xhte, features_h, lag_cols)
results.append(run_hxgb("H2  Hybrid XGBoost â€” no lags (146)", Xhtr2, Xhvl2, Xhte2, fh2))

Xhtr3,fh3 = drop_cols(Xhtr, features_h, covid_cols+lag_cols)
Xhvl3,_   = drop_cols(Xhvl, features_h, covid_cols+lag_cols)
Xhte3,_   = drop_cols(Xhte, features_h, covid_cols+lag_cols)
results.append(run_hxgb("H3  Hybrid XGBoost â€” weather+calendar+emb (138)", Xhtr3, Xhvl3, Xhte3, fh3))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Hybrid CatBoost (tabular + embeddings)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n=== Hybrid CatBoost (150 features) ===")

def run_hcb(label, Xtr, Xvl, Xte, feat_list):
    m = CatBoostRegressor(**HCB_PARAMS)
    m.fit(Xtr, yhtr, eval_set=(Xvl, yhvl), early_stopping_rounds=50)
    return metrics(label, yhte, m.predict(Xte), yhtr, m.predict(Xtr), len(feat_list))

results.append(run_hcb("C0  Hybrid CatBoost â€” full (150)", Xhtr, Xhvl, Xhte, features_h))

Xhtr1c,fhc1 = drop_cols(Xhtr, features_h, covid_cols)
Xhvl1c,_    = drop_cols(Xhvl, features_h, covid_cols)
Xhte1c,_    = drop_cols(Xhte, features_h, covid_cols)
results.append(run_hcb("C1  Hybrid CatBoost â€” no COVID (142)", Xhtr1c, Xhvl1c, Xhte1c, fhc1))

Xhtr2c,fhc2 = drop_cols(Xhtr, features_h, lag_cols)
Xhvl2c,_    = drop_cols(Xhvl, features_h, lag_cols)
Xhte2c,_    = drop_cols(Xhte, features_h, lag_cols)
results.append(run_hcb("C2  Hybrid CatBoost â€” no lags (146)", Xhtr2c, Xhvl2c, Xhte2c, fhc2))

Xhtr3c,fhc3 = drop_cols(Xhtr, features_h, covid_cols+lag_cols)
Xhvl3c,_    = drop_cols(Xhvl, features_h, covid_cols+lag_cols)
Xhte3c,_    = drop_cols(Xhte, features_h, covid_cols+lag_cols)
results.append(run_hcb("C3  Hybrid CatBoost â€” weather+calendar+emb (138)", Xhtr3c, Xhvl3c, Xhte3c, fhc3))

# â”€â”€ Save results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
out_path = os.path.join(BASE, "ablation_three_models_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

print("\n=== SUMMARY ===")
print(f"{'Label':<52}  {'Feats':>5}  {'RMSE_tr':>8}  {'RMSE_te':>8}  {'MAPE':>6}  {'RÂ²':>6}")
print("-"*95)
for r in results:
    print(f"  {r['label']:<50}  {r['feats']:>5}  {r['rmse_train']:>8,}  {r['rmse_test']:>8,}  {r['mape_test']:>6.2f}%  {r['r2_test']:>6.3f}")

print(f"\nSaved {out_path}")


