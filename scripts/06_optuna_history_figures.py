from pathlib import Path
"""Replot Figure 10 only â€” load trial values from saved JSON if exists, else rerun."""
import sys, os, json, warnings, random
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = str(Path(__file__).resolve().parent.parent)
OUT  = os.path.join(BASE, "catboost_figures")
DATA = os.path.join(BASE, "optuna_history_data.json")

if os.path.exists(DATA):
    with open(DATA) as f:
        d = json.load(f)
    trial_nums = d["trial_nums"]
    trial_vals = d["trial_vals"]
    print(f"Loaded {len(trial_nums)} trials from cache")
else:
    # Need to rerun Optuna â€” import everything
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    import pandas as pd
    from catboost import CatBoostRegressor
    from sklearn.preprocessing import StandardScaler

    SEED=42; N_TRIALS=300; TRIAL_ITER=500; ES_ROUNDS=50
    random.seed(SEED); np.random.seed(SEED)

    path_covid    = BASE + r"\COVID19_NE.csv"
    path_demand   = BASE + r"\demand_2018_2023.csv"
    path_holidays = BASE + r"\date_status_Feb_2020_Mar_2023.csv"
    path_weather  = BASE + r"\weather" + "\\"
    cities_files  = {"Boston":"Boston_weather_new_2018_2023.csv","Bridgeport":"Bridgeport_weather_new_2018_2023.csv",
                     "Burlington":"Burlington_weather_new_2018_2023.csv","Portland":"Portland_weather_new_2018_2023.csv",
                     "Providence":"Providence_weather_new_2018_2023.csv","Concord":"Concord_weather_new_2018_2023.csv"}
    weather_cols = ['Temperature_max (Â°F)','Temperature_avg (Â°F)','Temperature_min (Â°F)',
        'Dew Point_max (Â°F)','Dew Point_avg (Â°F)','Dew Point_min (Â°F)',
        'Humidity_max (%)','Humidity_avg (%)','Humidity_min (%)',
        'Wind Speed_max (mph)','Wind Speed_avg (mph)','Wind Speed_min (mph)',
        'Pressure_max (in)','Pressure_avg (in)','Pressure_min (in)','Precipitation (in)']
    covid_cols = ["cases","deaths","covid_case_roll_7","covid_case_roll_14",
                  "covid_case_growth","covid_death_roll_7","covid_death_roll_14","covid_death_growth"]
    file_demand=pd.read_csv(path_demand); file_covid=pd.read_csv(path_covid); holidays=pd.read_csv(path_holidays)
    for df_ in [file_demand,file_covid]:
        df_["date"]=pd.to_datetime(df_["year"].astype(str)+"-"+df_["month"]+"-"+df_["day"].astype(str),format="%Y-%b-%d")
    holidays["date"]=pd.to_datetime(holidays["date"])
    for s in ["Holiday","Weekend","Workday","Weekday_between_break"]:
        col={"Holiday":"is_holiday","Weekend":"is_weekend","Workday":"is_workday","Weekday_between_break":"is_between_holiday_weekend"}[s]
        holidays[col]=(holidays["status"]==s).astype(int)
    holidays=holidays[["date","is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]]
    s0,e0="2020-02-01","2023-03-23"
    file_demand=file_demand.query("date>=@s0 and date<=@e0"); file_covid=file_covid.query("date>=@s0 and date<=@e0")
    for w in [7,14]:
        file_covid[f"covid_case_roll_{w}"]=file_covid["cases"].rolling(w).mean()
        file_covid[f"covid_death_roll_{w}"]=file_covid["deaths"].rolling(w).mean()
    file_covid["covid_case_growth"]=file_covid["cases"].pct_change(); file_covid["covid_death_growth"]=file_covid["deaths"].pct_change()
    file_covid.replace([np.inf,-np.inf],np.nan,inplace=True)
    cities={}
    for city,fname in cities_files.items():
        d=pd.read_csv(path_weather+fname)
        d["date"]=pd.to_datetime(d["year"].astype(str)+"-"+d["month"]+"-"+d["day"].astype(str),format="%Y-%b-%d")
        cities[city]=d.query("date>=@s0 and date<=@e0")
    feat_blocks=pd.concat([cities[c][weather_cols].add_prefix(c+"_") for c in cities],axis=1)
    feat_blocks["date"]=cities["Boston"]["date"].values
    feat_blocks=feat_blocks.merge(file_covid[covid_cols+["date"]],on="date",how="inner")
    y_raw=file_demand["demand_MWh"].reset_index(drop=True)
    df=pd.concat([feat_blocks,y_raw],axis=1)
    for l in [1,7,14,30]: df[f"demand_lag_{l}"]=df["demand_MWh"].shift(l)
    df.dropna(inplace=True); df=df.reset_index(drop=True)
    df["date"]=file_demand["date"].iloc[:len(df)].values
    df=df.merge(holidays,on="date",how="left")
    df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]]=df[["is_holiday","is_weekend","is_workday","is_between_holiday_weekend"]].fillna(0)
    cal=pd.to_datetime(df["date"])
    df["month"]=cal.dt.month; df["day_of_week"]=cal.dt.dayofweek; df["day_of_year"]=cal.dt.dayofyear
    df["season"]=((cal.dt.month%12)//3+1); df["is_summer"]=cal.dt.month.isin([6,7,8]).astype(int); df["is_winter"]=cal.dt.month.isin([12,1,2]).astype(int)
    df.drop(columns=["date"],inplace=True)
    TARGET="demand_MWh"; features=[c for c in df.columns if c!=TARGET]
    n=len(df); tr=int(n*0.70); va=int(n*0.85)
    Xtr=df[features].values[:tr]; ytr=df[TARGET].values[:tr]
    Xvl=df[features].values[tr:va]; yvl=df[TARGET].values[tr:va]
    sc=StandardScaler().fit(Xtr); Xtr_s=sc.transform(Xtr); Xvl_s=sc.transform(Xvl)
    sc_y=StandardScaler().fit(ytr.reshape(-1,1))
    ytr_n=sc_y.transform(ytr.reshape(-1,1)).ravel(); yvl_n=sc_y.transform(yvl.reshape(-1,1)).ravel()

    def objective(trial):
        p=dict(iterations=trial.suggest_int("iterations",200,TRIAL_ITER),
               learning_rate=trial.suggest_float("learning_rate",0.01,0.3,log=True),
               depth=trial.suggest_int("depth",3,8),
               l2_leaf_reg=trial.suggest_float("l2_leaf_reg",1,10),
               subsample=trial.suggest_float("subsample",0.5,1.0),
               colsample_bylevel=trial.suggest_float("colsample_bylevel",0.5,1.0),
               random_seed=SEED,verbose=0)
        m=CatBoostRegressor(**p)
        m.fit(Xtr_s,ytr_n,eval_set=(Xvl_s,yvl_n),early_stopping_rounds=ES_ROUNDS)
        pred=m.predict(Xvl_s)
        return float(np.sqrt(np.mean((yvl_n-pred)**2)))

    study=optuna.create_study(direction="minimize",sampler=optuna.samplers.TPESampler(seed=SEED))
    print(f"Running {N_TRIALS} trials..."); study.optimize(objective,n_trials=N_TRIALS,show_progress_bar=True)
    trial_nums=[t.number for t in study.trials if t.value is not None]
    trial_vals=[t.value  for t in study.trials if t.value is not None]
    with open(DATA,"w") as f: json.dump({"trial_nums":trial_nums,"trial_vals":trial_vals},f)
    print("Saved trial data cache")

best_so_far=[]; best=np.inf
for v in trial_vals:
    best=min(best,v); best_so_far.append(best)

fig,ax=plt.subplots(figsize=(10,3.5))
ax.plot(trial_nums,trial_vals,color="#AEC6E8",lw=0.8,alpha=0.9,label="Trial RMSE")
ax.plot(trial_nums,best_so_far,color="#E8541A",lw=2.0,label="Best so far")
ax.set_xlabel("Trial number",fontsize=11); ax.set_ylabel("Validation RMSE",fontsize=11)
ax.set_title("Optuna optimization history",fontsize=12)
ax.legend(fontsize=10,framealpha=0.9); ax.set_xlim(0,max(trial_nums))
fig.tight_layout()
path=os.path.join(OUT,"10_optuna_history.png")
fig.savefig(path,dpi=150,bbox_inches="tight"); plt.close(fig)
print(f"Saved {path}")


