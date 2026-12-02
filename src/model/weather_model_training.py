"""Shared validation, refitting, calibration and reporting for weather models."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from data_pipeline.cohort import ROOT, PROCESSED, CATEGORIES

OUT = ROOT / "results/forest_pca"


def train_weather_models(name, build, settings, keys, select_finalists, export_details=None):
    OUT.mkdir(parents=True,exist_ok=True)
    df = pd.read_parquet(PROCESSED/"weather.parquet")
    features = joblib.load(ROOT/"results/weather/lasso.joblib")["features"]
    numeric = [c for c in features if c not in CATEGORIES]
    x, y = df[features], df.y
    rows=[]
    for setting in settings:
        for end, stop in [(2000,2003),(2003,2006),(2006,2010)]:
            train, valid = df.year<=end, df.year.between(end+1,stop)
            pipe = build(numeric, setting).fit(x[train],y[train])
            p = pipe.predict_proba(x[valid])[:,1]
            rows.append([*setting,end,log_loss(y[valid],p),average_precision_score(y[valid],p)])
        print(name,setting,flush=True)
    tuning = pd.DataFrame(rows,columns=keys+["train_end","log_loss","ap"])
    tuning.to_csv(OUT/f"{name}_validation.csv",index=False)
    means=tuning.groupby(keys).log_loss.mean()
    finalists = select_finalists(means)
    for tag, setting in finalists.items():
        train,cal=df.split=="train",df.split=="recal"
        pipe=build(numeric, setting).fit(x[train],y[train])
        raw=pipe.predict_proba(x)[:,1]
        logits=logit(raw.clip(1e-12,1-1e-12)).reshape(-1,1)
        calibrator=LogisticRegression(penalty=None).fit(logits[cal],y[cal])
        mapped=calibrator.predict_proba(logits)[:,1]
        summary=[]
        for period in ["test","test2",*range(2016,2025)]:
            mask=df.split==period if isinstance(period,str) else df.year==period
            actual=y[mask].to_numpy()
            for variant,probs in [("raw",raw),("platt",mapped)]:
                q=probs[mask]
                top=np.argsort(-q,kind="stable")[:int(np.ceil(len(q)*.1))]
                summary.append([period,variant,len(q),actual.sum(),actual.mean(),q.mean(),
                    average_precision_score(actual,q),roc_auc_score(actual,q),log_loss(actual,q),
                    np.mean((q-actual)**2),actual[top].sum()/actual.sum()])
        pd.DataFrame(summary,columns=["period","variant","fires","events","observed","predicted","ap","roc_auc","log_loss","brier","capture_10"]).to_csv(OUT/f"{tag}_metrics.csv",index=False)
        df[["id","year","split","y"]].assign(raw=raw,platt=mapped).to_parquet(OUT/f"{tag}_predictions.parquet",index=False)
        joblib.dump(dict(model=pipe,features=features,setting=setting,calibrator=calibrator),OUT/f"{tag}.joblib",compress=3)
        if export_details is not None:
            export_details(tag, pipe, OUT)
        print(tag,"selected",setting,flush=True)
