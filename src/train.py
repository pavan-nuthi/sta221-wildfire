"""Tune, refit and recalibrate both estimators; export frozen models and scores."""
import argparse
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from cohort import BASE, CATEGORIES, PROCESSED, ROOT


def model(name, numeric, setting):
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    encode = ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                              sparse_output=False), CATEGORIES)])
    if name == "lasso":
        estimator = LogisticRegression(C=setting, penalty="l1", solver="liblinear",
                                       intercept_scaling=100, random_state=221, max_iter=1000)
    else:
        leaves, iterations = setting
        estimator = HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=iterations,
                learning_rate=.08, early_stopping=False, random_state=221)
    return make_pipeline(encode, estimator)


def train(dataset):
    df = pd.read_parquet(PROCESSED / f"{dataset}.parquet")
    out = ROOT / "results" / dataset
    out.mkdir(parents=True, exist_ok=True)
    numeric = BASE + [k for k in df if k.startswith("wx_") and k != "wx_pr_mean"]
    x, y = df[numeric + CATEGORIES], df.y
    scores = df[["id","year","split","y","federal","lat","lon"]].copy()
    tuning = []
    for name, settings in {"lasso":[.01,.1,1.], "boost":[(7,80),(15,120),(31,160)]}.items():
        losses = []
        for setting in settings:
            valid_losses = []
            for end, nxt in [(2000,2003),(2003,2006),(2006,2010)]:
                tr, va = df.year <= end, df.year.between(end+1,nxt)
                pipe = model(name,numeric,setting).fit(x[tr],y[tr])
                loss = log_loss(y[va],pipe.predict_proba(x[va]))
                tuning.append([name,str(setting),end,nxt,loss])
                valid_losses.append(loss)
            losses.append(np.mean(valid_losses))
        setting = settings[np.argmin(losses)]
        tr, cal = df.split == "train", df.split == "recal"
        pipe = model(name,numeric,setting).fit(x[tr],y[tr])
        raw = pipe.predict_proba(x)[:,1]
        logits = logit(raw.clip(1e-12,1-1e-12)).reshape(-1,1)
        platt = LogisticRegression(penalty=None).fit(logits[cal],y[cal])
        scores[name+"_raw"] = raw
        scores[name+"_platt"] = platt.predict_proba(logits)[:,1]
        joblib.dump(dict(model=pipe, calibrator=platt, features=list(x.columns),
                         setting=setting), out / f"{name}.joblib")
        if name == "lasso":
            names = pipe[0].get_feature_names_out()
            coeff = pipe[-1].coef_[0]
            pd.DataFrame({"feature":names,"coefficient":coeff}).to_csv(out/"coefficients.csv",index=False)
            from scipy.special import expit
            scale = pipe[0].named_transformers_["num"][-1].scale_
            delta = (x.loc[tr,numeric].quantile(.75)-x.loc[tr,numeric].quantile(.25)).values
            effects = (expit(logits[tr] + coeff[:len(numeric)] * delta / scale) - raw[tr,None]).mean(axis=0)
            pd.DataFrame({"feature":numeric,"iqr":delta,"mean_risk_change":effects}).to_csv(out/"iqr_effects.csv",index=False)
        print(name,setting,flush=True)
    scores.to_parquet(out/"predictions.parquet",index=False)
    pd.DataFrame(tuning,columns=["model","setting","train_end","validation_end","log_loss"]).to_csv(out/"tuning.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["fires","weather"])
    with threadpool_limits(limits=3):
        train(parser.parse_args().dataset)
