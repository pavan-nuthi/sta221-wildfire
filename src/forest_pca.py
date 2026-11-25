"""Temporal validation of bagged trees and weather-only PCA ridge models."""
import argparse
from itertools import product
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from cohort import ROOT, PROCESSED, CATEGORIES
from train import model

OUT = ROOT / "results/forest_pca"


def build(name, numeric, setting):
    encoder = model("lasso", numeric, .1)[0]
    if name == "forest":
        leaf, features = setting
        estimator = RandomForestClassifier(n_estimators=400, min_samples_leaf=leaf,
            max_features=features, max_samples=.25, random_state=221, n_jobs=4)
    else:
        components, strength = setting
        weather = [c for c in numeric if c.startswith("wx_") and c != "wx_imputed"]
        if components:
            encoder.transformers[0] = ("num", encoder.transformers[0][1],
                                       [c for c in numeric if c not in weather])
            encoder.transformers.append(("weather", make_pipeline(StandardScaler(),
                PCA(n_components=components, svd_solver="full")),weather))
        estimator = LogisticRegression(C=strength, max_iter=1000, tol=1e-7)
    return make_pipeline(encoder,estimator)


def run(name):
    OUT.mkdir(parents=True,exist_ok=True)
    df = pd.read_parquet(PROCESSED/"weather.parquet")
    features = joblib.load(ROOT/"results/weather/lasso.joblib")["features"]
    numeric = [c for c in features if c not in CATEGORIES]
    x, y = df[features], df.y
    settings = list(product([25,100,250],["sqrt","log2"])) if name=="forest" else list(product([0,3,6,10],[.01,.1,1]))
    rows=[]
    for setting in settings:
        for end, stop in [(2000,2003),(2003,2006),(2006,2010)]:
            train, valid = df.year<=end, df.year.between(end+1,stop)
            pipe = build(name,numeric,setting).fit(x[train],y[train])
            p = pipe.predict_proba(x[valid])[:,1]
            rows.append([*setting,end,log_loss(y[valid],p),average_precision_score(y[valid],p)])
        print(name,setting,flush=True)
    keys = ["min_leaf","features_per_split"] if name=="forest" else ["components","C"]
    tuning = pd.DataFrame(rows,columns=keys+["train_end","log_loss","ap"])
    tuning.to_csv(OUT/f"{name}_validation.csv",index=False)
    means=tuning.groupby(keys).log_loss.mean()
    if name=="forest":
        finalists={"forest":means.idxmin()}
    else:
        counts=means.index.get_level_values("components")
        finalists={"pca_ridge":means[counts>0].idxmin(),"full_ridge":means[counts==0].idxmin()}
    for tag, setting in finalists.items():
        train,cal=df.split=="train",df.split=="recal"
        pipe=build(name,numeric,setting).fit(x[train],y[train])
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
        if tag=="pca_ridge":
            pc=pipe[0].named_transformers_["weather"][-1]
            loadings=pd.DataFrame(pc.components_,columns=pipe[0].transformers_[2][2])
            loadings.insert(0,"variance_fraction",pc.explained_variance_ratio_)
            loadings.to_csv(OUT/"pca_components.csv",index=False)
        print(tag,"selected",setting,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["forest","pca"])
    with threadpool_limits(limits=1):
        run(parser.parse_args().model)
