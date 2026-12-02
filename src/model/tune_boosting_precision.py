"""Tune the review-budget precision of the two full-data boosting models."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, log_loss, precision_recall_curve
from threadpoolctl import threadpool_limits

from data_pipeline.fire_history import add_window
from .train_xgboost import build_classifier
from data_pipeline.cohort import CATEGORIES, PROCESSED, ROOT
from .preprocessing import build_preprocessor

FOLDS = [(1998, 2001), (2001, 2004), (2004, 2007), (2007, 2010)]
ROUNDS = (80, 200, 400)
SETTINGS = {"hist": [(7, .08), (15, .05)], "xgb": [(2, .05), (4, .05), (6, .05)]}


def precision_at_budget(y, p):
    return y[np.argsort(-p, kind="stable")[:int(np.ceil(.1 * len(y)))]].mean()


def build(kind, size, rate, rounds):
    if kind == "hist":
        return HistGradientBoostingClassifier(max_leaf_nodes=size, learning_rate=rate,
                                              max_iter=rounds, early_stopping=False)
    return build_classifier(rounds).set_params(max_depth=size, learning_rate=rate)


def main():
    out = ROOT / "results/precision_tuning"
    out.mkdir(exist_ok=True)
    fires = pd.read_parquet(PROCESSED / "weather.parquet").sort_values("id").reset_index(drop=True)
    add_window(fires)
    features = joblib.load(ROOT / "results/history_elastic/boost_five_year.joblib")["features"]
    numeric = [f for f in features if f not in CATEGORIES]
    x, y = fires[features], fires.y.to_numpy()
    validation = []
    for end, stop in FOLDS:
        tr = fires.year <= end
        va = fires.year.between(end+1, stop)
        encoder = build_preprocessor(numeric).fit(x[tr])
        a, b = encoder.transform(x[tr]), encoder.transform(x[va])
        for kind, settings in SETTINGS.items():
            for size, rate in settings:
                estimator = build(kind, size, rate, max(ROUNDS)).fit(a, y[tr])
                if kind == "hist":
                    scores = (p[:, 1] for i, p in enumerate(estimator.staged_predict_proba(b), 1) if i in ROUNDS)
                else:
                    scores = (estimator.predict_proba(b, iteration_range=(0, i))[:, 1] for i in ROUNDS)
                for rounds, p in zip(ROUNDS, scores):
                    validation.append([kind,size,rate,rounds,end,precision_at_budget(y[va],p),log_loss(y[va],p)])
        print("Validated through",stop,flush=True)
    cv = pd.DataFrame(validation,columns=["model","size","learning_rate","trees","train_end","precision","log_loss"])
    cv.to_csv(out/"validation.csv",index=False)
    tr, cal = fires.split=="train", fires.split=="recal"
    encoder = build_preprocessor(numeric).fit(x[tr])
    encoded = encoder.transform(x)
    rows=[]
    for kind, group in cv.groupby("model"):
        size,rate,rounds = group.groupby(["size","learning_rate","trees"])[["precision","log_loss"]].mean().sort_values(
            ["precision","log_loss"],ascending=[False,True]).index[0]
        estimator=build(kind,int(size),rate,int(rounds)).fit(encoded[tr],y[tr])
        raw=estimator.predict_proba(encoded)[:,1]
        logits=logit(raw.clip(1e-12,1-1e-12))[:,None]
        calibrator=LogisticRegression(penalty=None).fit(logits[cal],y[cal])
        risk=calibrator.predict_proba(logits)[:,1]
        joblib.dump(dict(model=estimator,encoder=encoder,calibrator=calibrator,features=features),out/f"{kind}.joblib")
        for period in ["test","test2"]:
            mask=fires.split==period
            p,r,_=precision_recall_curve(y[mask],risk[mask])
            rows.append([kind,size,rate,rounds,period,precision_at_budget(y[mask],risk[mask]),auc(r,p),log_loss(y[mask],risk[mask])])
    metrics=pd.DataFrame(rows,columns=["model","size","learning_rate","trees","split","precision_at_10","pr_auc","log_loss"])
    metrics.to_csv(out/"metrics.csv",index=False)
    print(metrics.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
