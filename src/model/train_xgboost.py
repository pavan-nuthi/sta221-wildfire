"""Train fixed-tree XGBoost and compare it with five-year-history boosting."""
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, auc, log_loss, precision_recall_curve

from data_pipeline.cohort import CATEGORIES, PROCESSED, ROOT
from data_pipeline.fire_history import add_window
from .preprocessing import build_preprocessor

FIXED_TREES = 200


def build_classifier(trees=FIXED_TREES):
    return XGBClassifier(n_estimators=trees, max_depth=4, learning_rate=.05,
                         tree_method="hist", eval_metric="logloss",
                         random_state=221, n_jobs=4)


def main():
    out = ROOT / "results/xgboost"
    out.mkdir(parents=True, exist_ok=True)
    fires = pd.read_parquet(PROCESSED / "weather.parquet").reset_index(drop=True)
    add_window(fires)
    previous = ROOT / "results/history_elastic"
    features = joblib.load(previous / "boost_five_year.joblib")["features"]
    numeric = [name for name in features if name not in CATEGORIES]
    x, y = fires[features], fires.y.to_numpy()
    train, cal = fires.split == "train", fires.split == "recal"
    encoder = build_preprocessor(numeric)
    encoded = encoder.fit(x.loc[train]).transform(x)
    fixed = build_classifier().fit(encoded[train], y[train])
    saved = pd.read_parquet(previous/"predictions.parquet")
    assert saved.id.equals(fires.id)
    predictions = fires[["id","split","y"]].copy()
    predictions["five_year_boost"] = saved.boost_five_year_platt
    raw = fixed.predict_proba(encoded)[:, 1]
    logits = logit(raw.clip(1e-12, 1-1e-12)).reshape(-1, 1)
    calibrator = LogisticRegression(penalty=None).fit(logits[cal], y[cal])
    predictions["xgboost_fixed"] = calibrator.predict_proba(logits)[:, 1]
    joblib.dump(
        dict(encoder=encoder, model=fixed, calibrator=calibrator, features=features),
        out / "xgboost_fixed.joblib",
    )
    rows = []
    for split in ["test","test2"]:
        block = predictions[predictions.split == split]
        for name in predictions.columns[3:]:
            risk = block[name]
            precision, recall, _ = precision_recall_curve(block.y,risk)
            top = block.sort_values([name,"id"], ascending=[False,True]).head(int(np.ceil(len(block)*.1)))
            rows.append(dict(split=split, model=name, ap=average_precision_score(block.y,risk),
                             pr_auc=auc(recall,precision), precision_at_10=top.y.mean(),
                             recall_at_10=top.y.sum()/block.y.sum(),
                             log_loss=log_loss(block.y,risk)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out/"metrics.csv",index=False)
    predictions.to_parquet(out/"predictions.parquet", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
