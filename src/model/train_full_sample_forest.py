"""Fit the selected forest with every training fire in every tree."""
import joblib
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from data_pipeline.cohort import PROCESSED
from .weather_model_training import OUT


def evaluate_predictions(predictions):
    """Summarize raw and recalibrated probabilities on each held-out block."""
    rows = []
    for period in ["test", "test2"]:
        held_out = predictions.loc[predictions["split"] == period]
        outcome = held_out["y"]
        for variant in ["raw", "platt"]:
            risk = held_out[variant]
            rows.append({
                "period": period,
                "variant": variant,
                "fires": len(outcome),
                "observed": outcome.mean(),
                "predicted": risk.mean(),
                "ap": average_precision_score(outcome, risk),
                "roc_auc": roc_auc_score(outcome, risk),
                "log_loss": log_loss(outcome, risk),
                "brier": brier_score_loss(outcome, risk),
            })
    return pd.DataFrame(rows)


def main():
    fires = pd.read_parquet(PROCESSED / "weather.parquet")
    reference = joblib.load(OUT / "forest.joblib")
    pipeline = reference["model"]
    forest = pipeline[-1]
    forest.set_params(bootstrap=False, max_samples=None)

    features = fires[reference["features"]]
    training = fires["split"] == "train"
    calibration = fires["split"] == "recal"
    pipeline.fit(features.loc[training], fires.loc[training, "y"])
    assert all(tree.tree_.n_node_samples[0] == training.sum() for tree in forest.estimators_)

    predictions = fires[["id", "year", "split", "y"]].copy()
    predictions["raw"] = pipeline.predict_proba(features)[:, 1]
    logits = logit(predictions["raw"].clip(1e-12, 1 - 1e-12)).to_numpy()[:, None]
    calibrator = LogisticRegression(penalty=None)
    calibrator.fit(logits[calibration], fires.loc[calibration, "y"])
    predictions["platt"] = calibrator.predict_proba(logits)[:, 1]

    metrics = evaluate_predictions(predictions)
    metrics.to_csv(OUT / "forest_all_rows_metrics.csv", index=False)
    predictions.to_parquet(OUT / "forest_all_rows_predictions.parquet", index=False)
    artifact = {
        "model": pipeline,
        "features": list(features),
        "calibrator": calibrator,
        "setting": forest.get_params(),
    }
    joblib.dump(artifact, OUT / "forest_all_rows.joblib", compress=3)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
