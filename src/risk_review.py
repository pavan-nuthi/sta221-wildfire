"""Describe the frozen five-year boosting model on both held-out periods."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from cohort import ROOT, PROCESSED

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "risk_review"
PERIODS = {"test": "2016–2020", "test2": "2021–2024"}


def load_test_fires():
    """Join saved probabilities to discovery-time information by unique fire ID."""
    columns = ["id", "split", "y", "year", "federal", "wx_vpd_last"]
    fires = pd.read_parquet(PROCESSED / "weather.parquet", columns=columns)
    prediction_file = RESULTS / "history_elastic" / "predictions.parquet"
    scores = pd.read_parquet(prediction_file, columns=["id", "y", "split", "boost_five_year_platt"])
    joined = fires.merge(scores, on=["id", "split", "y"], validate="one_to_one")
    assert len(joined) == len(fires) == len(scores)
    # Use training thresholds so "dry" refers to the same weather in both periods.
    thresholds = joined.loc[joined["split"] == "train", "wx_vpd_last"].quantile([.25, .5, .75])
    held_out = joined.loc[joined["split"].isin(PERIODS)].copy()
    held_out["dryness"] = pd.cut(held_out["wx_vpd_last"], [-np.inf, *thresholds, np.inf],
                                 labels=["Q1", "Q2", "Q3", "Q4"])
    assert held_out["dryness"].notna().all()
    held_out["agency_group"] = np.where(held_out["federal"], "Federal", "Other")
    return held_out.rename(columns={"boost_five_year_platt": "risk"}), thresholds


def summarize(fires, dimension):
    groups = fires.groupby(["split", dimension], observed=True)
    summary = groups.agg(fires=("id", "size"), large_fires=("y", "sum"),
                         expected_large_fires=("risk", "sum")).reset_index()
    summary["observed_rate"] = summary["large_fires"] / summary["fires"]
    summary["predicted_rate"] = summary["expected_large_fires"] / summary["fires"]
    summary["observed_minus_expected"] = summary["large_fires"] - summary["expected_large_fires"]
    return summary


def capture_curve(fires):
    """Rank within each period. Break exact risk ties by ascending fire ID."""
    rows = []
    for period, group in fires.groupby("split", observed=True):
        ranked = group.sort_values(["risk", "id"], ascending=[False, True])
        events = ranked["y"].cumsum().to_numpy()
        for percent in range(1, 101):
            reviewed = int(np.ceil(percent * len(group) / 100))
            captured = int(events[reviewed - 1])
            rows.append((period, percent, reviewed, captured, captured / events[-1]))
    return pd.DataFrame(rows, columns=["split", "review_percent", "reviewed", "captured", "recall"])


def plot_review(dryness, capture):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained", sharey="row")
    for column, (period, label) in enumerate(PERIODS.items()):
        weather = dryness.loc[dryness["split"] == period]
        axis = axes[0, column]
        axis.plot(weather["dryness"], weather["observed_rate"], "o-", color="#175a54", label="Observed")
        axis.plot(weather["dryness"], weather["predicted_rate"], "s--", color="#ab511f", label="Predicted")
        axis.set(title=label, xlabel="Previous-day vapor pressure deficit quartile", ylim=(0,None))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(frameon=False)

        curve = capture.loc[capture["split"] == period]
        axis = axes[1, column]
        axis.plot([0, 100], [0, 1], ":", color="gray", label="Random ordering")
        axis.plot([0, *curve["review_percent"]], [0, *curve["recall"]], color="#175a54", label="Risk ordering")
        top_tenth = curve.loc[curve["review_percent"] == 10, "recall"].item()
        axis.plot(10, top_tenth, "o", color="#175a54")
        axis.annotate(f"{top_tenth:.0%} captured", (10, top_tenth), xytext=(7, -8),
                      textcoords="offset points")
        axis.set(xlabel="Share of fires reviewed (%)", xlim=(0,100), ylim=(0,1.04))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].set_ylabel("Share reaching 300 acres")
    axes[1, 0].set_ylabel("Share of large fires captured")
    axes[1, 1].legend(frameon=False, loc="lower right")
    fig.suptitle("Five-year-history boosting on held-out California fires")
    fig.savefig(OUTPUT / "weather_and_capture.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fires, thresholds = load_test_fires()
    thresholds.to_csv(OUTPUT / "training_vpd_cutoffs.csv", index_label="quantile")
    dryness = summarize(fires, "dryness")
    dryness.to_csv(OUTPUT / "dryness.csv", index=False)
    summarize(fires, "agency_group").to_csv(OUTPUT / "reporting_agency.csv", index=False)
    capture = capture_curve(fires)
    capture.to_csv(OUTPUT / "capture.csv", index=False)
    plot_review(dryness, capture)


if __name__ == "__main__":
    main()
