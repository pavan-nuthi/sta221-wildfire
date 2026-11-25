"""Produce the RQ1 effects chart and maps of held-out predictions."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from cohort import ROOT


def figures(dataset):
    out = ROOT / "results" / dataset
    scores = pd.read_parquet(out / "predictions.parquet")
    effects = pd.read_csv(out/"iqr_effects.csv").set_index("feature").mean_risk_change
    effects = effects.loc[effects.abs().nlargest(12).index].sort_values()*100
    fig,ax = plt.subplots(figsize=(8,5),layout="constrained")
    effects.plot.barh(ax=ax)
    ax.set(xlabel="Mean risk change (percentage points)",ylabel="",title="LASSO · One interquartile-range increase")
    fig.savefig(out/"effects.png",dpi=150)
    plt.close(fig)
    test = scores[scores.split.isin(["test","test2"])].copy()
    test["cell_lat"] = (np.floor(test.lat*4)+.5)/4
    test["cell_lon"] = (np.floor(test.lon*4)+.5)/4
    cells = test.groupby(["split","cell_lat","cell_lon"],observed=True).agg(
        fires=("id","size"),observed=("y","mean"),risk=("boost_platt","mean")).reset_index()
    cells["error"] = cells.risk - cells.observed
    cells.to_csv(out/"map_cells.csv",index=False)
    fig,axes = plt.subplots(2,2,figsize=(10,9),layout="constrained")
    shown = cells[cells.fires >= 30]
    limit = max(shown.error.abs().max(),.001)
    for col,period in enumerate(["test","test2"]):
        g = shown[shown.split==period]
        for row,field in enumerate(["risk","error"]):
            ax = axes[row,col]
            color = dict(cmap="RdBu_r",norm=TwoSlopeNorm(0,-limit,limit)) if row else dict(cmap="viridis",vmin=0,vmax=shown.risk.max())
            points=ax.scatter(g.cell_lon,g.cell_lat,c=g[field],s=10,marker="s",**color)
            ax.set(xlim=(-125,-114),ylim=(32,42.2),xlabel="Longitude",ylabel="Latitude",
                   title=("2016–2020" if col==0 else "2021–2024"))
            ax.set_aspect(1.25)
            fig.colorbar(points,ax=ax,label="Predicted − observed" if row else "Mean predicted probability")
    fig.suptitle("Recalibrated boosting · 0.25° cells with at least 30 fires")
    fig.savefig(out/"risk_maps.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset",choices=["fires","weather"])
    figures(p.parse_args().dataset)
