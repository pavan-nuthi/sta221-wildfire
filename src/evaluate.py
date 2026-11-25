"""Test-period metrics with a paired whole-year bootstrap and calibration plots."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
from cohort import ROOT


def metrics(y, p, w):
    selected = w > 0
    y,p,w = y[selected],p[selected],w[selected]
    prevalence = np.average(y,weights=w)
    order = np.argsort(-p,kind="stable")
    # Fractional inclusion of the last observation for a weighted risk budget.
    def capture(fraction):
        ranked = w[order]
        used = np.clip(fraction*w.sum() - np.cumsum(ranked)+ranked,0,ranked)
        return np.dot(used,y[order]) / np.dot(w,y)
    return dict(prevalence=prevalence, average_precision=average_precision_score(y,p,sample_weight=w),
                roc_auc=roc_auc_score(y,p,sample_weight=w), brier=np.average((p-y)**2,weights=w),
                log_loss=np.average(-np.where(y,np.log(p),np.log1p(-p)),weights=w),
                capture_05=capture(.05),capture_10=capture(.10))


def evaluate(dataset):
    out = ROOT/"results"/dataset
    df = pd.read_parquet(out/"predictions.parquet")
    rows, intervals, bins, years, differences = [],[],[],[],[]
    columns = ["lasso_raw","lasso_platt","boost_raw","boost_platt"]
    for col in columns:
        for year, group in df.groupby("year"):
            years.append([col,year,group.y.mean(),group[col].mean(),len(group)])
    for split in ("test","test2"):
        for scope in ("all","federal"):
            group = df[(df.split == split) & ((scope=="all") | df.federal)]
            y = group.y.to_numpy()
            labels, index = np.unique(group.year,return_inverse=True)
            n = len(labels)
            rng = np.random.default_rng(221)
            draws = rng.multinomial(n,np.ones(n)/n,size=1000)
            patterns, inverse = np.unique(draws,axis=0,return_inverse=True)
            samples = {}
            for col in columns:
                p = group[col].to_numpy().clip(1e-12,1-1e-12)
                point = metrics(y,p,np.ones(len(p)))
                rows.append(dict(split=split,scope=scope,model=col,n=len(y),events=y.sum(),**point))
                reps = pd.DataFrame([metrics(y,p,pattern[index]) for pattern in patterns]).iloc[inverse]
                samples[col] = reps
                for key in point:
                    lo,hi = np.quantile(reps[key],[.025,.975])
                    intervals.append([split,scope,col,key,lo,hi])
                for _,part in group.groupby(pd.qcut(group[col],10,duplicates="drop"),observed=True):
                    bins.append([split,scope,col,len(part),part[col].mean(),part.y.mean()])
            for variant in ("raw","platt"):
                delta = samples["boost_"+variant] - samples["lasso_"+variant]
                for key in ("average_precision","roc_auc","brier","log_loss"):
                    lo,hi = np.quantile(delta[key],[.025,.975])
                    differences.append([split,scope,variant,key,lo,hi])
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(intervals,columns=["split","scope","model","metric","lower","upper"]).to_csv(out/"intervals.csv",index=False)
    pd.DataFrame(differences,columns=["split","scope","variant","metric","lower","upper"]).to_csv(out/"boost_minus_lasso.csv",index=False)
    rel = pd.DataFrame(bins,columns=["split","scope","model","fires","predicted","observed"])
    rel.to_csv(out/"reliability.csv",index=False)
    yearly = pd.DataFrame(years,columns=["model","year","observed","predicted","fires"])
    yearly.to_csv(out/"yearly.csv",index=False)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,(split,title) in zip(axes,[("test","2016–2020"),("test2","2021–2024")]):
        for name,g in rel[(rel.scope=="all") & (rel.split==split)].groupby("model"):
            ax.plot(g.predicted,g.observed,".-",label=name)
        limit = max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([0,limit],[0,limit],"k--",linewidth=.7)
        ax.set(title=title,xlabel="Mean predicted probability",ylabel="Observed fraction")
        ax.legend(fontsize=8)
    fig.savefig(out/"reliability.png",dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,4),layout="constrained")
    for name,g in yearly.groupby("model"):
        ax.plot(g.year,g.predicted,label=name)
    ax.plot(g.year,g.observed,"k.-",label="observed")
    for year in [2010.5,2015.5,2020.5]:
        ax.axvline(year,color="gray",linestyle=":")
    ax.set(xlabel="Year",ylabel="Large-fire fraction")
    ax.legend(ncol=3)
    fig.savefig(out/"yearly.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["fires","weather"])
    evaluate(parser.parse_args().dataset)
