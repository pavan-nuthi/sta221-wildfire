"""Exact interventional Shapley contributions and held-out annual scores."""
from math import comb
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cohort import PROCESSED, ROOT


def leaves(nodes, i=0, path=()):
    node = nodes[i]
    if node["is_leaf"]:
        yield path, node["value"]
    else:
        assert not node["is_categorical"]
        rule = (node["feature_idx"], node["num_threshold"])
        for child, left in [("left", True), ("right", False)]:
            yield from leaves(nodes, node[child], path + ((*rule, left),))


def tree_contributions(est, x, bg, groups, n_features):
    # Each leaf is a conjunction involving only its path's features.
    # Enumerate their coalitions; all off-path features are dummy players.
    phi = np.zeros((len(x), n_features))
    for trees in est._predictors:
        for path, value in leaves(trees[0].nodes):
            players = sorted({groups[col] for col, _, _ in path})
            k = len(players)
            if not k:
                continue
            def patterns(data):
                masks = np.zeros(len(data), dtype=int)
                for j, player in enumerate(players):
                    passed = np.ones(len(data), dtype=bool)
                    for col, threshold, left in path:
                        if groups[col] == player:
                            passed &= ((data[:, col] <= threshold) == left)
                    masks += passed.astype(int) << j
                return masks
            reference = patterns(bg)
            target = patterns(x)
            full = (1 << k) - 1
            codes = np.arange(full + 1)
            # Unknown feature groups come jointly from one background fire.
            game = np.array([((codes & s) == s) * np.mean((reference | s) == full)
                             for s in codes])
            for j, player in enumerate(players):
                bit = 1 << j
                effect = sum((game[s | bit] - game[s]) / (k * comb(k-1, bin(s).count('1')))
                             for s in codes if not s & bit)
                phi[:, player] += value * effect[target]
    return phi


def main():
    out = ROOT/"results/weather"
    data = pd.read_parquet(PROCESSED/"weather.parquet")
    test = data[data.year >= 2016].reset_index(drop=True)
    bg = data[data.split == "train"].sample(512, random_state=221)
    predictions = pd.read_parquet(out/"predictions.parquet").set_index("id").loc[test.id]
    annual, importance = [], []
    for name in ["lasso","boost"]:
        bundle = joblib.load(out/f"{name}.joblib")
        pipeline, cal = bundle["model"], bundle["calibrator"]
        features = bundle["features"]
        encode, est = pipeline
        x, reference = [encode.transform(d[features]) for d in [test,bg]]
        assert np.isfinite(x).all() and np.isfinite(reference).all()
        groups = []
        for field in encode.get_feature_names_out():
            kind, label = field.split("__",1)
            groups.append(features.index(label if kind=="num" else label.split("_")[0]))
        if name=="lasso":
            encoded = (x - reference.mean(axis=0))*est.coef_[0]
            phi = np.column_stack([encoded[:,np.array(groups)==i].sum(axis=1) for i in range(len(features))])
        else:
            phi = tree_contributions(est,x,reference,groups,len(features))
        base = est.decision_function(reference).mean()
        np.testing.assert_allclose(base + phi.sum(axis=1),est.decision_function(x),atol=1e-10)
        base = cal.intercept_[0] + cal.coef_[0,0]*base
        phi *= cal.coef_[0,0]
        p = predictions[name+"_platt"].to_numpy()
        raw_score = est.decision_function(x)
        clip_adjustment = cal.coef_[0,0]*(np.clip(raw_score,logit(1e-12),logit(1-1e-12))-raw_score)
        np.testing.assert_allclose(expit(base+phi.sum(axis=1)+clip_adjustment),p,atol=1e-12)
        rows = test[["id","year","y"]].copy()
        rows["base_log_odds"], rows["probability"] = base,p
        rows["clipping_adjustment"] = clip_adjustment
        rows.join(pd.DataFrame(phi,columns=features)).to_parquet(out/f"shap_{name}.parquet",index=False)
        for period, use in [("2016–2020",test.year<=2020),("2021–2024",test.year>=2021)]:
            for feat, v in zip(features,np.abs(phi[use]).mean(axis=0)):
                importance.append([name,period,feat,v])
        for year, g in rows.groupby("year"):
            q,y = g.probability,g.y
            annual.append([name,year,len(g),int(y.sum()),y.mean(),q.mean(),q.mean()-y.mean(),
                           average_precision_score(y,q),roc_auc_score(y,q),np.mean((q-y)**2),log_loss(y,q)])
    imp=pd.DataFrame(importance,columns=["model","period","feature","mean_abs_shap"])
    imp.to_csv(out/"shap_importance.csv",index=False)
    timeline=pd.DataFrame(annual,columns=["model","year","fires","events","observed","predicted","gap","average_precision","roc_auc","brier","log_loss"])
    timeline.to_csv(out/"annual_test_metrics.csv",index=False)
    fig,axes=plt.subplots(2,1,figsize=(8,6),layout="constrained")
    for model,g in timeline.groupby("model"):
        axes[0].plot(g.year,100*g.predicted,"o-",label=model)
        axes[1].plot(g.year,100*g.average_precision,"o-",label=model)
    axes[0].plot(g.year,100*g.observed,"k.--",label="Observed")
    axes[1].plot(g.year,100*g.observed,"k.--",label="Prevalence")
    for ax,label in zip(axes,["Large-fire rate (%)","Average precision (%)"]):
        ax.set_ylabel(label)
        ax.axvline(2020.5,color="gray",ls=":")
        ax.legend()
    axes[1].set_xlabel("Held-out fire year")
    fig.savefig(out/"annual_test_metrics.png",dpi=160)


if __name__=="__main__":
    main()
