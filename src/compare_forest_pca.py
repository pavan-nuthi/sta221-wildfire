"""Compare recalibrated predictions on identical fires with paired year resampling."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from forest_pca import OUT
from cohort import ROOT


def main():
    previous=pd.read_parquet(ROOT/"results/history_elastic/predictions.parquet")
    scores=previous[["id","year","split","y"]].copy()
    for name in ["lasso_cumulative","boost_cumulative","boost_five_year","elastic_cumulative"]:
        scores[name]=previous[name+"_platt"]
    for name in ["forest","full_ridge","pca_ridge"]:
        new=pd.read_parquet(OUT/f"{name}_predictions.parquet")
        assert scores[["id","year","split","y"]].equals(new[["id","year","split","y"]])
        scores[name]=new.platt
    estimates, contrasts=[],[]
    for period in ["test","test2"]:
        group=scores[scores.split==period]
        years,index=np.unique(group.year,return_inverse=True)
        n=len(years)
        draws=np.random.default_rng(221).multinomial(n,np.full(n,1/n),size=1000)
        patterns,inverse=np.unique(draws,axis=0,return_inverse=True)
        y=group.y.to_numpy()
        bootstrap={}
        for name in scores.columns[4:]:
            q=group[name].to_numpy().clip(1e-15,1-1e-15)
            loss=-np.where(y,np.log(q),np.log1p(-q))
            estimates.append([period,name,y.mean(),q.mean(),average_precision_score(y,q),loss.mean()])
            reps=[]
            for pattern in patterns:
                w=pattern[index]
                reps.append([average_precision_score(y,q,sample_weight=w),np.average(loss,weights=w)])
            bootstrap[name]=np.asarray(reps)[inverse]
        for candidate,reference in [("forest","boost_cumulative"),("forest","boost_five_year"),
                                    ("pca_ridge","full_ridge"),("pca_ridge","lasso_cumulative")]:
            delta=bootstrap[candidate]-bootstrap[reference]
            for i,metric in enumerate(["ap","log_loss"]):
                lo,hi=np.quantile(delta[:,i],[.025,.975])
                contrasts.append([period,candidate,reference,metric,lo,hi])
    pd.DataFrame(estimates,columns=["period","model","observed","predicted","ap","log_loss"]).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(contrasts,columns=["period","model","reference","metric","lower","upper"]).to_csv(OUT/"paired_intervals.csv",index=False)


if __name__=="__main__":
    main()
