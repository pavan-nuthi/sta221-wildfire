"""Paired year-block bootstrap for changes from each original weather model."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from history_experiments import OUT


def compare():
    pred=pd.read_parquet(OUT/'predictions.parquet')
    rows=[]
    for period in ['test','test2']:
        df=pred[pred.split==period]
        years,index=np.unique(df.year,return_inverse=True)
        n=len(years)
        draws=np.random.default_rng(221).multinomial(n,np.full(n,1/n),size=1000)
        patterns,inverse=np.unique(draws,axis=0,return_inverse=True)
        y=df.y.to_numpy()
        sampled={}
        for column in df.filter(regex='_platt$'):
            q=df[column].to_numpy()
            losses=-np.where(y,np.log(q.clip(1e-15,1)),np.log1p(-q.clip(0,1-1e-15)))
            stats=[]
            for pattern in patterns:
                w=pattern[index]
                stats.append([average_precision_score(y,q,sample_weight=w),
                              np.average(losses,weights=w),np.average(q-y,weights=w)])
            sampled[column]=np.asarray(stats)[inverse]
        for key,stats in sampled.items():
            if key in ['boost_cumulative_platt','lasso_cumulative_platt']:
                continue
            reference=('boost' if key.startswith('boost') else 'lasso')+'_cumulative_platt'
            for i,metric in enumerate(['ap','log_loss','gap']):
                lo,hi=np.quantile((stats-sampled[reference])[:,i],[.025,.975])
                rows.append([period,key,reference,metric,lo,hi])
    pd.DataFrame(rows,columns=['period','candidate','reference','metric','lower','upper']).to_csv(OUT/'paired_intervals.csv',index=False)


if __name__=='__main__':
    compare()
