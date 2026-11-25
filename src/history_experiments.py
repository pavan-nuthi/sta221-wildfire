"""Compare windowed fire history and elastic-net penalties on the weather cohort."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits
from cohort import ROOT, PROCESSED, CATEGORIES
from train import model
from elastic_logit import ElasticLogit

REFERENCE = ROOT/'results/weather'
OUT = ROOT/'results/history_elastic'


def add_window(df):
    dates = df.date
    start = dates - pd.DateOffset(years=5)
    coverage = (dates - start.clip(lower=pd.Timestamp('1992-01-01')))/(dates-start)
    df['observed_years'] = 5*coverage
    count = np.zeros(len(df),dtype=int)
    for _,g in df.groupby([np.floor(df.lat*10),np.floor(df.lon*10)]):
        ordered = g.sort_values('date').index
        days = dates.loc[ordered].to_numpy()
        count[ordered] = np.searchsorted(days,days)-np.searchsorted(days,start.loc[ordered])
    df['starts_5y'] = count
    assert (count<=df.prior_starts).all()
    assert np.array_equal(df.loc[coverage<1,'prior_starts'],count[coverage<1])
    assert coverage.between(0,1).all()


def tune_penalty(df, numeric):
    rows=[]
    features=numeric+CATEGORIES
    for end,stop in [(2000,2003),(2003,2006),(2006,2010)]:
        tr=df.year<=end
        va=df.year.between(end+1,stop)
        encoder=model('lasso',numeric,.1)[0]
        x=encoder.fit_transform(df.loc[tr,features])
        v=encoder.transform(df.loc[va,features])
        for ratio in [0,.25,.5,.75,1]:
            for c in [.01,.1,1.]:
                est=ElasticLogit(C=c,l1_ratio=ratio).fit(x,df.y[tr])
                prob=est.predict_proba(v)[:,1]
                rows.append([end,c,ratio,log_loss(df.y[va],prob),average_precision_score(df.y[va],prob)])
        print('Validated through',stop,flush=True)
    scores=pd.DataFrame(rows,columns=['train_end','C','l1_ratio','log_loss','ap'])
    scores.to_csv(OUT/'penalty_validation.csv',index=False)
    means=scores.groupby(['C','l1_ratio']).log_loss.mean()
    # Select the best mixed penalty for the requested estimator. Keep pure
    # ridge and pure LASSO fold scores as endpoint comparisons.
    mixed = means[means.index.get_level_values('l1_ratio').isin([.25,.5,.75])]
    c,ratio=mixed.idxmin()
    return make_pipeline(model('lasso',numeric,.1)[0],ElasticLogit(C=c,l1_ratio=ratio)),(c,ratio)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_parquet(PROCESSED/'weather.parquet').reset_index(drop=True)
    add_window(df)
    pred=pd.read_parquet(REFERENCE/'predictions.parquet')
    assert pred.id.equals(df.id) and pred.y.equals(df.y)
    meta=df[['id','year','split','y']].copy()
    variants={}
    def fit_variant(key,pipe,features,setting):
        tr=df.split=='train'
        cal=df.split=='recal'
        pipe.fit(df.loc[tr,features],df.y[tr])
        p=pipe.predict_proba(df[features])[:,1]
        z=logit(p.clip(1e-12,1-1e-12)).reshape(-1,1)
        calibrator=LogisticRegression(penalty=None).fit(z[cal],df.y[cal])
        variants[key]=(p,calibrator.predict_proba(z)[:,1])
        joblib.dump(dict(model=pipe,calibrator=calibrator,features=features,setting=setting),OUT/f'{key}.joblib')
        print(key,setting,flush=True)
    for name in ['lasso','boost']:
        ref=joblib.load(REFERENCE/f'{name}.joblib')
        numeric=[f for f in ref['features'] if f not in CATEGORIES]
        variants[name+'_cumulative']=(pred[name+'_raw'],pred[name+'_platt'])
        for tag,extra in [('removed',[]),('five_year',['starts_5y','observed_years'])]:
            nums=[f for f in numeric if f!='prior_starts']+extra
            fit_variant(name+'_'+tag,model(name,nums,ref['setting']),nums+CATEGORIES,ref['setting'])
    pipe,setting=tune_penalty(df,numeric)
    fit_variant('elastic_cumulative',pipe,numeric+CATEGORIES,setting)
    rows=[]
    for key,(raw,calibrated) in variants.items():
        for kind,p in [('raw',raw),('platt',calibrated)]:
            meta[key+'_'+kind]=np.asarray(p)
            for label in ['test','test2',*range(2016,2025)]:
                mask=(df.split==label) if isinstance(label,str) else (df.year==label)
                y=df.y[mask].to_numpy()
                q=np.asarray(p)[mask]
                top=np.argsort(-q,kind='stable')[:int(np.ceil(.1*len(y)))]
                rows.append([key,kind,label,len(y),y.sum(),y.mean(),q.mean(),q.mean()-y.mean(),
                             average_precision_score(y,q),roc_auc_score(y,q),log_loss(y,q),
                             np.mean((y-q)**2),y[top].sum()/y.sum()])
    pd.DataFrame(rows,columns=['model','calibration','period','fires','events','observed','predicted','gap','ap','roc_auc','log_loss','brier','capture_10']).to_csv(OUT/'metrics.csv',index=False)
    meta.to_parquet(OUT/'predictions.parquet',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
