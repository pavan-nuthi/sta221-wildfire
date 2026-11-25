"""Audit saved predictions and independently reproduce three raw seven-day windows."""
import argparse
import gzip
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from scipy.special import logit
from cohort import PROCESSED, ROOT
from weather_download import CACHE


@lru_cache(maxsize=2)
def raw_erc(year):
    with gzip.open(CACHE / f"erc_{year}.nc.gz","rb") as stream, netcdf_file(stream,mmap=False) as ds:
        v = next(v for v in ds.variables.values() if len(v.shape)==3)
        dates = pd.Timestamp("1900-01-01") + pd.to_timedelta(ds.variables["day"][:],unit="D")
        return dates,ds.variables["lat"][:].copy(),ds.variables["lon"][:].copy(),v[:].copy(),v._FillValue,v.scale_factor,v.add_offset


def audit_weather(df,out):
    audits = []
    cases = {"January":df[df.date.dt.dayofyear <= 6],
             "inland":df[(df.lon > -120) & (df.wx_imputed == 0)],
             "coastal":df.nsmallest(1,"lon")}
    for case, group in cases.items():
        fire = group.iloc[0]
        values = []
        for lag in range(7,0,-1):
            day = fire.date-pd.Timedelta(days=lag)
            dates,lat,lon,grid,fill,scale,offset = raw_erc(day.year)
            layer = grid[dates.get_loc(day)]
            distance = (lat[:,None]-fire.lat)**2 + (lon[None,:]-fire.lon)**2
            cell = np.unravel_index(np.argmin(distance), distance.shape)
            if layer[cell] == fill:
                rr,cc = np.indices(layer.shape)
                distance = (rr-cell[0])**2+(cc-cell[1])**2
                distance = np.where(layer != fill,distance,np.inf)
                # Grid-index ties can have several equally near cells.
                candidates = np.argwhere(distance == distance.min())
                cell = tuple(min(candidates,key=lambda pair:(pair[1],pair[0])))
            values.append(float(layer[cell])*scale+offset)
        assert np.allclose([np.mean(values),np.max(values),values[-1]],
                           [fire.wx_erc_mean,fire.wx_erc_max,fire.wx_erc_last])
        audits.append([case,fire.id,fire.date,*values])
    pd.DataFrame(audits,columns=["case","id","discovery",*[f"d_minus_{i}" for i in range(7,0,-1)]]).to_csv(out/"weather_spot_checks.csv",index=False)
    weather = ["wx_vpd_mean","wx_erc_mean","wx_fm1000_mean","wx_imputed"]
    df.groupby(["split","y"],observed=True)[weather].mean().to_csv(out/"weather_by_split.csv")
    missing = df.filter(regex="^wx_").isna().any(axis=1)
    assert (~missing | df.wx_imputed.eq(1)).all()


def check(dataset):
    out = ROOT/"results"/dataset
    df = pd.read_parquet(PROCESSED/f"{dataset}.parquet")
    pred = pd.read_parquet(out/"predictions.parquet")
    assert df.id.equals(pred.id) and len(df)==283283
    check_rows = np.linspace(0,len(df)-1,101,dtype=int)
    for name in ["boost","lasso"]:
        artifact = joblib.load(out/f"{name}.joblib")
        p = artifact["model"].predict_proba(df.iloc[check_rows][artifact["features"]])[:,1]
        q = artifact["calibrator"].predict_proba(logit(p.clip(1e-12,1-1e-12)).reshape(-1,1))[:,1]
        assert np.allclose(p,pred.iloc[check_rows][name+"_raw"])
        assert np.allclose(q,pred.iloc[check_rows][name+"_platt"])
    if dataset == "weather":
        audit_weather(df,out)
    print(f"Validated {len(df):,} {dataset} records, model reloads and saved probabilities.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["fires","weather"])
    check(parser.parse_args().dataset)
