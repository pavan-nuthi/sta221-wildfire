"""Join seven strictly preceding days on the source grid; cache annual joins."""
import gzip
import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from scipy.ndimage import distance_transform_edt
from data_pipeline.cohort import PROCESSED
from data_pipeline.weather_download import CACHE, VARIABLES


def load_grid(var, year, tail_only=False):
    with gzip.open(CACHE / f"{var}_{year}.nc.gz", "rb") as stream, netcdf_file(stream, mmap=False) as ds:
        field = next(v for v in ds.variables.values() if len(v.shape) == 3)
        lat, lon = (ds.variables[k][:].copy() for k in ("lat","lon"))
        dates = pd.Timestamp("1900-01-01") + pd.to_timedelta(ds.variables["day"][:], unit="D")
        start = pd.Timestamp(year,12,25) if year == 1991 else pd.Timestamp(year,1,1)
        assert dates.equals(pd.date_range(start,pd.Timestamp(year,12,31)))
        raw = field[-7:].copy() if tail_only else field[:]
        packing = (field._FillValue, getattr(field,"scale_factor",1),
                   getattr(field,"add_offset",0), getattr(field,"_Unsigned",b""))
        return lat, lon, raw, packing


def join_year(group, year):
    joined = pd.DataFrame({"id":group.id,"wx_imputed":0})
    days = group.date.dt.dayofyear.to_numpy()[:,None] - 1 + np.arange(-7,0)
    for var in VARIABLES:
        last_lat, last_lon, tail, last_packing = load_grid(var,year-1,tail_only=True)
        lat, lon, raw, packing = load_grid(var,year)
        assert np.array_equal(lat,last_lat) and np.array_equal(lon,last_lon)
        assert packing == last_packing
        fill, scale, offset, unsigned = packing
        rows = np.abs(group.lat.to_numpy()[:,None]-lat).argmin(axis=1)
        cols = np.abs(group.lon.to_numpy()[:,None]-lon).argmin(axis=1)
        ocean = raw[0] == fill
        nearest = distance_transform_edt(ocean,return_distances=False,return_indices=True)
        imputed = ocean[rows,cols]
        rows, cols = nearest[:,rows,cols]
        packed = raw[np.maximum(days,0),rows[:,None],cols[:,None]]
        prev = tail[days.clip(-7,-1),rows[:,None],cols[:,None]]
        packed = np.where(days < 0,prev,packed)
        missing = packed == fill
        if unsigned == b"true" and packed.dtype.kind == "i":
            packed = packed.astype(np.dtype(f"u{packed.dtype.itemsize}"))
        values = packed.astype(float)*scale + offset
        values[missing] = np.nan
        joined.loc[imputed | missing.any(axis=1),"wx_imputed"] = 1
        stats = {"last":values[:,-1],"mean":values.mean(axis=1)}
        if var == "pr":
            stats["total"] = values.sum(axis=1)
        elif var in ("rmax","rmin","fm100","fm1000"):
            stats["min"] = values.min(axis=1)
        else:
            stats["max"] = values.max(axis=1)
        for key,array in stats.items():
            joined[f"wx_{var}_{key}"] = array
    return joined


def build():
    fires = pd.read_parquet(PROCESSED/"fires.parquet")
    cache = PROCESSED/"weather_by_year"
    cache.mkdir(exist_ok=True)
    parts = []
    for year, group in fires.groupby("year",sort=True):
        target = cache/f"{year}.parquet"
        if not target.exists():
            joined = join_year(group,year)
            partial = target.with_suffix(".partial")
            joined.to_parquet(partial,index=False)
            partial.replace(target)
            print(year,flush=True)
        parts.append(pd.read_parquet(target))
    weather = pd.concat(parts,ignore_index=True)
    combined = fires.merge(weather,on="id",validate="one_to_one")
    assert len(fires)==len(combined)
    combined.to_parquet(PROCESSED/"weather.parquet",index=False)


if __name__ == "__main__":
    build()
