"""Construct the at-discovery cohort and historical predictors."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
FEDERAL = ["FS", "BLM", "NPS", "FWS", "BIA"]
BASE = ["lat", "lon", "season_sin", "season_cos", "hour", "time_missing",
        "prior_starts", "prior_large_share", "years_since_large"]
CATEGORIES = ["agency", "owner"]


def build():
    path = ROOT / "data/raw/Data/FPA_FOD_20260615.sqlite"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        df = pd.read_sql_query("""SELECT FOD_ID id, FIRE_YEAR year, DISCOVERY_DATE jd,
            DISCOVERY_TIME hhmm, LATITUDE lat, LONGITUDE lon, CONT_DATE closed,
            NWCG_REPORTING_AGENCY agency, OWNER_DESCR owner, FIRE_SIZE >= 300 y
            FROM Fires WHERE STATE='CA' ORDER BY DISCOVERY_DATE, FOD_ID""", db)
    assert (len(df), df.y.sum()) == (283285, 3243)
    df = df[df.lat.between(32.4, 42.1) & df.lon.between(-124.6, -114)].copy()
    df["date"] = pd.to_datetime(df.jd - 2440587.5, unit="D")
    assert df.id.is_unique and df.date.dt.year.eq(df.year).all() and df.y.notna().all()
    phase = 2*np.pi*(df.date.dt.dayofyear-1)/np.where(df.date.dt.is_leap_year, 366, 365)
    df["season_sin"], df["season_cos"] = np.sin(phase), np.cos(phase)
    time = pd.to_numeric(df.hhmm, errors="coerce")
    df["hour"] = (time // 100).where((time // 100 < 24) & (time % 100 < 60))
    df["time_missing"] = df.hour.isna().astype(int)
    df["split"] = pd.cut(df.year, [1991, 2010, 2015, 2020, 2024],
                         labels=["train", "recal", "test", "test2"])
    df["federal"] = df.agency.isin(FEDERAL)
    df[CATEGORIES] = df[CATEGORIES].fillna("Unknown")
    # Only closed fires contribute outcomes. Dates tied with discovery are excluded.
    for _, cell in df.groupby([np.floor(df.lat*10), np.floor(df.lon*10)]):
        dates = cell.jd.to_numpy()
        known = cell[cell.closed.ge(cell.jd)].sort_values("closed")
        n = np.searchsorted(known.closed, dates)
        k = np.r_[0, known.y.cumsum()][n]
        large = known[known.y == 1]
        count = np.searchsorted(large.closed, dates)
        last = np.r_[np.nan, large.jd.cummax()][count]
        df.loc[cell.index, "prior_starts"] = np.searchsorted(dates, dates)
        df.loc[cell.index, "prior_large_share"] = (k + .05)/(n + 5)
        df.loc[cell.index, "years_since_large"] = (dates - last)/365.25
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["jd","closed","hhmm"]).to_parquet(PROCESSED / "fires.parquet", index=False)
    print(df.groupby("split", observed=True).y.agg(["size", "sum"]))


if __name__ == "__main__":
    build()
