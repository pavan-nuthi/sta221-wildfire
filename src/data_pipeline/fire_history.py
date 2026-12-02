"""Build the rolling local history features used by multiple models."""
import numpy as np
import pandas as pd


def add_window(df):
    """Add strictly prior starts in the same cell and years of archive coverage."""
    dates = df.date
    start = dates - pd.DateOffset(years=5)
    coverage = (dates - start.clip(lower=pd.Timestamp('1992-01-01')))/(dates-start)
    df['observed_years'] = 5*coverage
    count = pd.Series(0, index=df.index, dtype=int)
    for _,g in df.groupby([np.floor(df.lat*10),np.floor(df.lon*10)]):
        ordered = g.sort_values('date').index
        days = dates.loc[ordered].to_numpy()
        count.loc[ordered] = np.searchsorted(days,days)-np.searchsorted(days,start.loc[ordered])
    df['starts_5y'] = count
    assert (count<=df.prior_starts).all()
    assert np.array_equal(df.loc[coverage<1,'prior_starts'],count[coverage<1])
    assert coverage.between(0,1).all()
