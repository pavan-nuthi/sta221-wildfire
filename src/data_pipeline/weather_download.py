"""Download California gridMET subsets as compressed classic NetCDF."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import calendar
import gzip
import shutil
import subprocess
import tempfile
from urllib.parse import urlencode
from xml.etree import ElementTree
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/raw/gridmet"
VARIABLES = "tmmx tmmn rmax rmin vs pr vpd erc fm100 fm1000".split()
BASE = "https://thredds.northwestknowledge.net/thredds/ncss/grid/MET"


def fetch(url, dest):
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "300",
                    "-o", str(dest), url], check=True)


def download(item):
    variable, year = item
    target = CACHE / f"{variable}_{year}.nc.gz"
    if target.exists():
        return
    url = f"{BASE}/{variable}/{variable}_{year}.nc"
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        work = Path(temp)
        fetch(url + "/dataset.xml", work / "meta")
        name = ElementTree.parse(work / "meta").find(".//grid").attrib["name"]
        start = "12-25" if year == 1991 else "01-01"
        query = urlencode(dict(var=name, north=42.1, south=32.4, west=-124.6,
                               east=-114.0, time_start=f"{year}-{start}T00:00:00Z",
                               time_end=f"{year}-12-31T00:00:00Z", accept="netcdf"))
        fetch(url + "?" + query, work / "data")
        with netcdf_file(work / "data", mmap=False) as ds:
            expected = 7 if year == 1991 else 365 + calendar.isleap(year)
            if ds.variables[name].shape[0] != expected:
                raise ValueError(f"Incomplete time axis in {target}")
        with (work / "data").open("rb") as src, gzip.open(work / "compressed", "wb", compresslevel=1) as dst:
            shutil.copyfileobj(src, dst)
        (work / "compressed").replace(target)
    print(target.name, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, ((v, y) for y in range(1991, 2025) for v in VARIABLES)))
