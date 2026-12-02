#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p data/raw
cd data/raw
if [ ! -f fires.zip ]; then
    curl -fL --retry 3 -o fires.partial.zip https://www.fs.usda.gov/rds/archive/products/RDS-2013-0009.7/RDS-2013-0009.7_Data_Format4_SQLITE.zip
    echo "a5d691bdbcf5a3de6a7e0d94380df311dd2c552645395312e55510424a7483fb  fires.partial.zip" | shasum -a 256 -c -
    mv fires.partial.zip fires.zip
fi
echo "a5d691bdbcf5a3de6a7e0d94380df311dd2c552645395312e55510424a7483fb  fires.zip" | shasum -a 256 -c -
unzip -n fires.zip 'Data/FPA_FOD_20260615.sqlite'
