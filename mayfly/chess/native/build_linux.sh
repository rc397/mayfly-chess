#!/bin/sh
# builds mayfly_pick, mayfly_movegen and mayfly_walk and puts the .so files beside chess/*.py
#   sh chess/native/build_linux.sh
#   PYTHON=~/venv/bin/python sh chess/native/build_linux.sh
# built for that python only, its version is in the file names
# needs gcc, the python headers (python3-dev), numpy and setuptools
set -eu

PY="${PYTHON:-python3}"
cd "$(dirname "$0")"

# the file name ending this Python loads, e.g. .cpython-312-x86_64-linux-gnu.so
SUFFIX=$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

# a fresh build each time, so a stale object never reaches the .so
rm -rf build
"$PY" setup.py build_ext --inplace

for m in mayfly_pick mayfly_movegen mayfly_walk; do
    mv -f "$m$SUFFIX" "../$m$SUFFIX"
    echo "built chess/$m$SUFFIX"
done
rm -rf build
