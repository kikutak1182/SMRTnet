#!/bin/bash
set -eo pipefail
cd "${SGE_O_WORKDIR:-$PWD}"
if [ -f /opt/rh/gcc-toolset-12/enable ]; then source /opt/rh/gcc-toolset-12/enable; fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export COMPILER="$(g++ --version | head -1)"
export PYTHONPATH="$PWD"
dir=runs/riboprint_prefilter
mkdir -p "$dir"
g++ -std=c++17 -O3 -march=native -fPIC -shared experiments/riboprint_prefilter/scan.cpp -o "$dir/scan.${JOB_ID:-local}.so"
mv "$dir/scan.${JOB_ID:-local}.so" "$dir/scan.so"
exec .venv-local/bin/python -u -m experiments.riboprint_prefilter.benchmark
