#!/bin/sh
# One command for the extra tier-2 cases (SW 2007, the fs2000 analytic_derivation pair), Octave + pydyn (default path) + pydyn in
# Octave mode.  Refuses to start unless the load average is below 0.6 (idle machine); waits between runs if the load rises.
# Usage: bench/run_tier2_extra.sh [OUT]      (default OUT: bench/results/tier2-extra-<date>)
set -e
cd "$(dirname "$0")/.."
OUT=${1:-bench/results/tier2-extra-$(date +%Y-%m-%d)}
export PYTHONPATH="$PWD" DYNARE_PREPROCESSOR=${DYNARE_PREPROCESSOR:-/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor}
python3 bench/tier2_extra.py run --out "$OUT"
python3 bench/tier2_extra.py report --out "$OUT"
