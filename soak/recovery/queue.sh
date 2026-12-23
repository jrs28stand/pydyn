#!/bin/bash
# The whole of both studies, one process at a time, in order of value.  Every driver skips what is done, so run it again
# after a restart.  Needs PYTHONPATH (repository root and this folder) and one thread.  The particle filters (c, d) are
# much the slowest: they get fewer datasets than the other methods, never fewer particles.
cd "$(dirname "$0")" || exit 1
run() { echo "== $(date -u +%H:%M) $*"; nice -n 5 python -u "$@" || echo "FAILED: $*"; }
run fit.py low,high 1-5 abcdef
run study1.py
run fit.py low,high 6-10 abcdef
run fit.py low,high 11-20 abef
run fit.py low,high 1-5 df gaps
run fit.py low,high 1-2 abcdef truth
run fit.py low,high 1-3 cd seed2
run mcmc.py high 1 4000
run fit.py low,high 11-20 cd
echo "== queue finished"
