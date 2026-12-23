#!/bin/bash
# The whole of both studies, in order of value.  Start one copy per free core (each process single-threaded): an item that
# another copy holds is skipped (flock), and every driver skips what is already done, so run it again after a restart.
# Needs PYTHONPATH (repository root and this folder) and one thread per process.  The particle filters (c, d) are much the
# slowest: they get fewer datasets than the other methods, never fewer particles.
cd "$(dirname "$0")" || exit 1
LOCKS=${RECOVERY_SCRATCH:-/home/claude/obc/recovery_work}/locks; mkdir -p "$LOCKS"
run() {
    local name; name=$(echo "$*" | tr ' ,' '__')
    echo "== $(date -u +%H:%M) [$$] $*"
    flock -n -E 75 "$LOCKS/$name" nice -n 5 python -u "$@"
    case $? in 0) ;; 75) echo "-- [$$] held by another copy: $*";; *) echo "FAILED: $*";; esac
}
run study1.py zero linear nk nkm regime members
run study1.py bf never
for d in low high; do run fit.py $d 1-5 abcdef; done
for d in low high; do run fit.py $d 6-10 abcdef; done
for d in low high; do run fit.py $d 11-20 abef; done
for d in low high; do run fit.py $d 1-5 df gaps; done
run fit.py low,high 1-2 abcdef truth
run fit.py low,high 1-3 cd seed2
run mcmc.py high 1 4000
for d in low high; do run fit.py $d 11-20 cd; done
echo "== [$$] queue finished"
