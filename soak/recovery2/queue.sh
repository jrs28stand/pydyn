#!/bin/bash
# Full-run (or pilot) queue: bash queue.sh JOBFILE, start it twice for two workers.  Each line of JOBFILE is the arguments of
# fit2.py (MODEL DATASETS METHODS [CASES] [variant]), or mcmc MODEL K METHOD DRAWS.  Finished jobs are skipped and locked ones left to the other worker,
# so after a reboot just start it again.  A job cut off keeps its likelihoods in cache/ and replays them.
. /home/claude/obc/env.sh
cd "$(dirname "$(readlink -f "$0")")"; export PYTHONPATH=$PYTHONPATH:$PWD PYDYN_CKERNEL=1
for pass in 1 2 3; do                             # later passes take the jobs that waited for an e fit of the other worker
while read -r job; do
  case "$job" in ""|\#*) continue;; esac
  set -- $job
  # the particle filter methods use the corrected filter; the others give the same numbers with it (checked) and stay
  m=$3; [ "$1" = mcmc ] && m=$4
  case $m in c|d) export PYTHONPATH=/home/claude/obc/pydyn-new:$PWD;; *) export PYTHONPATH=/home/claude/obc/pydyn:$PWD;; esac
  if [ "$1" = mcmc ]; then                       # mcmc MODEL K METHOD DRAWS; the chain itself is resumable
    mkdir -p cache; flock -n "cache/lock_mcmc_$2_$3_$4" python -u mcmc.py $2 $3 $4 $5 < /dev/null
  else
    python -u fit2.py $job < /dev/null
  fi
done < "$1"
done
echo "queue finished $(date -u +%H:%M)"
