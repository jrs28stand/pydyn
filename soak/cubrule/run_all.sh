#!/bin/sh
# resumable: each call continues from the lines already in the output files
cd /home/claude/work/pydyn-soak
R=soak/cubrule/results
for spec in "nkm 1 5000 500" "nkm 2 5000 500" "zlb2m_1e-3 1 3000 500" "zlb2m_1e-3 2 3000 500" "zlb2 1 4000 500 --lcp" "zlb2 2 4000 500 --lcp" "bf 1 1500 100" "bf 2 1000 100"; do
  set -- $spec
  nice -n 10 python soak/cubrule/long_run.py $1 $2 $3 $4 $R/LONG_$1_x$2.jsonl $5
done
