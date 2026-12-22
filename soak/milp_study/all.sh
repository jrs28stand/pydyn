#!/bin/sh
# The full study, one process at a time (about 75 minutes).  Run from the repository root.
for o in 1 2; do
  M="nkm nkm_est bf sw"; [ $o = 1 ] && [ -n "$SKIP_NKM1" ] && M="bf sw"
  for m in $M; do timeout 900 python3 soak/milp_study/run.py $m $o auto ${B:-200}; done
  for m in zlbm_1e-3 zlbm_1e-2 zlbm_5e-2 zlb2m_1e-3 zlb2m_1e-2 zlb2m_5e-2 nkocc_1e-3 nkocc_1.5e-2; do timeout 500 python3 soak/milp_study/run.py $m $o auto ${S:-40}; done
  for m in zlb zlb2 borrcon; do timeout 500 python3 soak/milp_study/run.py $m $o regime ${S:-40}; done
done
echo DONE
