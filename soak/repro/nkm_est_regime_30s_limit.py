"""December 2026 re-run, part C task 127 (occest_nkm.mod, shock scale 2.8 x sd, horizon 40): under the new default (obc_formulation='auto' = regime for
the approx class) obc_method='news' fails in a 1000-period segment (segment 23, 'not_converged') after 30 s, the time limit of RegimeOBC's integer
programme for one failing period; OccBin cycles in the same segment (OccbinPeriodicError 310 / maxit 311 elsewhere).  Replays the task:
    SOAK_TAG=dec python3 soak/repro/nkm_est_regime_30s_limit.py   (about 1-2 minutes; prints the slow_failure anomaly)
"""
import os
import subprocess
import sys

env = dict(os.environ, SOAK_TAG="dec")
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.exit(subprocess.call([sys.executable, os.path.join(root, "soak/run.py"), "C", "--replay", "127"], env=env, cwd=root))
