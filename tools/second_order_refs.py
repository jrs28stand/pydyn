# This file is part of pydyn (GPL-3.0-or-later).
"""Generate the Dynare 7.2 / Octave references of tests/test_second_order.py (tests/data/second_order/ref_<case>_<variant>.mat).

    python tools/second_order_refs.py [--src /home/claude/dl/src72] [--out tests/data/second_order] [--only case ...] [--kernels]

Every ``tests/data/second_order/<case>.mod`` ends with a ``stoch_simul(order=2, ..., @@OPTS@@)`` line; the variants substitute
``@@OPTS@@``: ``qz`` (Dynare's default path), ``cr`` (dr=cycle_reduction), ``lr`` (dr=logarithmic_reduction) and ``ko``
(k_order_solver, Dynare's C++ solver)."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = {"qz": "", "cr": ",dr=cycle_reduction", "lr": ",dr=logarithmic_reduction", "ko": ",k_order_solver"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/claude/dl/src72")
    ap.add_argument("--out", default=str(HERE.parent / "tests" / "data" / "second_order"))
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--kernels", action="store_true", help="only (re)generate kernels.mat, the MEX kernels' and operators' references")
    a = ap.parse_args()
    out = Path(a.out)
    if a.kernels:
        script = (f"warning('off','all'); addpath('{a.src}/matlab'); addpath('{HERE}'); more off; dynare_config; "
                  f"second_order_kernels_ref('{out / 'kernels.mat'}'); exit(0)")
        env = {**os.environ, "GLIBC_TUNABLES": "glibc.rtld.execstack=2", "source_root": a.src}
        r = subprocess.run(["octave", "--no-gui", "--no-init-file", "--quiet", "--eval", script], env=env, capture_output=True, text=True)
        print("kernels", "ok" if (out / "kernels.mat").exists() else "FAILED\n" + r.stdout[-1500:] + r.stderr[-800:])
        return
    for mod in sorted(out.glob("*.mod")):
        if a.only and mod.stem not in a.only:
            continue
        for var, opts in VARIANTS.items():
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / mod.name).write_text(mod.read_text().replace("@@OPTS@@", opts))
                for extra in mod.parent.glob(mod.stem + "_*.m"):
                    shutil.copy(extra, d)
                target = out / f"ref_{mod.stem}_{var}.mat"
                script = (f"warning('off','all'); addpath('{a.src}/matlab'); addpath('{HERE}'); more off; "
                          f"second_order_ref('{mod.name}','{target}'); exit(0)")
                env = {**os.environ, "GLIBC_TUNABLES": "glibc.rtld.execstack=2", "source_root": a.src}
                r = subprocess.run(["octave", "--no-gui", "--no-init-file", "--quiet", "--eval", script], cwd=d, env=env,
                                   capture_output=True, text=True)
                print(mod.stem, var, "ok" if target.exists() else "FAILED\n" + r.stdout[-1500:] + r.stderr[-800:], flush=True)


if __name__ == "__main__":
    main()
