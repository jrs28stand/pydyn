#!/usr/bin/env python3
"""Numbers of docs/OPTIMISERS_VERIFICATION.md from the artefacts the other scripts leave in $CHK_OUT.

    python analyse.py fs2000_9 [--noise-amp 1.2e-14]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa


def rel(a, b):
    d = np.abs(a - b) / np.abs(b)
    return float(d.max()), float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    name = sys.argv[1]
    d = OUT / name
    st = [p for p in d.glob("log.bin.*.state")][0]
    pre, opt, _ = read_octave_log(d / "log.bin")
    o = read_state(st)
    rec = np.load(d / f"{name}_record.npz"); rep = np.load(d / f"{name}_replay.npz"); ev = np.load(d / f"{name}_eval.npz")
    end, extra = read_end(d / "end.txt")
    X = np.array([c[0] for c in opt]); F = np.array([c[1] for c in opt])
    print(f"== {name}: Octave made {len(pre)} objective call(s) before the optimiser and {len(opt)} from the optimiser start to the end of the run")
    print("-- 1. random numbers")
    print("   state vectors equal (rand, randn):", np.array_equal(o['rand_state'], rec['rand_state']), np.array_equal(o['randn_state'], rec['randn_state']))
    print("   next 5000 uniforms / normals bitwise equal:", np.array_equal(o['u'], rec['u']), np.array_equal(o['z'], rec['z']))
    n = len(rec['f'])
    print(f"-- 2. replay: pydyn's optimiser made {n} calls, Octave's optimiser {extra.get('funcCount', '?')} counted")
    k = int(np.argmax(np.any(X[:n] != rec['x'], axis=1))) if np.any(X[:n] != rec['x']) else None
    print("   natural run (pydyn's own objective): first call whose x differs from Octave's:", k, "of", n)
    print("   replay run: x bitwise equal to Octave's path in all calls:", np.array_equal(rep['x'], X[:len(rep['x'])]), len(rep['x']))
    print("   replay end point bitwise equal to Octave's:", np.array_equal(rep['end'], end))
    print("   natural end point vs Octave: max-component rel %.2e, norm rel %.2e" % rel(rec['end'], end))
    print("-- 3. objective at Octave's points (pydyn evaluates Octave's x)")
    fp = ev['f']
    both = np.isfinite(F) & np.isfinite(fp)
    print("   points %d, Octave finite %d, pydyn finite %d, finite in both %d, finite status differs at %d" % (
        len(F), np.isfinite(F).sum(), np.isfinite(fp).sum(), both.sum(), (np.isfinite(F) != np.isfinite(fp)).sum()))
    dd = (fp - F)[both]; r = np.abs(dd) / np.abs(F[both]); ulp = np.abs(dd) / np.spacing(np.abs(F[both]))
    near = np.abs(F[both] - F[np.argmin(F)]) < 1e-2 * 1.0 + 0
    near = np.abs(F[both] + abs(extra['log_density'])) < 1e-2 if 'log_density' in extra else near
    print("   bitwise equal: %d; near the optimum (|f - f*| < 0.01, %d points): rms rel %.2e, max rel %.2e, median ulp %.0f, 90th pct %.0f ulp" % (
        (dd == 0).sum(), near.sum(), np.sqrt(np.mean(r[near] ** 2)), r[near].max(), np.median(ulp[near]), np.percentile(ulp[near], 90)))
    print("   all finite points: median rel %.1e, max rel %.1e" % (np.median(r), r.max()))
    sel = np.where(both)[0][r > 1e-9]
    print("   points with rel diff > 1e-9: %d (|f - f*| > 0.01 for all of them: %s)" % (len(sel), bool(np.all(np.abs(F[sel] + abs(extra['log_density'])) > 1e-2))))
    print("-- 4. sensitivity (Octave's optimiser on Octave's objective times (1 + a*u), u uniform in [-1,1])")
    res = []
    for p in sorted(q for q in OUT.glob(f"{name}_oct_noise_*") if (q / "end.txt").exists()):
        e, _ = read_end(p / "end.txt"); res.append((p.name, *rel(e, end)))
    for nm, a, b in res:
        print("   %-28s max-component rel %.2e  norm rel %.2e" % (nm, a, b))
    ns = sorted(d.glob(f"{name}_noisy_*.npz"))
    if ns:
        v = np.array([rel(np.load(p)['end'], end) for p in ns])
        print("   pydyn with the same noise on top of its own objective, %d seeds: max-component rel median %.2e (min %.2e, max %.2e); norm rel median %.2e" % (
            len(v), np.median(v[:, 0]), v[:, 0].min(), v[:, 0].max(), np.median(v[:, 1])))


main()
