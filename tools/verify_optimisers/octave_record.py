#!/usr/bin/env python3
"""Run one Dynare 7.2 test file under Octave with the optimiser instrumented (a scratch copy; Dynare's sources are untouched).

    python octave_record.py optimizers/fs2000_9 OUTDIR [--perturb SPEC]

Writes OUTDIR/log.bin (records: n, x[n], fval; a record with n=-1 marks the optimiser start), OUTDIR/log.bin.<tag>.state
(random state and the next draws at the start of the optimiser), OUTDIR/end.txt (the posterior mode, 17 digits) and OUTDIR/octave.log.

Instrumentation: ``dsge_likelihood.m`` is shadowed by octave/dsge_likelihood.m (logs, calls the untouched routine renamed
``dsge_likelihood_orig``); copies of ``cmaes.m`` / ``simulated_annealing.m`` get one extra line that dumps the generator state.
The scratch folder is the current directory of the run, so these shadow Dynare's files for that run only.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

SRC = Path(os.environ.get("DYNARE_SRC", "/home/claude/dl/src72"))
HERE = Path(__file__).resolve().parent

RUN_M = """warning('off', 'Octave:shadowed-function');
addpath('%(src)s/matlab');
addpath('%(src)s/tests/utils');
addpath('%(stubs)s');
for p__ = {'control','datatypes','io','optim','statistics'}, try, pkg('load', p__{1}); catch, end, end
more off
cd('%(cwd)s');
dynare('%(mod)s', 'console', 'nograph');
global oo_
fid = fopen('%(out)s/end.txt', 'w');
if isfield(oo_, 'osr')
    fprintf(fid, '%%.17g\\n', cell2mat(struct2cell(oo_.osr.optim_params)));
    fprintf(fid, 'objective %%.17g\\n', oo_.osr.objective_function);
else
    fprintf(fid, '%%.17g\\n', oo_.posterior.optimization.mode(:));
    fprintf(fid, 'log_density %%.17g\\n', oo_.posterior.optimization.log_density);
    if isfield(oo_.posterior.optimization, 'optimization_info') && isfield(oo_.posterior.optimization.optimization_info, 'funcCount')
        fprintf(fid, 'funcCount %%d\\n', oo_.posterior.optimization.optimization_info.funcCount);
    end
end
fclose(fid);
exit(0);
"""

def instrument(cwd, mod):
    """Write the shadowing files into ``cwd``; returns nothing."""
    m = SRC / "matlab"
    orig = (m / "estimation/dsge_likelihood.m").read_text()
    orig = re.sub(r"^function (\[.*?\]) = dsge_likelihood\(", r"function \1 = dsge_likelihood_orig(", orig, count=1, flags=re.M)
    assert "dsge_likelihood_orig(" in orig
    (cwd / "dsge_likelihood_orig.m").write_text(orig)
    shutil.copy(HERE / "octave/dsge_likelihood.m", cwd)
    shutil.copy(HERE / "octave/chk_dump_state.m", cwd)
    c = (m / "optimization/cmaes.m").read_text()
    assert c.count("cmaVersion = '3.60.beta';") == 1
    (cwd / "cmaes.m").write_text(c.replace("cmaVersion = '3.60.beta';", "chk_dump_state('cmaes'); cmaVersion = '3.60.beta';"))
    s = (m / "optimization/simulated_annealing.m").read_text()
    key = "f=feval(fcn,x,varargin{:});"
    assert s.count(key) == 1
    (cwd / "simulated_annealing.m").write_text(s.replace(key, "chk_dump_state('sa');\n" + key))
    sp = (m / "optimization/simpsa.m").read_text()
    key = "YBEST = CALCULATE_COST(FUN,PBEST,LB,UB,varargin{:});"
    assert sp.count(key) == 1
    (cwd / "simpsa.m").write_text(sp.replace(key, "chk_dump_state('simpsa');\n" + key))
    if "OSR" in str(cwd):                                   # osr: shadow osr.objective, and mark every start of an optimiser
        (cwd / "+osr").mkdir(exist_ok=True)
        o = (m / "+osr/objective.m").read_text()
        o = re.sub(r"^function (\[.*?\])\s*=\s*objective\(", r"function \1 = objective_orig(", o, count=1, flags=re.M)
        assert "objective_orig(" in o
        (cwd / "+osr/objective_orig.m").write_text(o)
        shutil.copy(HERE / "octave/+osr/objective.m", cwd / "+osr/objective.m")
        d = (m / "optimization/dynare_minimize_objective.m").read_text()
        key = "switch minimizer_algorithm"
        assert d.count(key) == 1
        (cwd / "dynare_minimize_objective.m").write_text(d.replace(key, "chk_dump_state('opt');\n" + key))

def _fminunc_trace(cwd):
    """CHK_FMINUNC_TRACE=1: a copy of Octave's fminunc that writes its internal state each iteration (any test)."""
    if os.environ.get("CHK_FMINUNC_TRACE"):             # a copy of Octave's fminunc that writes its internal state each iteration
        f = Path("/usr/share/octave/8.4.0/m/optimization/fminunc.m").read_text()
        k2 = "      s = - __doglegm__ (hesr, grad, dg, delta);"
        assert f.count(k2) == 1
        f = f.replace(k2, k2 + "\n      fid_ = fopen([getenv('CHK_LOG') '.fminunc'], 'a'); fprintf(fid_, '%d | %.17g | %.17g ' , niter, delta, norm(grad)); fprintf(fid_, '| %.17g ', hesr(:)); fprintf(fid_, '| %.17g ', grad); fprintf(fid_, '| %.17g ', s); fprintf(fid_, '\\n'); fclose(fid_);")
        (cwd / "fminunc.m").write_text(f)
        (cwd / "private").mkdir(exist_ok=True)
        shutil.copy("/usr/share/octave/8.4.0/m/optimization/private/__fdjac__.m", cwd / "private/__fdjac__.m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test"); ap.add_argument("out")
    ap.add_argument("--noise", default="", help="relative amplitude of pseudo-random noise added to the objective")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--shadow", action="append", default=[], help="extra .m file copied next to the .mod file (shadows Dynare's routine of the same name)")
    ap.add_argument("--eval-points", default="", help="binary file of points to evaluate (see octave/dsge_likelihood.m), evaluated with the arguments of the first optimiser call; the run then stops")
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="chk_", dir="/var/tmp"))
    sub = Path(a.test).parent
    cwd = scratch / "tests" / sub
    cwd.mkdir(parents=True)
    for d in {sub, Path("fs2000")}:                 # the folder and the data folder some files read (../fs2000)
        (scratch / "tests" / d).mkdir(parents=True, exist_ok=True)
        for f in (SRC / "tests" / d).iterdir():
            if f.is_file():
                shutil.copy(f, scratch / "tests" / d / f.name)
    par = scratch / "tests" / sub.parent               # data files of the parent folder (datafile='../fsdat_simul')
    for f in (SRC / "tests" / sub.parent).iterdir() if str(sub.parent) != "." else []:
        if f.is_file() and f.suffix in (".m", ".mat", ".csv", ".xls", ".xlsx", ".inc"):
            shutil.copy(f, par / f.name)
    mod = Path(a.test).name
    instrument(cwd, mod)
    _fminunc_trace(cwd)
    for sh in a.shadow:
        shutil.copy(sh, cwd)
    log = out / "log.bin"
    log.unlink(missing_ok=True)
    sys.path.insert(0, str(HERE.parent))
    import accept_octave as ao                     # the graphics stubs of the acceptance runs
    stubs = scratch / "stubs"; stubs.mkdir()
    (stubs / "get.m").write_text("function varargout = get(varargin)\n  v = 1;\n  if nargin > 1 && ischar(varargin{2})\n"
                                 "    if strcmpi(varargin{2}, 'screensize'), v = [1 1 1920 1080];\n"
                                 "    elseif strcmpi(varargin{2}, 'color'), v = {[0 0 0], [1 0 0]};\n    end\n  end\n  varargout{1} = v;\nend\n")
    for f in ao.STUBS:
        (stubs / f"{f}.m").write_text(f"function varargout = {f}(varargin)\n  varargout = cell(1, nargout);\n  if nargout > 0, varargout{{1}} = 1; end\nend\n")
    script = scratch / "run.m"
    script.write_text(RUN_M % dict(src=SRC, stubs=stubs, cwd=cwd, mod=mod, out=out))
    env = {**os.environ, "GLIBC_TUNABLES": "glibc.rtld.execstack=2", "source_root": str(SRC), "CHK_LOG": str(log), "CHK_NOISE": a.noise, "CHK_SEED": a.seed, "CHK_EVAL": a.eval_points}
    r = subprocess.run(["octave", "--no-gui", "--no-init-file", "--quiet", str(script)], capture_output=True, text=True, cwd=str(cwd), env=env)
    (out / "octave.log").write_text(r.stdout + "\n--STDERR--\n" + r.stderr)
    shutil.rmtree(scratch, ignore_errors=True)
    print("done", out, r.returncode)

main()
