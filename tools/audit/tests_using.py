"""Methods audit helper: Dynare 7.2 test files whose .mod/.inc text matches a regex, with their verdict in a sweep.

Usage: python tools/audit/tests_using.py REGEX [REGEX ...]   (env SWEEP, default /home/claude/sweep_wb; DYNARE_TESTS, default
/home/claude/dl/src72/tests)"""
import json, os, re, sys
from pathlib import Path

tests = Path(os.environ.get("DYNARE_TESTS", "/home/claude/dl/src72/tests"))
sweep = Path(os.environ.get("SWEEP", "/home/claude/sweep_wb"))
verd = {v["file"]: v["verdict"] for v in json.load(open(sweep / "_verdicts.json"))}
files = [p for p in tests.rglob("*") if p.suffix in (".mod", ".inc") and p.is_file()]
for rx in sys.argv[1:]:
    r = re.compile(rx)
    hits = []
    for p in files:
        try:
            txt = p.read_text(errors="ignore")
        except OSError:
            continue
        txt = re.sub(r"//[^\n]*|/\*.*?\*/", "", txt, flags=re.S)
        if r.search(txt):
            key = str(p.relative_to(tests).with_suffix(""))
            hits.append(f"{key}={verd.get(key, '-')}")
    print(f"{rx}: {len(hits)}: " + ", ".join(sorted(hits)[:40]) + (" ..." if len(hits) > 40 else ""))
