"""Run the test suite in parallel and keep its results: ``python tools/ci/run_tests.py FOLDER``.

If ``tools/ci/only.txt`` exists, only the test files named in it run (one per line).  The exit code is that of pytest.
"""
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
only = Path(__file__).with_name("only.txt")
files = [w for w in only.read_text().split() if not w.startswith("#")] if only.exists() else ["tests"]
cmd = [sys.executable, "-m", "pytest", "-q", *files, "-n", "auto", "--dist", "loadfile", "--timeout", "900", "--tb", "short",
       "-p", "no:cacheprovider", "-rfE", "--maxfail", "1500", "--durations", "25", f"--junitxml={out / 'junit.xml'}"]
with open(out / "pytest.txt", "w", encoding="utf-8") as f:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        f.write(line)
        f.flush()
        if len(line) < 400:
            sys.stdout.write(line)
sys.exit(p.wait())
