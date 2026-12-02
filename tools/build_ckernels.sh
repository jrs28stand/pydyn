#!/bin/sh
# Build pydyn's optional compiled kernels (pydyn/_ckernels/*.c) into the per-user cache
# ($PYDYN_CACHE, default ~/.cache/pydyn). pydyn also builds them on first use when a C compiler
# is found; without one it uses the slower pure-Python code.
set -e
cd "$(dirname "$0")/.."
python3 -c "from pydyn import _ckernel; print('built', _ckernel.build(quiet=False))"
