#!/bin/bash
unset OPENBLAS_CORETYPE OPENBLAS_L2_SIZE; export PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1 DYNARE_PREPROCESSOR=/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor
cd /home/claude/audit/cases/deterministic; shopt -s nullglob; a=(); for x in "$@"; do case "$x" in *.mod) a+=($x);; *) a+=("$x");; esac; done; exec python3 trio_det.py "${a[@]}" --tree /home/claude/wt/deterministic
