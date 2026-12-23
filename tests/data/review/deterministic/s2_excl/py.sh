#!/bin/bash
unset OPENBLAS_CORETYPE OPENBLAS_L2_SIZE; export PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1 DYNARE_PREPROCESSOR=/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor PYDYN_KORDER_LIB=/home/claude/pydyn/korder/libpydyn_korder.so
cd /home/claude/wt/deterministic; exec timeout 580 python3 -m pytest -q -p no:cacheprovider "$@"
