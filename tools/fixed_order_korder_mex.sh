#!/bin/sh
# Build Dynare's k_order_perturbation MEX file with the jobs of its thread pool run in the order they were made (the change that
# korder/build.sh makes for pydyn's library).  Stock Dynare 7.2 keeps them in a map ordered by their addresses, so that the last digits of
# a solution change from run to run even with one thread.  Used for the references of tests whose result depends on those digits
# (tools/accept_octave.py, PYDYN_ACCEPT_MEX_DIR; docs/REPLAY.md).
# Usage: tools/fixed_order_korder_mex.sh /path/to/dynare-7.2 (built in build-octave)  OUTDIR
set -e
D=${1:?Dynare source tree}
OUT=$(mkdir -p "${2:?output folder}" && cd "$2" && pwd)
sed -e 's/std::map<job\*, status> job_group_status;/std::vector<std::pair<job*, status>> job_group_status;/' \
    -e 's/job_group_status\.try_emplace(/job_group_status.emplace_back(/' "$D/mex/sources/libkorder/utils/thread_pool.cc" > "$OUT/thread_pool.cc"
[ "$(grep -c 'std::vector<std::pair<job\*, status>> job_group_status;\|job_group_status\.emplace_back(' "$OUT/thread_pool.cc")" = 2 ] \
  || { echo "thread_pool.cc is not the one of Dynare 7.2" >&2; exit 1; }
cd "$D/build-octave"
OCT=$(mkoctfile -p OCTINCLUDEDIR)
g++ -I../mex/sources -I../mex/sources/libkorder/utils -I"$OCT/.." -I"$OCT" -std=gnu++20 -O3 '-DPACKAGE_VERSION="7.2"' -fPIC \
    -DOCTAVE_MEX_FILE -DMX_HAS_INTERLEAVED_COMPLEX=1 -c "$OUT/thread_pool.cc" -o "$OUT/thread_pool.o"
P=k_order_perturbation.mex.p
g++ -shared -fPIC -o "$OUT/k_order_perturbation.mex" $P/mex_sources_k_order_perturbation_k_order_perturbation.cc.o \
    $P/mex_sources_octave_interleaved.c.o "$OUT/thread_pool.o" -Wl,--as-needed -Wl,--allow-shlib-undefined -Wl,--start-group libkorder.a \
    -Wl,-Bsymbolic -L"$(mkoctfile -p OCTLIBDIR)" -lblas -llapack -Wl,--end-group
echo "built $OUT/k_order_perturbation.mex"
