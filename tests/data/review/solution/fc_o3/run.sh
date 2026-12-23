unset OPENBLAS_CORETYPE OPENBLAS_L2_SIZE; export PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1 DYNARE_PREPROCESSOR=/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor
cd /home/claude/wt/solution && python3 -c "import pydyn.results" || exit 1
cd /home/claude/audit/cases/solution; python3 /home/claude/tools_local/trio.py "$@" --tree /home/claude/wt/solution 2>&1 | cut -c1-260 | grep -v "horizon of simulation is shorter\|using order = 1 because"
