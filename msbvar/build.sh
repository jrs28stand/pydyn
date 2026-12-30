#!/bin/sh
# Build Dynare's Markov-switching SBVAR programs (no MATLAB, no Octave): needed only for the ms_* commands of pydyn.
# Usage: msbvar/build.sh /path/to/dynare-7.2
#
# Needs gcc and g++ (C++20), BLAS and LAPACK (-lblas -llapack) and the Boost headers (boost/math; Debian and Ubuntu: libboost-dev).
# Dynare 7.2 no longer uses the GSL here: the random numbers come from the C++ standard library (std::mt19937) and the chi-square
# distribution from Boost.
#
# The sources are Dynare 7.2's own, unchanged but for the memory error explained at "edit" below: contrib/ms-sbvar (Daniel Waggoner and Tao Zha, dw_csminwel.c also Christopher Sims and
# Iskander Karibzhanov; GPL-3.0-or-later), with Dynare's flags (meson.build: -O3 -DSTRUCTURED_COLUMN_MAJOR).  Two files stand in for the MEX
# gateway: stub/modify_for_mex.h and host.cc.  Two executables are written to this directory, which pydyn runs as separate processes:
#   ms_sbvar_create_init_file   <matlab file> <specification file> <file tag>
#   ms_sbvar_command_line       the options documented in dw_sbvar_command_line.c and in the sbvar_*.c files
set -e
DYNARE=${1:?usage: msbvar/build.sh /path/to/dynare-7.2}
HERE=$(cd "$(dirname "$0")" && pwd)
C="$DYNARE/contrib/ms-sbvar"; U="$C/utilities_dw"; W="$C/switch_dw/switching"; V="$C/switch_dw/state_space/sbvar"
[ -f "$V/dw_sbvar_command_line.c" ] || { echo "$DYNARE holds no contrib/ms-sbvar: is it the Dynare 7.2 source tree?" >&2; exit 1; }
CC=${CC:-gcc}; CXX=${CXX:-g++}; LIBS=${PYDYN_BLAS_LIBS:--llapack -lblas}
if ! echo '#include <boost/math/distributions/chi_squared.hpp>' | $CXX -std=gnu++20 $CPPFLAGS -E -x c++ - > /dev/null 2>&1; then
  echo "the Boost headers (boost/math/distributions/chi_squared.hpp) were not found: install libboost-dev or boost-devel, or set CPPFLAGS=-I..." >&2
  exit 1
fi
OBJ="$HERE/obj"; rm -rf "$OBJ"; mkdir -p "$OBJ"
INC="-I$HERE/stub -I$DYNARE/mex/sources -I$U/include -I$W -I$V"
FLAGS="$CPPFLAGS -O3 -DOCTAVE_MEX_FILE -DSTRUCTURED_COLUMN_MAJOR -w $INC"
COMMON="$U/arrays/dw_array.c $U/arrays/dw_matrix_array.c $U/ascii/dw_ascii.c $U/ascii/dw_parse_cmd.c $U/elliptical/dw_elliptical.c
 $U/error/dw_error.c $U/histogram/dw_histogram.c $U/math/dw_math.c $U/matrix/dw_matrix.c $U/matrix/bmatrix.c $U/sort/dw_matrix_sort.c
 $U/stat/dw_matrix_rand.c $W/dw_switch.c $W/dw_switchio.c $W/dw_dirichlet_restrictions.c $W/dw_metropolis_theta.c $V/VARbase.c $V/VARio.c"
INIT="$V/create_init_file.c $V/VARio_matlab.c"
LINE="$W/dw_switch_opt.c $W/dw_mdd_switch.c $V/dw_sbvar_command_line.c $V/sbvar_estimate.c $V/sbvar_simulate.c $V/sbvar_probabilities.c
 $V/sbvar_mdd.c $V/sbvar_forecast.c $V/sbvar_variance_decomposition.c $V/sbvar_impulse_responses.c $V/dw_csminwel.c"
objects() { for f in "$@"; do printf '%s ' "$OBJ/$(basename "$f").o"; done; }
# Filtered probabilities have nobs+1 entries and Dynare's vector has nobs: the last one is written past its end, which stops Octave with a
# segmentation fault for every other sample length.  The copy compiled here makes room for it; no number changes.
edit() { # FILE OLD NEW: a copy of FILE in obj/ with OLD, which must be there exactly once, replaced
  F="$OBJ/$(basename "$1")"
  if [ "$(grep -c -F "$2" "$1")" != 1 ]; then echo "$1 is not the one of Dynare 7.2 ('$2'): its memory error was not mended" >&2; exit 1; fi
  awk -v old="$2" -v new="$3" '{ i = index($0, old); if (i) $0 = substr($0, 1, i - 1) new substr($0, i + length(old)); print }' "$1" > "$F"
}
edit "$V/sbvar_probabilities.c" "probabilities[s]=CreateVector(model->nobs);" "probabilities[s]=CreateVector(model->nobs+1);"
LINE="$(printf '%s ' $LINE | sed "s#$V/sbvar_probabilities.c#$OBJ/sbvar_probabilities.c#")"
for f in $COMMON $INIT $LINE; do $CC -std=gnu17 $FLAGS -c "$f" -o "$OBJ/$(basename "$f").o"; done
$CXX -std=gnu++20 $FLAGS -c "$U/stat/dw_rand.cc" -o "$OBJ/dw_rand.cc.o"
$CXX -std=gnu++20 $FLAGS -c "$HERE/host.cc" -o "$OBJ/host.cc.o"
$CXX $(objects $COMMON $INIT) "$OBJ/dw_rand.cc.o" "$OBJ/host.cc.o" $LIBS -lm -o "$HERE/ms_sbvar_create_init_file"
$CXX $(objects $COMMON $LINE) "$OBJ/dw_rand.cc.o" "$OBJ/host.cc.o" $LIBS -lm -o "$HERE/ms_sbvar_command_line"
echo "built $HERE/ms_sbvar_create_init_file and $HERE/ms_sbvar_command_line"
# A copy in the user's folder, where an installed pydyn (pip install .) looks: $PYDYN_LIB_DIR, else $XDG_DATA_HOME/pydyn,
# else ~/.local/share/pydyn (pydyn.korder.user_lib_dir).  Copied under another name and renamed: a running pydyn keeps its own.
USERLIB=${PYDYN_LIB_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/pydyn}
mkdir -p "$USERLIB/msbvar"
for p in ms_sbvar_create_init_file ms_sbvar_command_line; do
  cp "$HERE/$p" "$USERLIB/msbvar/$p.$$"
  mv "$USERLIB/msbvar/$p.$$" "$USERLIB/msbvar/$p"
done
echo "copied to $USERLIB/msbvar (where an installed pydyn finds them)"
