#!/bin/sh
# Build Dynare's k-order perturbation library as a standalone shared library (no MATLAB/Octave).
# Usage: korder/build.sh /path/to/dynare-7.2   (needs g++ >= 13, gfortran >= 13, BLAS and LAPACK)
#
# The library holds, from Dynare 7.2's sources (two changes, neither of the algorithms: the order of the jobs in thread_pool.cc and the
# freeing of memory in the Fortran files, both explained where they are made below):
#  - the C++ k-order library (mex/sources/libkorder) behind korder_capi.cc (k_order_perturbation's gateway) and the
#    welfare classes of mex/sources/k_order_welfare (k_order_welfare's gateway is korder_capi.cc too; objective_m.cc
#    is replaced by objective_precomputed.cc);
#  - the Fortran simulation library (mex/sources/libkordersim) and the Fortran MEX files k_order_simul, k_order_mean,
#    folded_to_unfolded_dr, local_state_space_iteration_k and local_state_space_iteration_3, compiled with Dynare's
#    own flags (meson: -std=f2018 -O3) and their entry point renamed from mexFunction to pydyn_mex_<name>; mex_capi.cc
#    provides the part of the MEX API they use.
#  - Dynare's bytecode MEX file (mex/sources/bytecode: Interpreter, Evaluate, Mem_Mngr, BasicSymbolTable, bytecode.cc), unchanged,
#    with its entry point renamed mexFunction -> pydyn_mex_bytecode (-D), compiled with Dynare's flags (-std=gnu++20 -O3) against
#    bytecode_stub/mex.h (the MEX API as mex_capi.cc implements it) and linked with SuiteSparse's UMFPACK, as Octave's build does.
#    It is skipped, with a message, when umfpack.h is not installed: the library then works as before and pydyn refuses the
#    bytecode option.
# BLAS and LAPACK are called through a table (blas_switch.c), so that pydyn's default mode can use scipy's OpenBLAS while Octave mode keeps the
# reference library linked here; new[] and delete[] go to small_alloc.cc.  -O3 as in Dynare's own build, without fused multiply-adds: the bits
# are those of an -O2 build with malloc.
# Everything is written under this directory (obj/, libpydyn_korder.so).
set -e
DYNARE=${1:?path to the Dynare 7.2 source tree}
HERE=$(cd "$(dirname "$0")" && pwd)
S=$DYNARE/mex/sources; L=$S/libkorder; W=$S/k_order_welfare
FLAGS="-std=gnu++20 -O3 -ffp-contract=off -fPIC -fopenmp -DOCTAVE_MEX_FILE -DPACKAGE_VERSION=\"7.2\" -I$HERE/stub -I$S -I$L -I$L/kord -I$L/sylv -I$L/tl -I$L/utils -I$W"
FFLAGS="-std=f2018 -O3 -fPIC -fexceptions -DOCTAVE_MEX_FILE -DMX_HAS_INTERLEAVED_COMPLEX=1 -DSIZEOF_PTHREAD_T=8"
OBJ="$HERE/obj"
mkdir -p "$OBJ/fortran"
# Dynare's thread pool keeps the jobs of a group in a map ordered by their addresses: the partial sums are then added in another order in
# every run, even with one thread, and the last digits of the results change.  Here the jobs run in the order they were made.
sed -e 's/std::map<job\*, status> job_group_status;/std::vector<std::pair<job*, status>> job_group_status;/' \
    -e 's/job_group_status\.try_emplace(/job_group_status.emplace_back(/' "$L/utils/thread_pool.cc" > "$OBJ/thread_pool.cc"
if [ "$(grep -c 'std::vector<std::pair<job\*, status>> job_group_status;\|job_group_status\.emplace_back(' "$OBJ/thread_pool.cc")" != 2 ]; then
  echo "thread_pool.cc is not the one of Dynare 7.2: the job order was not changed" >&2; exit 1
fi
ls $L/kord/*.cc $L/sylv/*.cc $L/tl/*.cc $(ls $L/utils/*.cc | grep -v /thread_pool.cc) "$OBJ/thread_pool.cc" $L/k_ord_dynare.cc $S/kronecker/sparse_hessian_times_B_kronecker_C.cc \
   $W/approximation_welfare.cc $W/k_ord_objective.cc \
   "$HERE/korder_capi.cc" "$HERE/objective_precomputed.cc" "$HERE/mex_capi.cc" \
  | xargs -P "$(nproc)" -I{} sh -c "g++ $FLAGS -c {} -o $OBJ/\$(basename {} .cc).o"
# Fortran: modules first, in dependency order (one directory for the .mod files)
F="$OBJ/fortran"
# Dynare's five Fortran MEX files put their tensors in pointers and never free them: every call loses their memory.  In the copies compiled
# here each routine frees, just before it returns, what it has allocated itself (never what points to an array of the caller).
# gfortran 13 loses two more small pieces: the results of index(...) in an array constructor ([index(n,1)]), written out here with the same
# integers, and the allocatable components of a pointer array when the array is deallocated, freed one by one in local_state_space_iteration_3.
#   edit FILE LINE before|instead STATEMENTS: puts STATEMENTS before, or in place of, LINE, which must be in FILE exactly once
edit() {
  if [ "$(grep -c -x -F "$2" "$1")" != 1 ]; then
    echo "$1 is not the one of Dynare 7.2 (line '$2'): its memory leak was not mended" >&2; exit 1
  fi
  awk -v at="$2" -v how="$3" -v new="$4" '$0 == at { print "! pydyn: memory leak"; print new; if (how == "instead") next } { print }' \
    "$1" > "$1.new"
  mv "$1.new" "$1"
}
cp "$S/libkordersim/partitions.f08" "$F/partitions.f08"
edit "$F/partitions.f08" "      parts(1,1)%partition = [index(1,1)]" instead "      allocate(parts(1,1)%partition(1))
      parts(1,1)%partition(1)%coor = [1]"
edit "$F/partitions.f08" "         parts(n,n)%partition = [index(n,1)]" instead "         allocate(parts(n,n)%partition(1))
         allocate(parts(n,n)%partition(1)%coor(n))
         parts(n,n)%partition(1)%coor = 1"
edit "$F/partitions.f08" "         parts(1,n)%partition = [index(1,n)]" instead "         allocate(parts(1,n)%partition(1))
         parts(1,n)%partition(1)%coor = [n]"
cp "$S/libkordersim/simulation.f08" "$F/simulation.f08"
edit "$F/simulation.f08" "   end subroutine simulate_pruning" before "      do l=1,order
         deallocate(psim(l)%m)
      end do"
edit "$F/simulation.f08" "   end subroutine simulate" before "      do d=0,order
         deallocate(h(d)%m)
         if (d > 1) deallocate(ug(d)%m)
      end do"
for f in $S/matlab_mex.F08 $S/blas.F08 $S/pthread.F08 $S/libkordersim/pascal.f08 $S/libkordersim/sort.f08 \
         "$F/partitions.f08" $S/libkordersim/tensors.f08 $S/libkordersim/struct.f08 \
         "$F/simulation.f08"; do
  gfortran $FFLAGS -J"$F" -I"$F" -c "$f" -o "$F/$(basename "$f").o"
done
for m in k_order_simul/mexFunction.f08:k_order_simul k_order_mean/mexFunction.f08:k_order_mean \
         folded_to_unfolded_dr/mexFunction.f08:folded_to_unfolded_dr \
         local_state_space_iterations/local_state_space_iteration_k.f08:local_state_space_iteration_k \
         local_state_space_iterations/local_state_space_iteration_3.f08:local_state_space_iteration_3; do
  src=${m%%:*}; name=${m##*:}
  sed "s/name='mexFunction'/name='pydyn_mex_$name'/" "$S/$src" > "$F/$name.f08"
  END="end subroutine mexFunction"
  case $name in
    k_order_mean) edit "$F/$name.f08" "$END" before "   do i=0,order
      deallocate(fdr(i)%m, udr(i)%m, h(i)%m)
   end do" ;;
    folded_to_unfolded_dr) edit "$F/$name.f08" "$END" before "   do d=0,order
      deallocate(fdr(d)%m)
   end do" ;;
    local_state_space_iteration_k)
      edit "$F/$name.f08" "   end subroutine thread_eval" before "      do i=0,thread_data%order
         deallocate(h(i)%m)
      end do"
      edit "$F/$name.f08" "$END" before "   do i=0,order
      deallocate(udr(i)%m)
   end do
   deallocate(thread_data%udr)" ;;
    local_state_space_iteration_3) edit "$F/$name.f08" "$END" before "   do i=1,size(td3%xx_idcs)
      deallocate(td3%xx_idcs(i)%coor)
   end do
   do i=1,size(td3%uu_idcs)
      deallocate(td3%uu_idcs(i)%coor)
   end do
   do i=1,size(td3%xxx_idcs)
      deallocate(td3%xxx_idcs(i)%coor)
   end do
   do i=1,size(td3%uuu_idcs)
      deallocate(td3%uuu_idcs(i)%coor)
   end do
   deallocate(td3%xx_idcs, td3%uu_idcs, td3%xxx_idcs, td3%uuu_idcs, &
             &td3%ghx, td3%ghu, td3%ghuu, td3%ghxu, td3%ghxx, td3%ghxxx, td3%ghuuu, &
             &td3%ghxxu, td3%ghxuu, td3%ghxss, td3%ghuss)" ;;
  esac
  gfortran $FFLAGS -J"$F" -I"$F" -c "$F/$name.f08" -o "$F/$name.o"
done
UMF=""
for inc in /usr/include/suitesparse /usr/include /usr/local/include/suitesparse /usr/local/include; do
  if [ -f "$inc/umfpack.h" ]; then UMF=$inc; break; fi
done
BCLIBS=""
if [ -n "$UMF" ] && [ -f "$DYNARE/preprocessor/src/Bytecode.hh" ]; then
  mkdir -p "$OBJ/bytecode"
  BFLAGS="-std=gnu++20 -O3 -fPIC -DOCTAVE_MEX_FILE -DPACKAGE_VERSION=\"7.2\" -DMX_HAS_INTERLEAVED_COMPLEX=1 -DmexFunction=pydyn_mex_bytecode -I$HERE/bytecode_stub -I$S -I$DYNARE/preprocessor/src -I$UMF"
  ls $S/bytecode/*.cc | xargs -P "$(nproc)" -I{} sh -c "g++ $BFLAGS -c {} -o $OBJ/bytecode/\$(basename {} .cc).o"
  BCLIBS="$OBJ/bytecode/*.o -lumfpack"
else
  echo "umfpack.h (SuiteSparse) or the preprocessor sources not found: building without the bytecode MEX file"
  rm -rf "$OBJ/bytecode"
fi
# The library's calls of BLAS and LAPACK go through the table of blas_switch.c, its new[] and delete[] to small_alloc.cc.  Only names change;
# the bytecode MEX file keeps its own.
RENAME="$OBJ/rename"
sed -n 's/.*X(\(d[a-z]*\)).*/&/p' "$HERE/blas_switch.c" | grep -o 'X(d[a-z]*)' | sed 's/X(\(.*\))/\1_ pydyn_blas_\1/' > "$RENAME"
printf '%s\n' "_Znam pydyn_new_array" "_ZdaPv pydyn_delete_array" "_ZdaPvm pydyn_delete_array_sized" >> "$RENAME"
for f in "$OBJ"/*.o "$F"/*.o; do objcopy --redefine-syms="$RENAME" "$f"; done
mkdir -p "$OBJ/own"
gcc -O2 -fPIC -c "$HERE/blas_switch.c" -o "$OBJ/own/blas_switch.o"
g++ -std=gnu++20 -O2 -fPIC -c "$HERE/small_alloc.cc" -o "$OBJ/own/small_alloc.o"
g++ -shared -fopenmp -Wl,-Bsymbolic-functions "$OBJ"/*.o "$F"/*.o "$OBJ"/own/*.o $BCLIBS -o "$HERE/libpydyn_korder.so" -lgfortran -llapack -lblas -lpthread
echo "built $HERE/libpydyn_korder.so"
# A copy in the user's folder, where an installed pydyn (pip install .) looks: $PYDYN_LIB_DIR, else $XDG_DATA_HOME/pydyn,
# else ~/.local/share/pydyn (pydyn.korder.user_lib_dir).  Copied under another name and renamed: a running pydyn keeps its own.
USERLIB=${PYDYN_LIB_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/pydyn}
mkdir -p "$USERLIB"
cp "$HERE/libpydyn_korder.so" "$USERLIB/libpydyn_korder.so.$$"
mv "$USERLIB/libpydyn_korder.so.$$" "$USERLIB/libpydyn_korder.so"
echo "copied to $USERLIB/libpydyn_korder.so (where an installed pydyn finds it)"
