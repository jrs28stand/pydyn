# usage (in an empty directory): D=/path/to/dynare-4.5.4 bash build.sh    -> k_order_perturbation.mex; put it on the Octave path
: "${D:?set D to the Dynare 4.5.4 source directory}"; P=$D/dynare++; S=$D/mex/sources
INC="-I$P/src -I$P/kord -I$P/tl/cc -I$P/utils/cc -I$P/sylv/cc -I$P/integ/cc -I$S -I$S/k_order_perturbation -I."
FLAGS="-O1 -std=gnu++11 -w -fPIC -pthread -DOCTAVE_MEX_FILE -DMATLAB_MEX_FILE_ -DMEXEXT=\".mex\" -DHAVE_PTHREAD=1 -DUSE_PTHREAD=1 $(mkoctfile -p INCFLAGS)"
for f in $P/kord/{approximation,decision_rule,dynamic_model,faa_di_bruno,first_order,global_check,journal,korder,korder_stoch,normal_conjugate,random}.cpp $P/tl/cc/*.cpp $P/sylv/cc/*.cpp $P/integ/cc/*.cpp $S/k_order_perturbation/*.cc; do
  o=$(basename $f).o; [ -f $o ] || nice g++ $FLAGS $INC -c $f -o $o 2>>err.log || echo "FAIL $f (dynamic_dll.cc is expected to fail: only use_dll models need it)"
done
nice mkoctfile --mex -o k_order_perturbation.mex *.o -lpthread -lmatio $(mkoctfile -p LAPACK_LIBS) $(mkoctfile -p BLAS_LIBS) $(mkoctfile -p FLIBS) 2>>err.log && echo LINKED
