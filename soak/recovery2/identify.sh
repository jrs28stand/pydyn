#!/bin/bash
# identification runs, one process
cd "$(dirname "$0")" || exit 1
for n in borrow nkbase sw; do python -u identify.py $n enkf 12; done
python -u identify.py borrow enkf 4 0.01
python -u identify.py nkbase enkf 4 0.01
python -u identify.py sw enkf 4 0.01
