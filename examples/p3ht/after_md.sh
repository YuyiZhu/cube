#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
while ! grep -qx PACK_DONE md.log; do
    kill -0 "$(cat md.pid)" || exit 1
    sleep 4
done
cp examples/p3ht/input input
python examples/p3ht/transport.py kmc sweep
python -m cube input --check > check.json
echo TRANSPORT_DONE
