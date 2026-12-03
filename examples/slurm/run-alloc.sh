#!/bin/bash
# Submit from examples/slurm on a shared filesystem. The controller stays on
# the submission host; all molecular workers execute inside Slurm job steps.
set -eu
export PYTHONPATH="$(cd ../../src && pwd)${PYTHONPATH:+:${PYTHONPATH}}"
run=$(mktemp -d "$PWD/run-alloc-XXXXXXXX")
cp input h2-*.xyz "$run/"
cd "$run"
printf 'Cube output in %s\n' "$run"
exec salloc --job-name=cube-multinode --partition=gpu --nodes=2 \
    --ntasks-per-node=2 --gpus-per-node=2 --cpus-per-task=1 --mem=4G --time=00:10:00 \
    "${CUBE_PYTHON:-python3}" -m cube.workflow input
