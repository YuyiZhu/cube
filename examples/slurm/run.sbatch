#!/bin/bash
#SBATCH --job-name=cube-multinode
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -eu
cd "${SLURM_SUBMIT_DIR}"
# Submit from this example directory in a shared checkout.
export PYTHONPATH="$(cd ../../src && pwd)${PYTHONPATH:+:${PYTHONPATH}}"
run="run-${SLURM_JOB_ID}"
mkdir "$run"
cp input h2-*.xyz "$run/"
cd "$run"
"${CUBE_PYTHON:-python3}" -m cube.workflow input
