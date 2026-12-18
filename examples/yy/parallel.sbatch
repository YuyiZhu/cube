#!/bin/bash
#SBATCH --job-name=cube-parallel
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --gres=gpu:5090:3
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=parallel-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${CUBE_PREFIX:-$HOME/opt/cube-0.1}/env.sh"
cube input --check
srun -n1 cube input
