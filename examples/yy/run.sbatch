#!/bin/bash
#SBATCH --job-name=cube-yy
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:5090:2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=cube-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${CUBE_PREFIX:-$HOME/opt/cube-0.1}/env.sh"
command -v cube
cube input --check
srun --ntasks=1 cube input
