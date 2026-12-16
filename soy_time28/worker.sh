#!/bin/bash
#SBATCH --job-name=soy-time28
#SBATCH --partition=compute-group
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
exec "$HOME/venvs/nerfstudio_new/bin/python" -u "$1/code/run.py" "$1" "$SLURM_ARRAY_TASK_ID"
