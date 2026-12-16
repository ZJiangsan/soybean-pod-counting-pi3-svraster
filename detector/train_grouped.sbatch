#!/usr/bin/env bash
#SBATCH --job-name=soybean-grouped
#SBATCH --partition=compute-group
#SBATCH --array=0-1%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
root=$1
python_bin=$2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$root/code"
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
    args=(--holdout 8.18-2 --epochs 160 --min-epochs 100 --patience 20 --out "$root/holdout")
else
    args=(--epochs 100 --min-epochs 100 --out "$root/allseven")
fi
"$python_bin" -u train_soybean_seven.py --data "$root/inputs" --scale 1.0 --skip-teacher --no-video "${args[@]}"
