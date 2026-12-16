#!/bin/bash
#SBATCH --partition=compute-group
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=soy-colcam
set -euo pipefail
unset PYTHONHOME PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
out=$1
i=$SLURM_ARRAY_TASK_ID
run="$out/$i"
code="$out/code"
py="$HOME/venvs/nerfstudio_new/bin/python"
nerf="$HOME/venvs/camera_export/bin/python"
"$py" "$code/scene.py" prepare "$i" "$run"
start=$(date +%s.%N)
"$HOME/venvs/tomato_colmap/bin/python" -u "$code/colmap_baseline.py" "$run" "$run/geometry"
end=$(date +%s.%N)
awk -v start="$start" -v end="$end" 'BEGIN {printf "%.4f\n",end-start}' > "$run/camera_seconds.txt"
"$nerf" "$code/scene.py" finish "$i" "$run"
touch "$run/camera_ok"
