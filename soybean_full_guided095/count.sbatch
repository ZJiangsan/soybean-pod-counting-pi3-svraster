#!/bin/bash
#SBATCH --partition=compute-group
#SBATCH --job-name=soy-full-count
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$1
i=$SLURM_ARRAY_TASK_ID
run="$out/$i"
code="$out/code"
name=$(sed -n "$((i+1))p" "$code/names.txt")
geom="$run/geometry"
test -f "$run/rendered_ok"
pipeline="$code/soybean_overnight/svraster"
nerf="$HOME/venvs/camera_export/bin/python"
py="$HOME/venvs/nerfstudio_new/bin/python"
svr="$HOME/soybean_svraster_trial/env_svraster_py310_cu124/bin/python"
mkdir -p "$run/raw" "$run/clean/"{surfaces,rgb_point_clouds}
mesh="$run/raw/${name}__surface.ply"
rgb="$run/raw/${name}__rgb_dense.ply"
ln -s "$geom/model/mesh/iter020000/surface.ply" "$mesh"
"$nerf" -u "$code/export_dense_rgb.py" "$run" "$pipeline" "$rgb" --views 3 --radius .95
"$nerf" -u "$code/clean.py" "$mesh" "$rgb" "$run/seed.ply" "$run/clean" | tail -1 > "$run/mesh.json"
work="$run/counting"
mkdir -p "$work/model/mesh/iter020000"
ln -s "$run/clean/surfaces/${name}__surface.ply" "$work/model/mesh/iter020000/surface.ply"
for item in camera_manifest.json settings.json rendered; do
    ln -s "$geom/$item" "$work/$item"
done
ln -s "$run/masks" "$work/masks"
"$svr" -u "$pipeline/lift_surface.py" --run "$work"
"$svr" -u "$pipeline/alpha.py" --geometry "$work" --out "$work/alphas" --values 1.0
"$py" -u "$code/scene.py" count "$i" "$run"
