#!/bin/bash
#SBATCH --partition=compute-group
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --job-name=soy-full095
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
out=$1
code="$out/code"
i=$SLURM_ARRAY_TASK_ID
run="$out/$i"
geom="$run/geometry"
py="$HOME/venvs/nerfstudio_new/bin/python"
nerf="$HOME/venvs/camera_export/bin/python"
svr="$HOME/soybean_svraster_trial/env_svraster_py310_cu124/bin/python"
repo="$HOME/soybean_svraster_trial/vendor/svraster"
"$py" "$code/scene.py" prepare "$i" "$run"
name=$(sed -n "$((i+1))p" "$code/names.txt")
mkdir "$geom"
"$py" -u "$code/pi3_frontend_seg7.py" --data "$run/frames" --out "$run/processed" \
    --pi3_root "$HOME/Pi3" --ckpt "$HOME/Pi3/model.safetensors" --pixel_limit 255000 --max_frames 120 --no_seed_cloud
"$py" "$code/scene.py" assign "$i" "$run"
"$nerf" "$code/export_pi3.py" "$run/processed" "$run/initial/data"
"$py" -u "$code/refine.py" "$run/initial/data" "$geom"
"$nerf" "$code/scene.py" finish "$i" "$run"
cd "$repo"
"$svr" -u train.py --source_path "$geom/data" --model_path "$geom/model" \
    --n_iter 20000 --bound_mode camera_median --bound_scale .95 --res_downscale 2 \
    --eval --save_optimizer --checkpoint_iterations 20000
"$svr" -u extract_mesh.py "$geom/model" --iteration 20000 --progressive --init_lv 8 \
    --final_lv 10 --bbox_scale .95 --bandwidth_vox 5 --crop_border .01 \
    --alpha_thres .9 --save_gpu --mesh_fname surface
test -s "$geom/model/mesh/iter020000/surface.ply"
"$svr" -u "$code/soybean_overnight/svraster/render_geometry.py" --run "$geom" --repo "$repo"
touch "$run/rendered_ok"
