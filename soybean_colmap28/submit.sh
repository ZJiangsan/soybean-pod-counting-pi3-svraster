#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mode=${1:-native}
[[ "$mode" == native || "$mode" == fixed ]] || exit 2
py="$HOME/venvs/nerfstudio_new/bin/python"
nerf="$HOME/venvs/camera_export/bin/python"
svr="$HOME/soybean_svraster_trial/env_svraster_py310_cu124/bin/python"
repo="$HOME/soybean_svraster_trial/vendor/svraster"
test "$(git -C "$repo" rev-parse HEAD)" = 3503131b5558f5e5eaaab01881129a5f3bd79ad3 || { echo "SVRaster revision mismatch"; exit 1; }
"$HOME/venvs/tomato_colmap/bin/python" -c 'import pycolmap as p,sys; print("PyCOLMAP",p.__version__); o=p.IncrementalPipelineOptions(num_threads=12); assert p.FeatureExtractionOptions and p.FeatureMatchingOptions; assert sys.argv[1]=="native" or (p.CameraMode.PER_IMAGE and hasattr(o,"ba_refine_focal_length"))' "$mode"
"$py" -c 'import strict, variants, report'
"$nerf" -c 'import open3d, scipy, scene, clean'
"$svr" -c 'import scipy, PIL, torch'
"$py" scene.py check
out=$(mktemp -d "$HOME/FieldSoybeanVideoRuns/soy_col28_${mode}_XXXXXXXX")
mkdir "$out/code"
cp -r *.py *.sh names.txt references.csv cases.json soybean_overnight "$out/code/"
echo "$mode" > "$out/mode"
echo "Working directory $out"
echo "Return file $HOME/${out##*/}.zip"
cam=$(sbatch --parsable --array=0-27%5 --output="$out/camera-%a.log" "$out/code/camera.sh" "$out")
echo "Camera array $cam"
gpu=$(sbatch --parsable --dependency="afterany:${cam%%;*}" --array=0-27%5 --output="$out/gpu-%a.log" "$out/code/gpu.sh" "$out")
echo "GPU array $gpu"
cpu=$(sbatch --parsable --dependency="afterany:${gpu%%;*}" --array=0-27%5 --output="$out/count-%a.log" "$out/code/count.sh" "$out")
echo "Counting array $cpu"
sbatch --partition=compute-group --job-name=soy-colreport --dependency="afterany:${cpu%%;*}" --time=00:20:00 --mem=4G --output="$out/report.log" --wrap="unset PYTHONHOME PYTHONPATH; '$py' '$out/code/report.py' '$out'"
