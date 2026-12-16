#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH
py="$HOME/venvs/nerfstudio_new/bin/python"
nerf="$HOME/venvs/camera_export/bin/python"
svr="$HOME/soybean_svraster_trial/env_svraster_py310_cu124/bin/python"
repo="$HOME/soybean_svraster_trial/vendor/svraster"
test -s "$HOME/Pi3/model.safetensors"
test "$(git -C "$repo" rev-parse HEAD)" = 3503131b5558f5e5eaaab01881129a5f3bd79ad3
"$py" -c 'import cv2, sweep, report'
"$nerf" -c 'import open3d, scipy, export_pi3'
"$svr" -c 'import scipy, PIL, torch'
"$py" scene.py check
out=$(mktemp -d "$HOME/FieldSoybeanVideoRuns/soybean_full_guided095.XXXXXXXX")
mkdir "$out/code"
cp *.py *.sbatch names.txt cases.json "$out/code/"
cp -r soybean_overnight "$out/code/"
echo "Run directory: $out"
gpu=$(sbatch --parsable --array=0-27%5 --output="$out/gpu-%a.log" "$out/code/worker.sbatch" "$out")
echo "GPU array $gpu"
cpu=$(sbatch --parsable --dependency="afterany:${gpu%%;*}" --array=0-27%8 --output="$out/cpu-%a.log" "$out/code/count.sbatch" "$out")
echo "Counting array $cpu"
sbatch --partition=compute-group --job-name=soy-full-report --dependency="afterany:${cpu%%;*}" --time=00:20:00 --mem=4G --output="$out/report.log" --wrap="'$py' '$out/code/report.py' '$out'"
echo "Report after completion: $out.zip"
