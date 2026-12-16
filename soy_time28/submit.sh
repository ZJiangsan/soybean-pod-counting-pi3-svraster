#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1
method=${1:-paired}
[[ $method == paired || $method == guided ]] || exit 2
py="$HOME/venvs/nerfstudio_new/bin/python"
test -s "$HOME/Pi3/model.safetensors" || { echo "Missing Pi3 checkpoint"; exit 1; }
"$py" -c 'import torch,cv2,scipy,refine,safetensors,PIL'
"$HOME/venvs/camera_export/bin/python" -c 'import export_pi3'
if [[ $method == paired ]]; then
 "$HOME/venvs/tomato_colmap/bin/python" -c 'import pycolmap; print(pycolmap.__version__)'
fi
"$py" run.py check
out=$(mktemp -d "$HOME/FieldSoybeanVideoRuns/soy_time28_${method}_XXXXXXXX")
mkdir "$out/code"
cp *.py *.sh cases.json "$out/code/"
echo native > "$out/mode"
echo "$method" > "$out/experiment"
echo "Logs and work files in $out"
echo "Return $HOME/${out##*/}.zip"
job=$(sbatch --parsable --array=0-27%5 --output="$out/task-%a.log" "$out/code/worker.sh" "$out")
echo "Timing array $job"
sbatch --partition=compute-group --dependency="afterany:${job%%;*}" --job-name=soy-time-report --mem=4G --time=00:15:00 --output="$out/report.log" --wrap="unset PYTHONHOME PYTHONPATH; '$py' '$out/code/report.py' '$out'"
