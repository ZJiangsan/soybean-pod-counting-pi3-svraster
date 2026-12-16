#!/usr/bin/env bash
#SBATCH --partition=compute-group
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --job-name=soybean-rgb-count
set -euo pipefail
code=${1:?Pass the extracted package directory}
work=${2:?Pass the completed RGB workspace}
checkpoint=${3:-"$HOME/soybean_annotations/runs/grouped_maskrcnn_DUHOWcp0/allseven/fresh_model.pt"}
nerf=${NERF_PYTHON:-"$HOME/venvs/camera_export/bin/python"}
mask=${MASK_PYTHON:-"$HOME/venvs/nerfstudio/bin/python"}
score=${MASK_SCORE:-0.35}
cfg="$work/outputs/rgb/nerfacto/train/config.yml"
ply="$work/rgb/point_cloud.ply"
frames="$work/processed/transforms.json"
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
for path in "$checkpoint" "$cfg" "$ply" "$frames"; do
    if [[ ! -s "$path" ]]; then echo "Missing input: $path" >&2; exit 2; fi
done
"$nerf" -c 'import cv2, open3d, scipy, tinycudann, torch; assert torch.cuda.is_available()'
"$mask" -c 'import torch, torchvision; assert torch.cuda.is_available()'
out=$(mktemp -d "$work/count_rgb_XXXXXXXX")
echo "COUNT_OUTPUT $out"
echo "STAGE: grouped Mask R-CNN"
"$mask" -u "$code/grouped_masks.py" "$checkpoint" "$frames" "$out/instances" "$score"
echo "STAGE: lift onto reference RGB point cloud"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$nerf" -u "$code/maskrcnn_lift_cli.py" \
    --workspace "$work" --rgb-config "$cfg" --rgb-ply "$ply" \
    --mask-dir "$out/instances/combined_binary_masks" --output-dir "$out/pod_cloud"
echo "STAGE: reference instance tracking and counting"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$nerf" -u "$code/maskrcnn_track_cli.py" \
    --workspace "$work" --rgb-config "$cfg" --pod-ply "$out/pod_cloud/pod_points_rgb_full.ply" \
    --instance-root "$out/instances" --output-dir "$out/tracks" --instance-min-confidence "$score"
test -s "$out/tracks/run_summary.csv"
cat "$out/tracks/run_summary.csv"
