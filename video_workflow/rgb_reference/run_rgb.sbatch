#!/usr/bin/env bash
#SBATCH --partition=compute-group
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=soybean-rgb
set -euo pipefail

code=${1:?Pass the extracted package directory}
video=${2:?Pass the video path}
work=${3:?Pass a new output directory}
nerf=${NERF_PYTHON:-"$HOME/venvs/camera_export/bin/python"}
pi3py=${PI3_PYTHON:-"$HOME/venvs/nerfstudio_new/bin/python"}
pi3=${PI3_ROOT:-"$HOME/Pi3"}
trainer='from nerfstudio.scripts.train import entrypoint; entrypoint()' 
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
for path in "$video" "$pi3/model.safetensors" "$code/pi3_frontend_seg7.py" "$code/extract_cloud.py"; do
    if [[ ! -s "$path" ]]; then echo "Missing input: $path" >&2; exit 2; fi
done
if [[ "$work" != /* || -e "$work" ]]; then
    echo "Output directory must be absolute and new: $work" >&2
    exit 2
fi

echo "PREFLIGHT: Nerfacto Python $nerf"
"$nerf" - <<'PY'
import open3d
import torch
import tinycudann
from nerfstudio.utils.external import TCNN_EXISTS
assert torch.cuda.is_available() and TCNN_EXISTS, "Nerfacto TCNN needs a CUDA GPU"
encoding = tinycudann.Encoding(3, {"otype": "SphericalHarmonics", "degree": 4})
assert torch.isfinite(encoding(torch.rand(128, 3, device="cuda"))).all().item()
print(torch.cuda.get_device_name())
PY
"$nerf" -c "$trainer" nerfacto --help >/dev/null
echo "PREFLIGHT: Pi3 Python $pi3py"
"$pi3py" -c 'import torch, safetensors; assert torch.cuda.is_available()'
mkdir -p "$(dirname "$work")"
mkdir "$work"
if ! command -v ffmpeg >/dev/null; then
    ffmpeg=$("$pi3py" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
    mkdir "$work/bin"
    ln -s "$ffmpeg" "$work/bin/ffmpeg"
    export PATH="$work/bin:$PATH"
fi

echo "STAGE: Pi3 calibration"
"$pi3py" -u "$code/pi3_frontend_seg7.py" --data "$video" \
    --out "$work/processed" --pi3_root "$pi3" --ckpt "$pi3/model.safetensors" \
    --fps 6 --pixel_limit 255000 --max_frames 120
test -s "$work/processed/transforms.json"

echo "STAGE: Nerfacto RGB training"
"$nerf" -c "$trainer" nerfacto --data "$work/processed" \
    --output-dir "$work/outputs" --experiment-name rgb --timestamp train \
    --vis tensorboard --max-num-iterations 15000 --pipeline.model.far-plane 100 \
    --pipeline.model.implementation tcnn
cfg="$work/outputs/rgb/nerfacto/train/config.yml"
test -s "$cfg"

echo "STAGE: Reference density export"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$nerf" -u "$code/extract_cloud.py" --load-config "$cfg" \
    --output-dir "$work/rgb" --density-threshold 50 --num-points 2000000 \
    --bbox-min=-1,-1,-1 --bbox-max=1,1,1
ply="$work/rgb/point_cloud.ply"
"$nerf" - "$ply" <<'PY'
import sys
import numpy as np
import open3d as o3d

cloud = o3d.io.read_point_cloud(sys.argv[1])
xyz, rgb = np.asarray(cloud.points), np.asarray(cloud.colors)
if not len(xyz) or not cloud.has_colors():
    raise RuntimeError("Export has no colored vertices")
if not np.isfinite(xyz).all() or np.abs(xyz).max() > 1.000001:
    raise RuntimeError("Export has invalid coordinates or points outside the reference bounds")
if not np.any(np.ptp(rgb, axis=0)):
    raise RuntimeError("Export RGB is constant")
print(f"RGB_PLY_VALID points={len(xyz):,} bounds={xyz.min(axis=0)}..{xyz.max(axis=0)}")
if len(xyz) != 2_000_000:
    print("Export fell short of the reference target of 2,000,000 points.")
PY
printf '%s\n' "$cfg" > "$work/rgb_complete.txt"
printf 'RGB_PLY %s\n' "$ply"
