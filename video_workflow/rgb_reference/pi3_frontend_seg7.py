#!/usr/bin/env python3
"""
pi3_frontend.py  — feed-forward front end for the nerfstudio launcher.

Replaces COLMAP/ns-process-data: takes a video OR an image folder and writes a
nerfstudio dataset (transforms.json + images/ [+ sparse_pc.ply]) using the pi3
3D foundation model. No feature matching, no incremental SfM.

Run standalone or (normally) called by nerf_launcher.py as a subprocess, so pi3's
GPU memory is released before ns-train starts.

    python pi3_frontend.py --data clip.MOV --out ./proc --pi3_root D:/PythonScripts/Pi3
    python pi3_frontend.py --data ./images  --out ./proc --pi3_root D:/PythonScripts/Pi3

Notes
- video is decoded with ffmpeg (-vf fps=N -pix_fmt rgb24), which handles iPhone
  HEVC .MOV that OpenCV cannot. frames cache under <out>/frames_<name>/.
- frame count auto-budgets from FREE VRAM; on OOM it thins and retries.
- poses converted OpenCV->OpenGL c2w; intrinsics recovered from pi3 point maps
  and rescaled to output resolution. world is scale-invariant (not metric).
- by default the seed cloud is written but NOT referenced in transforms.json.
  pass --seed_splat to add ply_file_path (only if your nerfstudio accepts it).
"""

import os, os.path as osp, sys, json, math, shutil, time, gc, glob, argparse, subprocess
import numpy as np


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- args
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="video file or image directory")
ap.add_argument("--out", required=True, help="output dataset dir (proc dir)")
ap.add_argument("--pi3_root", default=None)
ap.add_argument("--ckpt", default=None)
ap.add_argument("--device", default="cuda")
ap.add_argument("--fps", type=float, default=6.0, help="ffmpeg extraction fps (video only)")
ap.add_argument("--force_extract", action="store_true")
ap.add_argument("--pixel_limit", type=int, default=255000)
ap.add_argument("--max_frames", type=int, default=None, help="cap frames (blank=auto from VRAM)")
ap.add_argument("--vram_safety", type=float, default=0.85)
ap.add_argument("--per_frame_intrinsics", action="store_true",
                help="OPENCV per-frame K instead of one shared PINHOLE camera")
ap.add_argument("--center_pp", action="store_true")
ap.add_argument("--conf_threshold", type=float, default=0.1)
ap.add_argument("--max_points", type=int, default=300000)
ap.add_argument("--no_seed_cloud", action="store_true", help="do not write sparse_pc.ply")
ap.add_argument("--masks", default=None,
                help="folder of masks named to match images (X.png -> X.png). "
                     "with --invnerf, masks are used as Stage-2 RGB-substitution inputs "
                     "(3-channel, via transforms_masks.json); otherwise written as "
                     "1-channel ignore-masks via mask_path (nerfstudio requires 1 channel).")
ap.add_argument("--invnerf", action="store_true",
                help="InvNeRF-Seg mode: masks are 3-channel RGB-substitution targets, "
                     "NOT ignore-masks. Writes transforms_masks.json, no mask_path.")
ap.add_argument("--seed_splat", action="store_true",
                help="reference sparse_pc.ply in transforms.json (splatfacto seeding)")
args = ap.parse_args()

VIDEO_EXTS = (".mov", ".mp4", ".mkv", ".avi", ".m4v")
os.makedirs(args.out, exist_ok=True)

if args.pi3_root:
    sys.path.insert(0, args.pi3_root)

# ----------------------------------------------------------------- input: video -> frames (ffmpeg)
def ffmpeg_extract(video_path, fps, out_dir, force=False):
    stem = osp.splitext(osp.basename(video_path))[0]
    frames_dir = osp.join(out_dir, f"frames_{stem}")
    have = glob.glob(osp.join(frames_dir, "frame_*.png")) if osp.isdir(frames_dir) else []
    if have and not force:
        log(f"reusing {len(have)} extracted frames in {frames_dir}")
        return frames_dir
    os.makedirs(frames_dir, exist_ok=True)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not on PATH")
    fps_str = str(int(fps)) if float(fps).is_integer() else str(fps)
    cmd = ["ffmpeg", "-y", "-i", video_path, "-map", "0:v:0",
           "-vf", f"fps={fps_str}", "-pix_fmt", "rgb24",
           osp.join(frames_dir, "frame_%05d.png")]
    log("EXTRACT:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    n = len(glob.glob(osp.join(frames_dir, "frame_*.png")))
    log(f"extracted {n} frames @ {fps} fps -> {frames_dir}")
    return frames_dir

if osp.isdir(args.data):
    IMAGE_DIR = args.data
elif args.data.lower().endswith(VIDEO_EXTS):
    IMAGE_DIR = ffmpeg_extract(args.data, args.fps, args.out, args.force_extract)
else:
    raise ValueError(f"--data must be an image dir or video {VIDEO_EXTS}")

# ----------------------------------------------------------------- torch + pi3 (with 2.1 shim)
log("loading torch / pi3 ...")
import torch
if not hasattr(torch.nn, "attention"):
    import types
    from enum import Enum
    from torch.backends.cuda import sdp_kernel as _sdp_kernel

    class SDPBackend(Enum):
        MATH = 0; FLASH_ATTENTION = 1; EFFICIENT_ATTENTION = 2; CUDNN_ATTENTION = 3

    def sdpa_kernel(backends):
        if not isinstance(backends, (list, tuple)):
            backends = [backends]
        return _sdp_kernel(
            enable_flash=SDPBackend.FLASH_ATTENTION in backends,
            enable_mem_efficient=SDPBackend.EFFICIENT_ATTENTION in backends,
            enable_math=(SDPBackend.MATH in backends) or True)
    _attn = types.ModuleType("torch.nn.attention")
    _attn.SDPBackend = SDPBackend; _attn.sdpa_kernel = sdpa_kernel
    torch.nn.attention = _attn
    sys.modules["torch.nn.attention"] = _attn

from PIL import Image
from pi3.models.pi3 import Pi3
from pi3.utils.basic import load_images_as_tensor, write_ply
from pi3.utils.geometry import recover_intrinsic_from_rays_d, depth_normal_edge

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
device = torch.device(args.device if torch.cuda.is_available() else "cpu")

log("loading pi3 model ...")
if args.ckpt:
    model = Pi3().to(device).eval()
    if args.ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(args.ckpt))
    else:
        model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False))
else:
    model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()

# ----------------------------------------------------------------- helpers
def count_frames(p):
    return len([f for f in os.listdir(p) if f.lower().endswith((".png", ".jpg", ".jpeg"))])

def list_frames(p, interval):
    names = sorted(f for f in os.listdir(p) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    out = []
    for i in range(0, len(names), interval):
        fp = osp.join(p, names[i])
        with Image.open(fp) as im:
            w, h = im.size
        out.append({"name": names[i], "src": fp, "w": w, "h": h})
    if not out:
        raise RuntimeError("no frames found")
    return out

def budget():
    if args.max_frames is not None:
        return args.max_frames
    if not torch.cuda.is_available():
        return 40
    free_b, _ = torch.cuda.mem_get_info()
    est = 47 * (free_b / 1e9 / 16.0) * (254016.0 / max(1.0, args.pixel_limit)) * args.vram_safety
    return int(max(120, min(250, est)))

def free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ----------------------------------------------------------------- inference (auto-budget + OOM retry)
total = count_frames(IMAGE_DIR)
interval = max(1, math.ceil(total / budget()))
log(f"{total} source frames -> start INTERVAL={interval}")

res = frames = imgs = None
for attempt in range(6):
    free_cuda()
    frames = list_frames(IMAGE_DIR, interval)
    try:
        imgs = load_images_as_tensor(IMAGE_DIR, interval=interval, PIXEL_LIMIT=args.pixel_limit).to(device)
        N, _, Th, Tw = imgs.shape
        log(f"attempt {attempt}: {N} frames @ {Tw}x{Th}")
        t0 = time.time()
        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.amp.autocast("cuda", dtype=dtype):
                    res = model(imgs[None])
            else:
                res = model(imgs[None])
        log(f"  OK front-end time {time.time()-t0:.1f}s ({N} frames)")
        break
    except torch.cuda.OutOfMemoryError:
        del imgs; imgs = res = None; free_cuda()
        interval = int(math.ceil(interval * 1.4))
        log(f"  OOM -> INTERVAL={interval}")
else:
    raise RuntimeError("still OOM; lower --pixel_limit or set --max_frames")

N, _, Th, Tw = imgs.shape

# ----------------------------------------------------------------- poses + intrinsics
c2w_gl = res["camera_poses"][0].float().cpu().numpy() @ CV_TO_GL[None, :, :]
Ks = recover_intrinsic_from_rays_d(res["local_points"][0].float(),
                                   force_center_principal_point=args.center_pp).cpu().numpy()
log("median K: fx=%.1f fy=%.1f cx=%.1f cy=%.1f" %
    (np.median(Ks[:, 0, 0]), np.median(Ks[:, 1, 1]), np.median(Ks[:, 0, 2]), np.median(Ks[:, 1, 2])))

# ----------------------------------------------------------------- seed cloud (optional)
ply_rel = None
if not args.no_seed_cloud:
    conf = torch.sigmoid(res["conf"][0][..., 0])
    m = conf > args.conf_threshold
    m = torch.logical_and(m, ~depth_normal_edge(res["local_points"], rtol=0.03, mask=m.unsqueeze(0))[0])
    pts = res["points"][0].float()[m]; cols = imgs.permute(0, 2, 3, 1)[m]
    if pts.shape[0] > args.max_points:
        sel = torch.randperm(pts.shape[0], device=pts.device)[:args.max_points]
        pts, cols = pts[sel], cols[sel]
    write_ply(pts.cpu(), cols.cpu(), osp.join(args.out, "sparse_pc.ply"))
    log(f"seed cloud: {pts.shape[0]} pts -> sparse_pc.ply")
    if args.seed_splat:
        ply_rel = "sparse_pc.ply"

# ----------------------------------------------------------------- write dataset
os.makedirs(osp.join(args.out, "images"), exist_ok=True)
have_masks = args.masks is not None and osp.isdir(args.masks)
# ignore-mask path (mask_path) is only valid for 1-channel masks and only when NOT
# doing InvNeRF-Seg. In InvNeRF-Seg the masks are 3-channel RGB-substitution inputs.
write_mask_path = have_masks and not args.invnerf
mask_ok = have_masks
if have_masks:
    os.makedirs(osp.join(args.out, "masks"), exist_ok=True)
    missing = [fr["name"] for fr in frames if not osp.isfile(osp.join(args.masks, fr["name"]))]
    if missing:
        raise FileNotFoundError(
            f"--masks given but {len(missing)} frame(s) have no matching mask "
            f"(e.g. {missing[0]}). Need one mask per image with the SAME name in {args.masks}.")

out_res = []
for i, fr in enumerate(frames):
    shutil.copy2(fr["src"], osp.join(args.out, "images", fr["name"]))
    if have_masks:
        shutil.copy2(osp.join(args.masks, fr["name"]), osp.join(args.out, "masks", fr["name"]))
    out_res.append((fr["w"], fr["h"]))

if not args.per_frame_intrinsics:
    ws = {w for w, _ in out_res}; hs = {h for _, h in out_res}
    assert len(ws) == 1 and len(hs) == 1, f"mixed resolution {sorted(ws)}x{sorted(hs)}; use --per_frame_intrinsics"
    w_out, h_out = out_res[0]; sx, sy = w_out / Tw, h_out / Th
    data = {"camera_model": "PINHOLE",
            "fl_x": float(np.median(Ks[:, 0, 0]) * sx), "fl_y": float(np.median(Ks[:, 1, 1]) * sy),
            "cx": float(np.median(Ks[:, 0, 2]) * sx), "cy": float(np.median(Ks[:, 1, 2]) * sy),
            "w": int(w_out), "h": int(h_out),
            "frames": [{"file_path": f"images/{fr['name']}",
                        **({"mask_path": f"masks/{fr['name']}"} if write_mask_path else {}),
                        "transform_matrix": c2w_gl[i].tolist()}
                       for i, fr in enumerate(frames)]}
else:
    ofr = []
    for i, fr in enumerate(frames):
        w_out, h_out = out_res[i]; sx, sy = w_out / Tw, h_out / Th; K = Ks[i]
        ofr.append({"file_path": f"images/{fr['name']}", "w": int(w_out), "h": int(h_out),
                    **({"mask_path": f"masks/{fr['name']}"} if write_mask_path else {}),
                    "fl_x": float(K[0, 0] * sx), "fl_y": float(K[1, 1] * sy),
                    "cx": float(K[0, 2] * sx), "cy": float(K[1, 2] * sy),
                    "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
                    "transform_matrix": c2w_gl[i].tolist()})
    data = {"camera_model": "OPENCV", "frames": ofr}

if ply_rel is not None:
    data["ply_file_path"] = ply_rel

if args.invnerf:
    # InvNeRF-Seg layout: two PARALLEL self-contained datasets, each with its own
    # images/ + transforms.json. RGB in rgb/images, masks in mask/images. Same poses.
    # Stage 1 trains on rgb/, Stage 2 fine-tunes on mask/ (pure input substitution).
    # mask/images is populated here if --masks given; otherwise left EMPTY for a
    # downstream U-Net segmentation stage to fill (frames are the selected rgb ones).
    import copy
    rgb_dir = osp.join(args.out, "rgb")
    msk_dir = osp.join(args.out, "mask")
    os.makedirs(osp.join(rgb_dir, "images"), exist_ok=True)
    os.makedirs(osp.join(msk_dir, "images"), exist_ok=True)
    for fr in frames:
        shutil.copy2(osp.join(args.out, "images", fr["name"]), osp.join(rgb_dir, "images", fr["name"]))
        if have_masks:
            shutil.copy2(osp.join(args.out, "masks", fr["name"]), osp.join(msk_dir, "images", fr["name"]))
    rgb_data = copy.deepcopy(data)          # file_path already "images/..."
    mask_data = copy.deepcopy(data)
    mask_data.pop("ply_file_path", None)
    with open(osp.join(rgb_dir, "transforms.json"), "w") as f:
        json.dump(rgb_data, f, indent=2)
    with open(osp.join(msk_dir, "transforms.json"), "w") as f:
        json.dump(mask_data, f, indent=2)
    if have_masks:
        log(f"InvNeRF-Seg datasets -> {rgb_dir}  and  {msk_dir}")
    else:
        log(f"InvNeRF-Seg RGB dataset -> {rgb_dir}; mask/images EMPTY "
            f"(fill with U-Net segmentation of rgb/images)")
else:
    with open(osp.join(args.out, "transforms.json"), "w") as f:
        json.dump(data, f, indent=2)
    log(f"transforms.json -> {args.out}  ({len(frames)} frames)")

log("PI3_FRONTEND_DONE")
