"""Export shared pinhole cameras from the original Pi3 checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def estimate_intrinsics(points):
    focal = []
    height, width = points.shape[1:3]
    yy, xx = np.mgrid[:height:4, :width:4]
    pixels = np.stack((xx + .5 - width / 2, yy + .5 - height / 2), axis=-1)
    for frame in points:
        xyz = frame[::4, ::4]
        valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)
        ray = xyz[valid, :2] / xyz[valid, 2:3]
        good = np.abs(ray) > .02
        with np.errstate(divide="ignore", invalid="ignore"):
            values = pixels[valid] / ray
        estimates = [values[..., i][good[..., i] & (values[..., i] > 0)] for i in range(2)]
        if all(len(v) >= 20 for v in estimates):
            focal.append([np.median(v) for v in estimates])
    if not focal:
        raise ValueError("Pi3 local points did not support pinhole focal estimation")
    fx, fy = np.median(focal, axis=0)
    if not np.isfinite([fx, fy]).all() or not .2 < fx / width < 5 or not .2 < fy / height < 5:
        raise ValueError(f"Implausible Pi3 focal lengths: {fx}, {fy} at {width}x{height}")
    return float(fx), float(fy)


def export(root, images, poses, local_points):
    ih, iw = local_points.shape[1:3]
    fx, fy = estimate_intrinsics(local_points)
    poses = poses.astype(float)
    poses[:, :3, 1:3] *= -1  # Pi3 OpenCV camera axes -> OpenGL camera axes.
    positions = poses[:, :3, 3]
    directions = poses[:, :3, 2]
    projector = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
    focus = np.linalg.lstsq(projector.sum(axis=0), np.einsum("nij,nj->i", projector, positions), rcond=None)[0]
    distance = float(np.median(np.linalg.norm(positions - focus, axis=1)))
    if not np.isfinite(distance) or distance <= 1e-6 or np.max(np.linalg.norm(positions - positions[0], axis=1)) < .05 * distance:
        raise ValueError("Pi3 estimated a degenerate camera trajectory")
    positions[:] = (positions - focus) / distance
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-4):
        raise ValueError("Invalid Pi3 camera transforms")
    train = set(np.linspace(0, len(images) - 1, int(np.ceil(.9 * len(images))), dtype=int))
    frames, transforms = [], []
    for i, (image, pose) in enumerate(zip(images, poses)):
        with Image.open(image) as im:
            w, h = im.size
        intrinsics = [fx * w / iw, fy * h / ih, w / 2, h / 2]
        frames.append(dict(id=image.stem, source=str(image), width=w, height=h, pose=pose.tolist(),
                           intrinsics=intrinsics, distortion=[0.] * 6, training_index=len(train & set(range(i))) if i in train else None))
        transforms.append(dict(file_path=image.relative_to(root).as_posix(), transform_matrix=pose.tolist(),
                               w=w, h=h, **dict(zip(("fl_x","fl_y","cx","cy"),intrinsics))))
    (root / "camera_manifest.json").write_text(json.dumps(dict(frames=frames,
        training_names=[f["id"] for f in frames if f["training_index"] is not None],
        normalization=dict(saved=dict(transform=np.eye(4)[:3].tolist(),scale=1.0)),
        pi3_camera_center=focus.tolist(), pi3_camera_distance=distance), indent=2))
    (root / "transforms.json").write_text(json.dumps(dict(camera_model="OPENCV", frames=transforms), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--max-edge", type=int, default=336)
    a = p.parse_args()
    import sys
    sys.path.insert(0, str(a.repo))
    import torch
    from pi3.models.pi3 import Pi3
    from safetensors.torch import load_file

    root = a.scene.resolve()
    images = sorted((root / "images").glob("*.png"))
    if len(images) < 10:
        raise ValueError("At least ten frames required for the matched training split")
    with Image.open(images[0]) as im:
        w, h = im.size
    scale = a.max_edge / max(w, h)
    size = tuple(max(14, round(edge * scale / 14) * 14) for edge in (w, h))
    frames = []
    for path in images:
        with Image.open(path) as im:
            if im.size != (w, h):
                raise ValueError("Inconsistent extracted frame sizes")
            frames.append(np.asarray(im.convert("RGB").resize(size, Image.Resampling.LANCZOS)))
    tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to("cuda", dtype=torch.float32) / 255
    model = Pi3()
    model.load_state_dict(load_file(str(a.repo / "model.safetensors")), strict=True)
    model = model.eval().cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(tensor[None])
    export(root, images, result["camera_poses"][0].float().cpu().numpy(),
           result["local_points"][0].float().cpu().numpy())
    print(f"PI3_COMPLETE {len(images)} frames")
