"""Run COLMAP on the saved soybean pilot frames and export cameras for SVRaster."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pycolmap
def rotation_matrix(qw, qx, qy, qz):
    q = np.array([qw, qx, qy, qz], dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid COLMAP quaternion")
    w, x, y, z = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])

geometry, out = map(Path, sys.argv[1:])
manifest = geometry / "camera_manifest.json"
if manifest.is_file():
    frames = json.loads(manifest.read_text())["frames"]
else:
    data_dir = geometry / "data"
    frames = []
    for split in ("train", "test"):
        entries = json.loads((data_dir / f"transforms_{split}.json").read_text())["frames"]
        for index, entry in enumerate(entries):
            source = data_dir / entry["file_path"]
            frames.append(dict(id=source.stem, source=str(source), width=entry["w"],
                               height=entry["h"], pose=entry["transform_matrix"],
                               training_index=index if split == "train" else None))
out.mkdir(parents=True, exist_ok=False)
data = out / "data"
images = data / "images"
images.mkdir(parents=True)
expected = {}
for frame in frames:
    source = Path(frame["source"]).resolve(strict=True)
    name = frame["id"] + source.suffix.lower()
    (images / name).symlink_to(source)
    expected[name] = frame

threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "12"))
db = out / "database.db"
sparse = out / "sparse"
sparse.mkdir()
fixed = (out.parent.parent/'mode').read_text().strip()=='fixed'
device = pycolmap.Device.cpu
print("PYCOLMAP", pycolmap.__version__, flush=True)
pycolmap.extract_features(
    db, images, camera_mode=pycolmap.CameraMode.PER_IMAGE if fixed else pycolmap.CameraMode.SINGLE,
    reader_options=pycolmap.ImageReaderOptions(camera_model="PINHOLE"),
    extraction_options=pycolmap.FeatureExtractionOptions(num_threads=threads),
    device=device,
)
opts=pycolmap.IncrementalPipelineOptions(num_threads=threads)
if fixed:
    # Each view gets its own frozen Pi3 calibration. Only the new local DB is edited.
    import sqlite3
    with sqlite3.connect(str(db)) as conn:
        cameras=conn.execute("SELECT name,camera_id FROM images").fetchall()
        if len(set(k for n,k in cameras))!=len(expected):raise ValueError('Camera IDs')
        for n,k in cameras:
            params=np.asarray(expected[n]['intrinsics'],dtype='<f8')
            if params.shape!=(4,) or not np.isfinite(params).all():raise ValueError(n)
            conn.execute('UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=?',(params.tobytes(),k))
    conn.close()
    opts.ba_refine_focal_length=False
    opts.ba_refine_principal_point=False
    opts.ba_refine_extra_params=False
    if hasattr(opts,'mapper') and hasattr(opts.mapper,'abs_pose_refine_focal_length'):
        opts.mapper.abs_pose_refine_focal_length=False
pycolmap.match_exhaustive(
    db, matching_options=pycolmap.FeatureMatchingOptions(num_threads=threads),
    device=device,
)
reconstructions = pycolmap.incremental_mapping(
    db, images, sparse, options=opts,
)

def lines(path):
    return [line for line in path.read_text().splitlines() if not line.startswith("#")]

models = []
for index, reconstruction in sorted(reconstructions.items()):
    converted = out / f"text_{index}"
    converted.mkdir()
    reconstruction.write_text(converted)
    images_txt = [line.split(maxsplit=9) for line in lines(converted / "images.txt")[::2]]
    models.append((images_txt, converted))
if not models:
    raise RuntimeError("COLMAP registered no sparse model")
registered, model = max(models, key=lambda x: len(x[0]))
cameras = {}
for line in lines(model / "cameras.txt"):
    ident, kind, w, h, *params = line.split()
    if kind != "PINHOLE" or len(params) != 4:
        raise RuntimeError(f"Expected PINHOLE, got {kind}")
    cameras[ident] = (int(w), int(h), *map(float, params))

poses = {}
for entry in registered:
    _, qw, qx, qy, qz, tx, ty, tz, camera, name = entry
    rotation = rotation_matrix(qw, qx, qy, qz).T
    center = -rotation @ np.array([tx, ty, tz], dtype=float)
    poses[name] = (rotation @ np.diag([1, -1, -1]), center, cameras[camera])
training = [n for n in expected if expected[n]["training_index"] is not None]
heldout = [n for n in expected if n not in set(training)]
used_train = [n for n in training if n in poses]
used_test = [n for n in heldout if n in poses]
report = dict(registered=len(poses), total=len(expected), model=model.name,
              train_registered=len(used_train), train_total=len(training),
              test_registered=len(used_test), test_total=len(heldout),
              missing=[n for n in expected if n not in poses],
              bundle_adjustment_frames="all registered input frames")
(out / "registration.json").write_text(json.dumps(report, indent=2))
print("REGISTRATION", json.dumps(report), flush=True)
if len(used_train) < 3 or not used_test:
    raise RuntimeError("Insufficient registered training or held-out frames for SVRaster")

# Fit only one global similarity to place the independent reconstruction
# in the shared-camera coordinate frame. Relative COLMAP poses are preserved.
x = np.stack([poses[n][1] for n in used_train])
y = np.stack([np.asarray(expected[n]["pose"])[:3, 3] for n in used_train])
xm, ym = x.mean(0), y.mean(0)
xc, yc = x-xm, y-ym
u, singular, vt = np.linalg.svd(yc.T @ xc)
sign = np.array([1., 1., np.linalg.det(u @ vt)])
rot = (u * sign) @ vt
scale = (singular @ sign) / np.sum(xc**2)
shift = ym - scale * (rot @ xm)
if not np.isfinite(scale) or scale <= 0:
    raise RuntimeError("Invalid global similarity")
report["alignment_scale"] = float(scale)
report["alignment_camera_center_rmse"] = float(np.sqrt(np.mean(np.sum(
    (scale * (x @ rot.T) + shift - y)**2, axis=1))))
(out / "registration.json").write_text(json.dumps(report, indent=2))

def export(names, filename):
    output = []
    for name in names:
        rotation, center, (w, h, fx, fy, cx, cy) = poses[name]
        if (w, h) != (expected[name]["width"], expected[name]["height"]):
            raise RuntimeError(f"Image size mismatch: {name}")
        pose = np.eye(4)
        pose[:3, :3] = rot @ rotation
        pose[:3, 3] = scale * (rot @ center) + shift
        output.append(dict(file_path=f"images/{name}", w=w, h=h, transform_matrix=pose.tolist(),
                           camera_angle_x=2*math.atan(w/(2*fx)), camera_angle_y=2*math.atan(h/(2*fy)),
                           cx_p=cx/w, cy_p=cy/h))
    (data / filename).write_text(json.dumps(dict(camera_model="OPENCV", frames=output), indent=2))

export(used_train, "transforms_train.json")
export(used_test, "transforms_test.json")
export(used_train + used_test, "transforms.json")
