# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Created on Mon Aug 17 13:47:58 2026

@author: Jiangsan Zhao
"""





# -*- coding: utf-8 -*-
"""
Sequential multiview 3D tracking of Mask R-CNN soybean-pod instances.

v5 changes
----------
* Frames are processed chronologically.
* Current-frame instances are matched to global pod tracks with Hungarian
  one-to-one assignment.
* Matching uses recent-view overlap, historical overlap, track core/union,
  and 3D centroid consistency.
* A track can never contain two different instances from the same frame.
* Voxels claimed by >1 Mask R-CNN instance in one frame are excluded from
  association evidence as ambiguous.
* Conservative track stitching reconnects only very strong fragments.
* DBSCAN is used only as a coarse spatial safety constraint, not to split pods.
"""

from pathlib import Path
from collections import Counter, defaultdict
import colorsys, csv, json, math, re

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from nerfstudio.utils.eval_utils import eval_setup
from optimized_cameras import optimized_training_cameras

# ============================================================
# PATHS
# ============================================================
WS = Path(r"D:\fieldSoybean_copy\112-1-1\images_nerf")
POD_PLY = WS / "export" / "maskrcnn_multiview_pod_cloud" / "pod_points_rgb_full.ply"
RGB_CONFIG = None
INSTANCE_ROOT = Path(r"D:\fieldSoybean_copy\112-1-1\maskrcnn_instance_prediction")
INDIVIDUAL_MASK_DIR = INSTANCE_ROOT / "individual_masks"
INSTANCE_JSON_DIR = INSTANCE_ROOT / "json"
OUT_DIR = WS / "export" / "maskrcnn_multiview_pod_cloud" / "clustering_count_maskrcnn_tracks_v5p7_hungarian"

# ============================================================
# CONFIG
# ============================================================
VIEW_STRIDE = 1
INSTANCE_MIN_CONFIDENCE = 0.35
INSTANCE_ERODE_PIXELS = 0
REMOVE_SAME_FRAME_AMBIGUOUS_VOXELS = True

VOXEL_FRAC = 0.0021
COARSE_EPS_FRAC = 0.0040
COARSE_MIN_POINTS = 4
MIN_COARSE_CLUSTER_VOXELS = 6
REQUIRE_SAME_COARSE_COMPONENT = True
MIN_DOMINANT_COARSE_FRACTION = 0.55

USE_ZBUFFER = True
ZBUFFER_REL_TOL = 0.015
ZBUFFER_ABS_TOL = 1e-4
MIN_OBSERVATION_VOXELS = 6

RECENT_OBSERVATION_WINDOW = 6
MAX_HISTORICAL_OBSERVATIONS_FOR_MATCH = 40
TRACK_CORE_SUPPORT_FRACTION = 0.25
TRACK_MAX_CENTROID_DISTANCE_VOXELS = 8.0
TRACK_MIN_INTERSECTION = 3
TRACK_MIN_ANY_RECALL = 0.16
TRACK_MIN_ANY_IOU = 0.04
TRACK_MIN_ASSIGN_SCORE = 0.22
STALE_TRACK_GAP = 12
STALE_TRACK_MIN_ASSIGN_SCORE = 0.30
STALE_TRACK_MIN_RECALL = 0.22
TRACK_BEST_SECOND_MARGIN = 1.06

W_RECENT_RECALL = 0.25
W_RECENT_IOU = 0.08
W_ANY_RECALL = 0.18
W_ANY_IOU = 0.05
W_CORE_RECALL = 0.12
W_UNION_RECALL = 0.10
W_RECENT_CENTROID = 0.14
W_GLOBAL_CENTROID = 0.08
HUNGARIAN_INVALID_COST = 1e6

ENABLE_TRACK_STITCHING = True
MAX_STITCH_ROUNDS = 3
STITCH_REQUIRE_DISJOINT_FRAME_SETS = True
STITCH_MAX_CENTROID_DISTANCE_VOXELS = 6.0
STITCH_MIN_INTERSECTION = 5
STITCH_MIN_RECALL = 0.28
STITCH_MIN_IOU = 0.07
STITCH_MIN_SCORE = 0.36
STITCH_OVERLAPPING_INTERVAL_MIN_SCORE = 0.44

MIN_TRACK_VIEWS = 2
MIN_TRACK_OBSERVATIONS = 2
MIN_FINAL_POD_VOXELS = 10

VOTE_CONFIDENCE_POWER = 1.0
VOXEL_MIN_WINNING_WEIGHT = 0.50
VOXEL_WINNER_MARGIN = 1.08

ENABLE_LOCAL_FILL = True
FILL_K = 8
FILL_MAX_DISTANCE_VOXELS = 2.5
FILL_MIN_AGREEMENT = 0.75

SAVE_INDIVIDUAL_RGB_PODS = True
NOISE_COLOR = (0.05, 0.05, 0.05)

CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])

# ============================================================
# BASIC HELPERS
# ============================================================
def color_for(i):
    h = (i * 0.618033988749895) % 1.0
    return colorsys.hsv_to_rgb(h, 0.85, 1.0)


def make_pcd(points, colors=None):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.asarray(points, np.float64))
    if colors is not None:
        p.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64))
    return p


def resolve_rgb_config():
    if RGB_CONFIG is not None:
        p = Path(RGB_CONFIG)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    root = WS / "outputs" / "rgb" / "nerfacto"
    cands = sorted(root.glob("*/config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No RGB config under {root}")
    return cands[0]


def natural_key(path: Path):
    nums = re.findall(r"\d+", path.stem)
    return (int(nums[-1]) if nums else 10**12, path.name)


def project(points, c2w_gl, fx, fy, cx, cy):
    c2w_cv = c2w_gl @ CV_FROM_GL
    w2c = np.linalg.inv(c2w_cv)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]
    front = z > 1e-8
    u = np.full(len(points), np.nan)
    v = np.full(len(points), np.nan)
    u[front] = fx * x[front] / z[front] + cx
    v[front] = fy * y[front] / z[front] + cy
    return u, v, z, front


def visible_projection(points, width, height, fx, fy, cx, cy, c2w):
    u, v, z, front = project(points, c2w, fx, fy, cx, cy)
    vis = front & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    ids = np.flatnonzero(vis)
    if len(ids) == 0:
        return ids, np.zeros(0, np.int32), np.zeros(0, np.int32)
    ui = np.clip(np.rint(u[ids]).astype(np.int32), 0, width - 1)
    vi = np.clip(np.rint(v[ids]).astype(np.int32), 0, height - 1)
    if not USE_ZBUFFER:
        return ids, ui, vi

    depths = z[ids]
    pix = vi.astype(np.int64) * width + ui.astype(np.int64)
    order = np.lexsort((depths, pix))
    pix_s, dep_s = pix[order], depths[order]
    uniq, first = np.unique(pix_s, return_index=True)
    nearest = dict(zip(uniq.tolist(), dep_s[first].tolist()))
    keep = np.zeros(len(ids), bool)
    for k, code in enumerate(pix.tolist()):
        z0 = nearest[code]
        tol = ZBUFFER_ABS_TOL + ZBUFFER_REL_TOL * max(z0, 0.0)
        keep[k] = depths[k] <= z0 + tol
    return ids[keep], ui[keep], vi[keep]


def voxelize(points, colors, voxel_size):
    origin = points.min(axis=0)
    grid = np.floor((points - origin) / voxel_size).astype(np.int64)
    _, inverse = np.unique(grid, axis=0, return_inverse=True)
    n = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=n).astype(np.float64)
    sums = np.column_stack([
        np.bincount(inverse, weights=points[:, j], minlength=n) for j in range(3)
    ])
    vp = sums / counts[:, None]
    vc = None
    if colors is not None:
        cs = np.column_stack([
            np.bincount(inverse, weights=colors[:, j], minlength=n) for j in range(3)
        ])
        vc = cs / counts[:, None]
    return vp, vc, inverse.astype(np.int32)


def coarse_labels_for(points, eps):
    labels = np.asarray(make_pcd(points).cluster_dbscan(eps=eps, min_points=COARSE_MIN_POINTS, print_progress=False), np.int32)
    for lab in np.unique(labels):
        if lab < 0:
            continue
        ids = np.flatnonzero(labels == lab)
        if len(ids) < MIN_COARSE_CLUSTER_VOXELS:
            labels[ids] = -1
    valid = sorted(np.unique(labels[labels >= 0]).tolist())
    out = np.full_like(labels, -1)
    for new, old in enumerate(valid):
        out[labels == old] = new
    return out


def dominant_coarse(voxels, coarse):
    vals = coarse[voxels]
    vals = vals[vals >= 0]
    if len(vals) == 0:
        return -1, 0.0
    lab, count = Counter(vals.tolist()).most_common(1)[0]
    return int(lab), float(count / max(len(voxels), 1))


def find_mask(stem, local_id):
    d = INDIVIDUAL_MASK_DIR / stem
    if not d.exists():
        return None
    matches = sorted(d.glob(f"instance_{local_id:03d}_conf_*.png"))
    if not matches:
        matches = sorted(d.glob(f"instance_{local_id:03d}*.png"))
    return matches[0] if matches else None


def load_mask(path, width, height):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Cannot read {path}")
    if m.shape[:2] != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
    m = (m >= 128).astype(np.uint8)
    if INSTANCE_ERODE_PIXELS > 0:
        k = 2 * INSTANCE_ERODE_PIXELS + 1
        m = cv2.erode(m, np.ones((k, k), np.uint8), iterations=1)
    return m


def overlap(a: set[int], b: set[int]):
    if not a or not b:
        return 0, 0.0, 0.0
    inter = len(a & b)
    if inter == 0:
        return 0, 0.0, 0.0
    union = len(a) + len(b) - inter
    iou = inter / max(union, 1)
    recall = inter / max(min(len(a), len(b)), 1)
    return inter, float(iou), float(recall)

# ============================================================
# TRACK HELPERS
# ============================================================
def new_track(track_id, obs):
    t = {
        "track_id": track_id,
        "observations": [],
        "frames": set(),
        "voxel_support": defaultdict(int),
        "coarse_label": obs["coarse_label"],
        "first_order": obs["order_pos"],
        "last_order": obs["order_pos"],
    }
    add_obs(t, obs)
    return t


def add_obs(track, obs):
    track["observations"].append(obs)
    track["frames"].add(obs["frame_index"])
    track["first_order"] = min(track["first_order"], obs["order_pos"])
    track["last_order"] = max(track["last_order"], obs["order_pos"])
    for vid in obs["voxel_set"]:
        track["voxel_support"][vid] += 1


def track_union(track):
    return set(track["voxel_support"].keys())


def track_core(track):
    n = len(track["observations"])
    if n <= 2:
        return track_union(track)
    need = max(1, int(math.ceil(TRACK_CORE_SUPPORT_FRACTION * n)))
    core = {vid for vid, c in track["voxel_support"].items() if c >= need}
    return core if core else track_union(track)


def recent_obs(track):
    return track["observations"][-RECENT_OBSERVATION_WINDOW:]


def sampled_history(track):
    obs = track["observations"]
    if len(obs) <= MAX_HISTORICAL_OBSERVATIONS_FOR_MATCH:
        return obs
    ids = np.linspace(0, len(obs)-1, MAX_HISTORICAL_OBSERVATIONS_FOR_MATCH).astype(np.int32)
    return [obs[i] for i in ids]


def best_obs_overlap(obs, refs):
    best = (0, 0.0, 0.0)
    for ref in refs:
        cur = overlap(obs["voxel_set"], ref["voxel_set"])
        if cur[2] > best[2] or (abs(cur[2]-best[2]) < 1e-12 and cur[1] > best[1]):
            best = cur
    return best


def global_centroid(track, voxel_points):
    ids = np.asarray(list(track_union(track)), np.int32)
    return voxel_points[ids].mean(axis=0)


def recent_centroid_distance(obs, track, voxel_size):
    refs = recent_obs(track)
    if not refs:
        return np.inf
    return min(np.linalg.norm(obs["centroid"] - r["centroid"]) / max(voxel_size, 1e-12) for r in refs)


def cscore(distance):
    if not np.isfinite(distance) or distance >= TRACK_MAX_CENTROID_DISTANCE_VOXELS:
        return 0.0
    x = distance / TRACK_MAX_CENTROID_DISTANCE_VOXELS
    return float(math.exp(-2.0 * x * x))


def match_score(track, obs, voxel_points, voxel_size):
    if obs["frame_index"] in track["frames"]:
        return None
    if REQUIRE_SAME_COARSE_COMPONENT and track["coarse_label"] >= 0 and obs["coarse_label"] >= 0 and track["coarse_label"] != obs["coarse_label"]:
        return None

    ri, rio, rr = best_obs_overlap(obs, recent_obs(track))
    ai, aio, ar = best_obs_overlap(obs, sampled_history(track))
    ci, cio, cr = overlap(obs["voxel_set"], track_core(track))
    ui, uio, ur = overlap(obs["voxel_set"], track_union(track))

    if max(ri, ai, ci, ui) < TRACK_MIN_INTERSECTION:
        return None
    if max(rr, ar, cr, ur) < TRACK_MIN_ANY_RECALL and max(rio, aio, cio, uio) < TRACK_MIN_ANY_IOU:
        return None

    rd = recent_centroid_distance(obs, track, voxel_size)
    gd = np.linalg.norm(obs["centroid"] - global_centroid(track, voxel_points)) / max(voxel_size, 1e-12)
    if min(rd, gd) > TRACK_MAX_CENTROID_DISTANCE_VOXELS:
        return None

    score = (
        W_RECENT_RECALL * rr + W_RECENT_IOU * rio +
        W_ANY_RECALL * ar + W_ANY_IOU * aio +
        W_CORE_RECALL * cr + W_UNION_RECALL * ur +
        W_RECENT_CENTROID * cscore(rd) + W_GLOBAL_CENTROID * cscore(gd)
    )

    gap = obs["order_pos"] - track["last_order"]
    minimum = TRACK_MIN_ASSIGN_SCORE
    if gap > STALE_TRACK_GAP:
        minimum = max(minimum, STALE_TRACK_MIN_ASSIGN_SCORE)
        if max(rr, ar, cr, ur) < STALE_TRACK_MIN_RECALL:
            return None
    if score < minimum:
        return None

    return {
        "score": float(score), "recent_recall": rr, "recent_iou": rio,
        "any_recall": ar, "any_iou": aio, "core_recall": cr,
        "union_recall": ur, "recent_distance_vox": float(rd),
        "global_distance_vox": float(gd), "frame_gap": int(gap),
    }

# ============================================================
# FRAME OBSERVATIONS
# ============================================================
def frame_observations(cam_idx, order_pos, image_path, cameras, voxel_points, coarse):
    jp = INSTANCE_JSON_DIR / f"{image_path.stem}.json"
    if not jp.exists():
        return []
    with open(jp, "r", encoding="utf-8") as f:
        data = json.load(f)

    width = int(cameras.width[cam_idx].item())
    height = int(cameras.height[cam_idx].item())
    fx = float(cameras.fx[cam_idx].item())
    fy = float(cameras.fy[cam_idx].item())
    cx = float(cameras.cx[cam_idx].item())
    cy = float(cameras.cy[cam_idx].item())
    c2w34 = cameras.camera_to_worlds[cam_idx].detach().cpu().numpy()
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :4] = c2w34
    vids, ui, vi = visible_projection(voxel_points, width, height, fx, fy, cx, cy, c2w)
    if len(vids) == 0:
        return []

    provisional = []
    for item in data.get("instances", []):
        lid = int(item["local_instance_id"])
        conf = float(item["confidence"])
        if conf < INSTANCE_MIN_CONFIDENCE:
            continue
        mp = find_mask(image_path.stem, lid)
        if mp is None:
            continue
        mask = load_mask(mp, width, height)
        hit = mask[vi, ui] > 0
        obs_vox = np.unique(vids[hit]).astype(np.int32)
        if len(obs_vox) < MIN_OBSERVATION_VOXELS:
            continue
        provisional.append({
            "frame_index": cam_idx, "order_pos": order_pos, "frame_name": image_path.name,
            "local_instance_id": lid, "confidence": conf, "voxel_ids": obs_vox,
        })

    if REMOVE_SAME_FRAME_AMBIGUOUS_VOXELS and len(provisional) > 1:
        claims = np.zeros(len(voxel_points), np.uint16)
        for o in provisional:
            claims[o["voxel_ids"]] += 1
        for o in provisional:
            ids = o["voxel_ids"]
            o["voxel_ids"] = ids[claims[ids] == 1]

    final = []
    for o in provisional:
        ids = o["voxel_ids"]
        if len(ids) < MIN_OBSERVATION_VOXELS:
            continue
        lab, frac = dominant_coarse(ids, coarse)
        if lab >= 0 and frac < MIN_DOMINANT_COARSE_FRACTION:
            continue
        o["voxel_set"] = set(ids.tolist())
        o["centroid"] = voxel_points[ids].mean(axis=0)
        o["coarse_label"] = lab
        o["coarse_fraction"] = frac
        final.append(o)
    return final

# ============================================================
# TRACK STITCHING
# ============================================================
def intervals_overlap(a, b):
    return not (a["last_order"] < b["first_order"] or b["last_order"] < a["first_order"])


def stitch_score(a, b, voxel_points, voxel_size):
    if STITCH_REQUIRE_DISJOINT_FRAME_SETS and (a["frames"] & b["frames"]):
        return None
    if REQUIRE_SAME_COARSE_COMPONENT and a["coarse_label"] >= 0 and b["coarse_label"] >= 0 and a["coarse_label"] != b["coarse_label"]:
        return None

    inter_u, iou_u, rec_u = overlap(track_union(a), track_union(b))
    inter_c, iou_c, rec_c = overlap(track_core(a), track_core(b))
    small, large = (a, b) if len(a["observations"]) <= len(b["observations"]) else (b, a)
    hist = sampled_history(large)
    best_i, best_iou, best_rec = 0, 0.0, 0.0
    for obs in small["observations"]:
        cur = best_obs_overlap(obs, hist)
        if cur[2] > best_rec:
            best_i, best_iou, best_rec = cur

    if max(inter_u, inter_c, best_i) < STITCH_MIN_INTERSECTION:
        return None
    if max(rec_u, rec_c, best_rec) < STITCH_MIN_RECALL:
        return None
    if max(iou_u, iou_c, best_iou) < STITCH_MIN_IOU:
        return None

    cd = np.linalg.norm(global_centroid(a, voxel_points) - global_centroid(b, voxel_points)) / max(voxel_size, 1e-12)
    if cd > STITCH_MAX_CENTROID_DISTANCE_VOXELS:
        return None
    cc = max(0.0, 1.0 - cd / STITCH_MAX_CENTROID_DISTANCE_VOXELS)
    score = 0.40*best_rec + 0.15*best_iou + 0.20*rec_u + 0.10*rec_c + 0.15*cc
    minimum = STITCH_OVERLAPPING_INTERVAL_MIN_SCORE if intervals_overlap(a, b) else STITCH_MIN_SCORE
    if score < minimum:
        return None
    return {"score": float(score), "best_obs_recall": best_rec, "best_obs_iou": best_iou,
            "union_recall": rec_u, "core_recall": rec_c, "centroid_distance_vox": float(cd),
            "overlapping_interval": int(intervals_overlap(a, b))}


def merge_into(target, source):
    for obs in source["observations"]:
        add_obs(target, obs)

# ============================================================
# MAIN
# ============================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rgb_config = resolve_rgb_config()
    for p in (POD_PLY, INDIVIDUAL_MASK_DIR, INSTANCE_JSON_DIR):
        if not p.exists():
            raise FileNotFoundError(p)

    print("="*72)
    print("MASK R-CNN SEQUENTIAL HUNGARIAN 3D POD TRACKING")
    print("="*72)
    print("Input cloud:", POD_PLY)
    print("RGB config:", rgb_config)

    pcd = o3d.io.read_point_cloud(str(POD_PLY))
    full_points = np.asarray(pcd.points).copy()
    full_colors = np.asarray(pcd.colors).copy() if pcd.has_colors() else None
    if len(full_points) == 0:
        raise RuntimeError("Empty input cloud")

    scene_scale = float(np.linalg.norm(full_points.max(0) - full_points.min(0)))
    voxel_size = scene_scale * VOXEL_FRAC
    coarse_eps = scene_scale * COARSE_EPS_FRAC
    voxel_points, voxel_colors, full_to_voxel = voxelize(full_points, full_colors, voxel_size)
    nvox = len(voxel_points)
    coarse = coarse_labels_for(voxel_points, coarse_eps)
    coarse_count = int(coarse.max()) + 1 if np.any(coarse >= 0) else 0

    print(f"Full points: {len(full_points):,}")
    print(f"Voxel points: {nvox:,}")
    print(f"Voxel size: {voxel_size:.6g}")
    print(f"Coarse safety components: {coarse_count}")

    _, pipeline, _, _ = eval_setup(rgb_config, test_mode="val")
    dm = pipeline.datamanager
    cameras = optimized_training_cameras(pipeline)
    image_files = [Path(p) for p in dm.train_dataset.image_filenames]
    camera_order = sorted(range(len(image_files)), key=lambda i: natural_key(image_files[i]))[::VIEW_STRIDE]

    tracks = []
    all_obs = []
    assignment_rows = []
    next_track_id = 0

    print("\n" + "="*72)
    print("SEQUENTIAL HUNGARIAN ASSOCIATION")
    print("="*72)

    for order_pos, cam_idx in enumerate(camera_order):
        image_path = image_files[cam_idx]
        obs_list = frame_observations(cam_idx, order_pos, image_path, cameras, voxel_points, coarse)
        for obs in obs_list:
            obs["observation_id"] = len(all_obs)
            all_obs.append(obs)
        if not obs_list:
            continue

        if not tracks:
            for obs in obs_list:
                tracks.append(new_track(next_track_id, obs))
                assignment_rows.append({"frame": image_path.name, "observation_id": obs["observation_id"],
                                        "local_instance_id": obs["local_instance_id"], "track_id": next_track_id,
                                        "action": "new_track", "score": "", "recent_recall": "", "any_recall": "",
                                        "core_recall": "", "union_recall": "", "recent_distance_vox": "", "frame_gap": ""})
                next_track_id += 1
            continue

        nt, no = len(tracks), len(obs_list)
        scores = np.full((nt, no), -np.inf, np.float64)
        details = {}
        for ti, track in enumerate(tracks):
            for oi, obs in enumerate(obs_list):
                result = match_score(track, obs, voxel_points, voxel_size)
                if result is not None:
                    scores[ti, oi] = result["score"]
                    details[(ti, oi)] = result

        cost = np.full((nt, no), HUNGARIAN_INVALID_COST, np.float64)
        valid = np.isfinite(scores)
        cost[valid] = 1.0 - scores[valid]
        matched_obs = set()

        if np.any(valid):
            rows, cols = linear_sum_assignment(cost)
            for ti, oi in zip(rows.tolist(), cols.tolist()):
                if not np.isfinite(scores[ti, oi]):
                    continue
                col_scores = scores[:, oi]
                finite = np.sort(col_scores[np.isfinite(col_scores)])[::-1]
                if len(finite) > 1 and finite[0] / max(finite[1], 1e-12) < TRACK_BEST_SECOND_MARGIN:
                    continue
                obs = obs_list[oi]
                track = tracks[ti]
                result = details[(ti, oi)]
                add_obs(track, obs)
                matched_obs.add(oi)
                assignment_rows.append({"frame": image_path.name, "observation_id": obs["observation_id"],
                                        "local_instance_id": obs["local_instance_id"], "track_id": track["track_id"],
                                        "action": "hungarian_match", "score": result["score"],
                                        "recent_recall": result["recent_recall"], "any_recall": result["any_recall"],
                                        "core_recall": result["core_recall"], "union_recall": result["union_recall"],
                                        "recent_distance_vox": result["recent_distance_vox"], "frame_gap": result["frame_gap"]})

        for oi, obs in enumerate(obs_list):
            if oi in matched_obs:
                continue
            tracks.append(new_track(next_track_id, obs))
            assignment_rows.append({"frame": image_path.name, "observation_id": obs["observation_id"],
                                    "local_instance_id": obs["local_instance_id"], "track_id": next_track_id,
                                    "action": "new_track", "score": "", "recent_recall": "", "any_recall": "",
                                    "core_recall": "", "union_recall": "", "recent_distance_vox": "", "frame_gap": ""})
            next_track_id += 1

        if order_pos % 10 == 0 or order_pos == len(camera_order)-1:
            print(f"[{order_pos+1}/{len(camera_order)}] {image_path.name}: {len(obs_list)} obs | {len(tracks)} tracks")

    tracks_after_sequential = len(tracks)
    print("Tracks after sequential pass:", tracks_after_sequential)

    # Conservative stitching
    stitch_rows = []
    if ENABLE_TRACK_STITCHING:
        print("\n" + "="*72)
        print("CONSERVATIVE FRAGMENT STITCHING")
        print("="*72)
        for rnd in range(MAX_STITCH_ROUNDS):
            candidates = []
            for i in range(len(tracks)):
                for j in range(i+1, len(tracks)):
                    result = stitch_score(tracks[i], tracks[j], voxel_points, voxel_size)
                    if result is not None:
                        candidates.append((result["score"], i, j, result))
            if not candidates:
                break
            candidates.sort(reverse=True, key=lambda x: x[0])
            used, selected = set(), []
            for cand in candidates:
                _, i, j, _ = cand
                if i in used or j in used:
                    continue
                selected.append(cand); used.add(i); used.add(j)
            if not selected:
                break
            removed = set()
            for score, i, j, result in selected:
                if i in removed or j in removed:
                    continue
                stitch_rows.append({"round": rnd+1, "track_a": tracks[i]["track_id"], "track_b": tracks[j]["track_id"],
                                    "score": score, "best_obs_recall": result["best_obs_recall"],
                                    "best_obs_iou": result["best_obs_iou"], "union_recall": result["union_recall"],
                                    "core_recall": result["core_recall"], "centroid_distance_vox": result["centroid_distance_vox"],
                                    "overlapping_interval": result["overlapping_interval"]})
                merge_into(tracks[i], tracks[j]); removed.add(j)
            tracks = [t for idx, t in enumerate(tracks) if idx not in removed]
            print(f"Round {rnd+1}: {len(removed)} merges | {len(tracks)} tracks")
            if not removed:
                break

    valid_tracks = []
    for t in tracks:
        if len(t["frames"]) < MIN_TRACK_VIEWS: continue
        if len(t["observations"]) < MIN_TRACK_OBSERVATIONS: continue
        if len(track_union(t)) < MIN_FINAL_POD_VOXELS: continue
        valid_tracks.append(t)
    print("Valid global pod tracks before voxel voting:", len(valid_tracks))
    if not valid_tracks:
        raise RuntimeError("No valid tracks")

    # Voxel voting
    voxel_candidates = defaultdict(lambda: defaultdict(float))
    for label, t in enumerate(valid_tracks, start=1):
        for obs in t["observations"]:
            w = max(obs["confidence"], 1e-6) ** VOTE_CONFIDENCE_POWER
            for vid in obs["voxel_set"]:
                voxel_candidates[vid][label] += w

    labels = np.full(nvox, -1, np.int32)
    confidence = np.zeros(nvox, np.float32)
    for vid, cmap in voxel_candidates.items():
        candidates = sorted(cmap.items(), key=lambda x: x[1], reverse=True)
        best_lab, best = candidates[0]
        second = candidates[1][1] if len(candidates) > 1 else 0.0
        if best < VOXEL_MIN_WINNING_WEIGHT:
            continue
        if second > 0 and best / max(second, 1e-12) < VOXEL_WINNER_MARGIN:
            continue
        labels[vid] = best_lab
        confidence[vid] = best / max(best + second, 1e-12)

    direct = int(np.count_nonzero(labels > 0))
    print(f"Directly labeled voxels: {direct:,}/{nvox:,}")

    # Local fill
    filled = 0
    if ENABLE_LOCAL_FILL and direct > 0:
        tree = cKDTree(voxel_points)
        for vid in np.flatnonzero(labels < 0).tolist():
            dists, nbrs = tree.query(voxel_points[vid], k=min(FILL_K+1, nvox))
            votes = []
            for d, nb in zip(np.atleast_1d(dists)[1:], np.atleast_1d(nbrs)[1:]):
                if d > FILL_MAX_DISTANCE_VOXELS * voxel_size: continue
                lab = labels[nb]
                if lab <= 0: continue
                if coarse[vid] >= 0 and coarse[nb] >= 0 and coarse[vid] != coarse[nb]: continue
                votes.append(int(lab))
            if not votes: continue
            lab, cnt = Counter(votes).most_common(1)[0]
            agree = cnt / len(votes)
            if agree >= FILL_MIN_AGREEMENT:
                labels[vid] = lab; confidence[vid] = agree; filled += 1
    print("Locally filled voxels:", filled)

    # Remove tiny final labels and renumber
    survivors = []
    for lab in sorted(np.unique(labels[labels > 0]).tolist()):
        if np.count_nonzero(labels == lab) >= MIN_FINAL_POD_VOXELS:
            survivors.append(lab)
    remap = {old: new for new, old in enumerate(survivors, start=1)}
    final_labels = np.full_like(labels, -1)
    for old, new in remap.items():
        final_labels[labels == old] = new
    labels = final_labels
    final_count = len(survivors)
    print("\n" + "="*72)
    print("FINAL POD COUNT:", final_count)
    print("="*72)
    if final_count == 0:
        raise RuntimeError("No final pods")

    full_labels = labels[full_to_voxel]

    # Outputs
    vcolors = np.tile(np.asarray(NOISE_COLOR), (nvox, 1))
    fcolors = np.tile(np.asarray(NOISE_COLOR), (len(full_points), 1))
    for pid in range(1, final_count+1):
        c = np.asarray(color_for(pid))
        vcolors[labels == pid] = c
        fcolors[full_labels == pid] = c

    voxel_ply = OUT_DIR / f"pod_instances_voxel_count_{final_count}.ply"
    full_ply = OUT_DIR / f"pod_instances_fullres_count_{final_count}.ply"
    conf_ply = OUT_DIR / "voxel_assignment_confidence.ply"
    o3d.io.write_point_cloud(str(voxel_ply), make_pcd(voxel_points, vcolors))
    o3d.io.write_point_cloud(str(full_ply), make_pcd(full_points, fcolors))
    o3d.io.write_point_cloud(str(conf_ply), make_pcd(voxel_points, np.repeat(np.clip(confidence[:, None], 0, 1), 3, axis=1)))

    if SAVE_INDIVIDUAL_RGB_PODS and full_colors is not None:
        d = OUT_DIR / "individual_pods_rgb"; d.mkdir(parents=True, exist_ok=True)
        for pid in range(1, final_count+1):
            ids = np.flatnonzero(full_labels == pid)
            if len(ids):
                o3d.io.write_point_cloud(str(d / f"pod_{pid:03d}.ply"), make_pcd(full_points[ids], full_colors[ids]))

    if assignment_rows:
        with open(OUT_DIR / "01_hungarian_assignments.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=assignment_rows[0].keys()); w.writeheader(); w.writerows(assignment_rows)
    if stitch_rows:
        with open(OUT_DIR / "02_track_stitching.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=stitch_rows[0].keys()); w.writeheader(); w.writerows(stitch_rows)

    pod_rows = []
    for pid in range(1, final_count+1):
        ids = np.flatnonzero(labels == pid); pts = voxel_points[ids]; centroid = pts.mean(0); ext = pts.max(0)-pts.min(0)
        pod_rows.append({"pod_id": pid, "voxel_points": len(ids), "centroid_x": centroid[0], "centroid_y": centroid[1],
                         "centroid_z": centroid[2], "bbox_diag": float(np.linalg.norm(ext))})
    with open(OUT_DIR / "pod_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pod_rows[0].keys()); w.writeheader(); w.writerows(pod_rows)

    summary = {
        "full_points": len(full_points), "voxel_points": nvox, "coarse_components": coarse_count,
        "usable_observations": len(all_obs), "tracks_after_sequential_pass": tracks_after_sequential,
        "stitch_merges": len(stitch_rows), "tracks_after_stitching": len(tracks),
        "valid_tracks_before_voxel_voting": len(valid_tracks), "directly_labeled_voxels": direct,
        "directly_labeled_fraction": direct/max(nvox, 1), "locally_filled_voxels": filled,
        "final_count": final_count,
    }
    with open(OUT_DIR / "run_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary.keys()); w.writeheader(); w.writerow(summary)

    print("\nOutputs:")
    print(" ", voxel_ply)
    print(" ", full_ply)
    print(" ", conf_ply)
    print(" ", OUT_DIR / "run_summary.csv")


if __name__ == "__main__":
    main()













