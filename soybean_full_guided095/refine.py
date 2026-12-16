"""Fixed-intrinsic feature-track bundle adjustment initialized from Pi3."""
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

FLIP = np.diag([1., -1., -1.])


def features(source, frames):
    sift = cv2.SIFT_create(nfeatures=2500)
    xy, desc, ks = [], [], []
    for frame in frames:
        path = source / frame["file_path"]
        image = cv2.imread(os.fspath(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read {path}")
        h, w = image.shape
        if (w, h) != (frame["w"], frame["h"]):
            raise ValueError(f"Calibration size differs from {path}")
        scale = min(1., 1200 / max(h, w))
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        nh, nw = image.shape
        keys, descriptors = sift.detectAndCompute(image, None)
        xy.append(np.array([k.pt for k in keys]).reshape(-1, 2))
        desc.append(descriptors)
        ks.append([nw / (2 * np.tan(frame["camera_angle_x"] / 2)),
                   nh / (2 * np.tan(frame["camera_angle_y"] / 2)),
                   nw * frame["cx_p"], nh * frame["cy_p"]])
    return xy, desc, np.array(ks)


def select_pairs(rotations, centers, intrinsics):
    """Keep adjacent views and diversify the remaining budget around camera focus."""
    n = len(centers)
    temporal = {(i, i + gap) for gap in (1, 2, 4, 8) for i in range(n - gap)}
    adjacent = {(i, i + 1) for i in range(n - 1)}
    directions = rotations[:, :, 2]
    projection = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    a = projection.sum(axis=0)
    b = np.einsum("nij,nj->i", projection, centers)
    focus, _, rank, _ = np.linalg.lstsq(a, b, rcond=1e-6)
    offset = focus - centers
    local = np.einsum("nji,nj->ni", rotations, offset)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Bounds on the image coordinates expressed as a fraction of focal length.
        # The principal point and approximate image width/height are recovered
        # from the resized intrinsics, with a margin around the central image.
        normalized = np.abs(local[:, :2] / local[:, 2:3])
        center_limit = .8 * intrinsics[:, 2:] / intrinsics[:, :2]
        visible = (local[:, 2] > 0) & (normalized <= center_limit).all(axis=1)
    lengths = np.linalg.norm(offset, axis=1)
    valid = visible & (lengths > 1e-8)
    rays = offset / np.maximum(lengths[:, None], 1e-8)
    angles = np.rad2deg(np.arccos(np.clip(rays @ rays.T, -1, 1)))
    candidates = []
    if rank == 3:
        for i in range(n):
            for j in range(i + 2, n):
                angle = angles[i, j]
                if valid[i] and valid[j] and 4 <= angle <= 40 and 2 / 3 <= lengths[i] / lengths[j] <= 1.5:
                    candidates.append((abs(angle - 17) / 17, i, j))
    selected = set(adjacent)
    degree = np.zeros(n, dtype=int)
    for i, j in selected:
        degree[i] += 1
        degree[j] += 1
    while candidates and len(selected) < len(temporal):
        k = min(range(len(candidates)), key=lambda k: (
            candidates[k][0] + .15 * (degree[candidates[k][1]] + degree[candidates[k][2]]),
            candidates[k][1], candidates[k][2]))
        _, i, j = candidates.pop(k)
        selected.add((i, j))
        degree[i] += 1
        degree[j] += 1
    guided = len(selected) - len(adjacent)
    for pair in sorted(temporal - selected, key=lambda p: (p[1] - p[0], p[0])):
        if len(selected) == len(temporal):
            break
        selected.add(pair)
    return sorted(selected), {
        "pair_budget": len(temporal), "guided_pairs": guided,
        "new_vs_temporal_pairs": len(selected - temporal),
        "fallback_pairs": len(selected) - len(adjacent) - guided,
    }


def tracks(xy, desc, pairs):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    edges = []
    verified_pairs = 0
    for i, j in pairs:
        first, second = desc[i], desc[j]
        if first is None or len(first) < 2 or second is None or len(second) < 2:
            continue
        rev = {m.queryIdx: m.trainIdx for m in matcher.match(second, first)}
        good = [(m, m.distance / max(n.distance, 1e-9))
                for pair in matcher.knnMatch(first, second, k=2) if len(pair) == 2
                for m, n in [pair] if m.distance < .75 * n.distance
                and rev.get(m.trainIdx) == m.queryIdx]
        if len(good) < 12:
            continue
        a = np.float32([xy[i][m.queryIdx] for m, _ in good])
        b = np.float32([xy[j][m.trainIdx] for m, _ in good])
        matrix, inliers = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, .999)
        if matrix is None or inliers is None:
            continue
        verified = [item for item, keep in zip(good, inliers.ravel()) if keep]
        if len(verified) >= 12:
            verified_pairs += 1
            edges.extend((ratio, (i, m.queryIdx), (j, m.trainIdx))
                         for m, ratio in sorted(verified, key=lambda x: x[1])[:120])
    parent, groups = {}, {}

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    for _, a, b in sorted(edges):
        for node in (a, b):
            if node not in parent:
                parent[node] = node
                groups[node] = {node[0]: node[1]}
        a, b = root(a), root(b)
        if a != b and not groups[a].keys() & groups[b].keys():
            if len(groups[a]) < len(groups[b]):
                a, b = b, a
            parent[b] = a
            groups[a].update(groups.pop(b))
    return sorted((sorted(group.items()) for group in groups.values()), key=lambda g: -len(g)), verified_pairs


def triangulate(groups, xy, ks, rot, centers):
    world_to_camera = rot.transpose(0, 2, 1)
    projections = np.concatenate([world_to_camera, -(world_to_camera @ centers[..., None])], axis=2)
    points, cameras, indices, pixels = [], [], [], []
    for group in groups:
        views, keys = np.array(group).T
        obs = np.array([xy[v][k] for v, k in group])
        norm = (obs - ks[views, 2:]) / ks[views, :2]
        p = projections[views]
        systems = (norm[..., None] * p[:, 2:3] - p[:, :2]).reshape(-1, 4)
        _, _, vt = np.linalg.svd(systems, full_matrices=False)
        if abs(vt[-1, 3]) < 1e-9:
            continue
        point = vt[-1, :3] / vt[-1, 3]
        rays = point - centers[views]
        distances = np.linalg.norm(rays, axis=1)
        if np.min(distances) < 1e-8:
            continue
        rays /= distances[:, None]
        if np.min(rays @ rays.T) > np.cos(np.deg2rad(1)):
            continue
        local = np.einsum("nij,nj->ni", world_to_camera[views], point - centers[views])
        if np.min(local[:, 2]) <= 1e-5:
            continue
        pred = local[:, :2] / local[:, 2:] * ks[views, :2] + ks[views, 2:]
        if np.max(np.linalg.norm(pred - obs, axis=1)) > 18:
            continue
        cameras.extend(views)
        indices.extend([len(points)] * len(obs))
        pixels.extend(obs)
        points.append(point)
        if len(points) == 1800:
            break
    return tuple(map(np.asarray, (points, cameras, indices, pixels)))


def solve(initial_rot, initial_centers, points, views, indices, pixels, ks):
    n = len(initial_centers)
    rotations = Rotation.from_matrix(initial_rot).as_rotvec()
    poses = np.column_stack([rotations, initial_centers])
    free = np.unique(views)
    free = free[free != free[0]]  # One camera fixes the rigid gauge.
    lookup = {v: i for i, v in enumerate(free)}
    nc = 6 * len(free)
    # A weak prior on the camera updates stabilizes scale and weakly observed cameras.
    scale = np.median(np.linalg.norm(initial_centers - np.median(initial_centers, axis=0), axis=1))
    prior = np.array([20., 20., 20., 20./max(scale, 1e-6), 20./max(scale, 1e-6), 20./max(scale, 1e-6)])

    def unpack(x):
        out = poses.copy()
        out[free] = x[:nc].reshape(-1, 6)
        return out, x[nc:].reshape(-1, 3)

    def residual(x):
        camera, xyz = unpack(x)
        r = Rotation.from_rotvec(camera[:, :3]).as_matrix()
        local = np.einsum("nji,nj->ni", r[views], xyz[indices] - camera[views, 3:])
        z = np.maximum(local[:, 2:3], 1e-5)
        pred = local[:, :2] / z * ks[views, :2] + ks[views, 2:]
        return np.r_[(pred - pixels).ravel(), ((camera[free] - poses[free]) * prior).ravel()]

    sparse = lil_matrix((2 * len(views) + nc, nc + points.size), dtype=bool)
    for k, (view, point) in enumerate(zip(views, indices)):
        if view in lookup:
            a = 6 * lookup[view]
            sparse[2*k:2*k+2, a:a+6] = True
        a = nc + 3 * point
        sparse[2*k:2*k+2, a:a+3] = True
    prior_rows = 2 * len(views) + np.arange(nc)
    sparse[prior_rows, np.arange(nc)] = True
    x0 = np.r_[poses[free].ravel(), points.ravel()]
    fit = least_squares(residual, x0, jac_sparsity=sparse.tocsr(),
                        loss="soft_l1", f_scale=2., x_scale="jac", max_nfev=30)
    camera, _ = unpack(fit.x)
    before, after = [float(np.median(np.linalg.norm(residual(x)[:2*len(views)].reshape(-1, 2), axis=1)))
                     for x in (x0, fit.x)]
    if not np.isfinite(after) or after >= before:
        raise ValueError(f"Adjustment did not improve median reprojection residual: {before} -> {after}")
    return (Rotation.from_rotvec(camera[:, :3]).as_matrix(), camera[:, 3:],
            {"median_before_px": before, "median_after_px": after,
             "solver_status": int(fit.status), "evaluations": fit.nfev})


def main(source, work):
    start = time.perf_counter()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    train = json.loads((source / "transforms_train.json").read_text())
    frames = train["frames"]
    ordered = sorted(frames, key=lambda f: f["file_path"])
    matrices = np.array([f["transform_matrix"] for f in ordered])
    rot, centers = matrices[:, :3, :3] @ FLIP, matrices[:, :3, 3]
    xy, desc, ks = features(source, ordered)
    pairs, pairing = select_pairs(rot, centers, ks)
    groups, verified_pairs = tracks(xy, desc, pairs)
    pairing.update(verified_pairs=verified_pairs)
    (work / "pairing.json").write_text(json.dumps(pairing, indent=2))
    points, views, indices, pixels = triangulate(groups, xy, ks, rot, centers)
    support = np.bincount(views.astype(int), minlength=len(frames))
    if len(points) < 30 or np.count_nonzero(support >= 6) < .8 * len(frames):
        raise ValueError(f"Insufficient feature support: {len(points)} tracks; views: {support.tolist()}")
    r, c, audit = solve(rot, centers, points, views, indices, pixels, ks)
    matrices[:, :3, :3] = r @ FLIP
    matrices[:, :3, 3] = c
    poses = {f["file_path"]: pose.tolist() for f, pose in zip(ordered, matrices)}
    target = work / "data"
    target.mkdir()
    for path in source.iterdir():
        if path.name not in {"transforms_train.json", "transforms.json"}:
            (target / path.name).symlink_to(path.resolve(strict=True))
    for filename in ("transforms_train.json", "transforms.json"):
        path = source / filename
        if path.is_file():
            data = json.loads(path.read_text())
            for frame in data["frames"]:
                if frame["file_path"] in poses:
                    frame["transform_matrix"] = poses[frame["file_path"]]
            (target / filename).write_text(json.dumps(data, indent=2))
    audit.update(pairing)
    audit.update(seconds=time.perf_counter()-start, triangulated_tracks=len(points),
                 frame_observation_counts=support.tolist(), total_observations=len(views))
    (work / "ba_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
