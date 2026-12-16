"""Export a dense annotation PLY from one saved shared-camera SVRaster mesh."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("code", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=int, default=4_000_000)
    parser.add_argument("--radius", type=float, default=.60,
                        help="Crop radius as a fraction of median camera-to-focus distance")
    parser.add_argument("--views", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    if args.points <= 0 or args.radius <= 0:
        parser.error("Point budget and radius must be positive")

    sys.path[:0] = [str(args.code / "pipeline"), str(args.code)]
    from common import focus_from_cameras, write_ply
    from count import project
    from geometry import depth_gate

    def read(path):
        return json.loads(path.read_text())

    geom = args.run / "geometry"
    settings = read(geom / "settings.json")
    frames = read(geom / "camera_manifest.json")["frames"]
    focus, distance, _ = focus_from_cameras(np.array([frame["pose"] for frame in frames]))
    mesh_path = geom / "model/mesh" / f"iter{settings['iterations']:06d}/surface.ply"
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid triangle mesh: {mesh_path}")
    radius = args.radius * distance
    triangles = vertices[faces[np.any(np.linalg.norm(vertices-focus, axis=1)[faces] <= radius, axis=1)]]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    weights = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(weights[:, None], 1e-20)
    if not weights.sum() > 0:
        raise ValueError("No surface area in distance crop")
    probabilities = weights / weights.sum()
    target = max(args.points, 2 * len(vertices))
    rng = np.random.default_rng(0)
    output_parts, color_parts = [], []
    count = 0
    for attempt in range(6):
        n = min(1_000_000, max(250_000, target-count))
        for _ in range((target-count+n-1)//n):
            idx = rng.choice(len(a), n, p=probabilities)
            u, v = rng.random((2, n))
            reflect = u+v > 1
            u[reflect], v[reflect] = 1-u[reflect], 1-v[reflect]
            xyz = (a[idx]+u[:,None]*(b[idx]-a[idx])+v[:,None]*(c[idx]-a[idx])).astype("f4")
            inside = np.linalg.norm(xyz-focus, axis=1) <= radius
            xyz = xyz[inside]
            normal = normals[idx[inside]]
            best = np.full((len(xyz), args.views), np.inf, dtype="f4")
            rgb = np.zeros((len(xyz), args.views, 3), dtype="u1")
            for frame in frames:
                uv, z = project(xyz, frame)
                ii = np.flatnonzero((z > 0) & np.isfinite(uv).all(1)
                                    & (uv >= 0).all(1)
                                    & (uv < [frame["width"], frame["height"]]).all(1))
                if not len(ii):
                    continue
                with np.load(geom / "rendered" / (frame["id"] + ".npz")) as cache:
                    depth = cache["depth"]
                    h, w = depth.shape
                    pixel = np.floor(uv[ii]*[w/frame["width"],h/frame["height"]]).astype(int)
                    x, y = pixel.T
                    d = depth[y,x]
                    err = np.abs(d-z[ii])
                    good = depth_gate(d, cache["expected"][y,x], cache["alpha"][y,x],
                                      settings["alpha_threshold"], distance)
                tolerance = np.maximum(.005 * distance, .01 * d)
                good &= err <= tolerance
                ii = ii[good]
                score = err[good].astype("f4")
                if args.views > 1:
                    ray = np.asarray(frame["pose"])[:3, 3] - xyz[ii]
                    facing = np.abs(np.einsum("ij,ij->i", normal[ii], ray))
                    facing /= np.maximum(np.linalg.norm(ray, axis=1), 1e-12)
                    score = (score / tolerance[good] + .5 * (1-facing)).astype("f4")
                insert = score < best[ii, -1]
                ii, score = ii[insert], score[insert]
                if not len(ii):
                    continue
                x, y = np.floor(uv[ii]).astype(int).T
                with Image.open(frame["source"]) as image:
                    new_colors = np.asarray(image.convert("RGB"))[y, x]
                best[ii, -1] = score
                rgb[ii, -1] = new_colors
                order = np.argsort(best[ii], axis=1, kind="stable")
                best[ii] = np.take_along_axis(best[ii], order, axis=1)
                rgb[ii] = np.take_along_axis(rgb[ii], order[:, :, None], axis=1)
            keep = np.flatnonzero(np.isfinite(best[:, 0]))[:target-count]
            supported = np.isfinite(best[keep])
            colors = rgb[keep, 0].copy()
            for nviews in range(2, args.views + 1):
                select = supported.sum(axis=1) == nviews
                colors[select] = np.rint(np.median(rgb[keep[select], :nviews], axis=1)).astype("u1")
            output_parts.append(xyz[keep])
            color_parts.append(colors)
            count += len(keep)
            print(f"Accepted {count:,}/{target:,} RGB surface samples", flush=True)
            if count >= target:
                break
        if count >= target:
            break
    if count < target:
        raise RuntimeError(f"Only {count:,} depth-supported points for a target of {target:,}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    write_ply(temp, np.concatenate(output_parts), np.concatenate(color_parts))
    os.replace(temp, args.output)
    print(f"EXPORTED {count:,} {args.output}", flush=True)


if __name__ == "__main__":
    main()
