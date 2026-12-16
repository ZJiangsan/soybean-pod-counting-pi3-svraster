#!/usr/bin/env python3
"""Density-threshold point-cloud exporter for Nerfstudio Nerfacto configs.

Reconstructed for the Linux launcher bundle from the same export logic used by
invnerfseg_finetune_v2.py. Loads a trained config.yml, samples training rays,
keeps samples inside a bounding box whose density exceeds the requested
threshold, and writes an RGB PLY.
"""

import argparse
import types
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.utils.eval_utils import eval_setup


def parse_vec(s):
    return [float(x) for x in s.split(",")] if s else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--output-name", default="point_cloud.ply")
    ap.add_argument("--density-threshold", type=float, default=50.0)
    ap.add_argument("--num-points", type=int, default=2_000_000)
    ap.add_argument("--near", type=float, default=0.01)
    ap.add_argument("--far", type=float, default=1000.0)
    ap.add_argument("--bbox-min", default="-1,-1,-1")
    ap.add_argument("--bbox-max", default="1,1,1")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.load_config}", flush=True)
    _, pipeline, _, _ = eval_setup(args.load_config, test_mode="val")
    model = pipeline.model
    dm = pipeline.datamanager
    device = pipeline.device

    def get_export_outputs(self, rb):
        if hasattr(self, "camera_optimizer") and rb.camera_indices is not None:
            self.camera_optimizer.apply_to_raybundle(rb)
        rs, _, _ = self.proposal_sampler(rb, density_fns=self.density_fns)
        fo = self.field.forward(rs, compute_normals=self.config.predict_normals)
        return {
            "rgb": fo[FieldHeadNames.RGB],
            "point_location": rs.frustums.get_positions(),
            "density": fo[FieldHeadNames.DENSITY][..., 0],
        }

    model.get_export_outputs = types.MethodType(get_export_outputs, model)
    model.eval()

    bmin = torch.tensor(parse_vec(args.bbox_min), device=device)
    bmax = torch.tensor(parse_vec(args.bbox_max), device=device)
    pts_all, col_all = [], []
    total = 0
    empty_batches = 0
    batches = 0
    max_batches = max(1000, args.num_points // 64)

    print(
        f"Exporting density >= {args.density_threshold}, target {args.num_points:,} points, "
        f"bbox={args.bbox_min}..{args.bbox_max}",
        flush=True,
    )

    with torch.no_grad():
        while total < args.num_points and batches < max_batches:
            batches += 1
            rb, _ = dm.next_train(0)
            n = rb.origins.shape[0]
            rb = RayBundle(
                origins=rb.origins.float().to(device),
                directions=rb.directions.float().to(device),
                nears=torch.full((n, 1), args.near, device=device),
                fars=torch.full((n, 1), args.far, device=device),
                pixel_area=rb.pixel_area.float().to(device),
                camera_indices=rb.camera_indices.long().to(device),
            )
            out = model.get_export_outputs(rb)
            p0 = out["point_location"].reshape(-1, 3)
            mbox = ((p0 >= bmin) & (p0 <= bmax)).all(dim=1)
            p = p0[mbox]
            d = out["density"].reshape(-1)[mbox]
            c = out["rgb"].reshape(-1, 3)[mbox]
            keep = d >= args.density_threshold
            nkeep = int(keep.sum())
            if nkeep:
                pts_all.append(p[keep].cpu())
                col_all.append(c[keep].clamp(0, 1).cpu())
                total += nkeep
                empty_batches = 0
                if batches % 50 == 0:
                    print(f"collected {total:,}/{args.num_points:,} points", flush=True)
            else:
                empty_batches += 1
                if empty_batches >= 200:
                    print(
                        "WARNING: 200 consecutive batches produced 0 points; "
                        "lower --density-threshold or widen --bbox.",
                        flush=True,
                    )
                    break

    if not pts_all:
        raise RuntimeError("0 points exported; lower density threshold or widen bbox")

    pts = torch.cat(pts_all, 0).double().numpy()
    cols = torch.cat(col_all, 0).double().numpy()
    if pts.shape[0] > args.num_points:
        sel = np.random.choice(pts.shape[0], args.num_points, replace=False)
        pts, cols = pts[sel], cols[sel]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    out_ply = args.output_dir / args.output_name
    if not o3d.io.write_point_cloud(str(out_ply), pcd):
        raise RuntimeError(f"failed to write {out_ply}")
    print(f"Saved point cloud: {len(pts):,} points -> {out_ply}", flush=True)


if __name__ == "__main__":
    main()
