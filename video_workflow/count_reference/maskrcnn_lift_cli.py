#!/usr/bin/env python3
import argparse
from pathlib import Path
import maskrcnn_lift_core as core


def str2bool(s):
    return str(s).lower() in {"1", "true", "yes", "y", "on"}


def vec3(s):
    vals = [float(x) for x in s.split(",")]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("expected x,y,z")
    return tuple(vals)


def main():
    ap = argparse.ArgumentParser(description="Lift Mask R-CNN union masks to fixed RGB Nerfacto point cloud")
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--rgb-config", required=True, type=Path)
    ap.add_argument("--rgb-ply", required=True, type=Path)
    ap.add_argument("--mask-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--output-name", default="pod_points_rgb_full.ply")
    ap.add_argument("--view-stride", type=int, default=1)
    ap.add_argument("--vote-fraction", type=float, default=0.25)
    ap.add_argument("--min-visible-views", type=int, default=2)
    ap.add_argument("--min-positive-votes", type=int, default=1)
    ap.add_argument("--mask-threshold", type=int, default=128)
    ap.add_argument("--use-zbuffer", type=str2bool, default=False)
    ap.add_argument("--use-bbox", type=str2bool, default=False)
    ap.add_argument("--bbox-min", type=vec3, default=(-1e9,-1e9,-1e9))
    ap.add_argument("--bbox-max", type=vec3, default=(1e9,1e9,1e9))
    args = ap.parse_args()

    core.WS = args.workspace
    core.RGB_CONFIG = args.rgb_config
    core.RGB_PLY = args.rgb_ply
    core.MASK_DIR = args.mask_dir
    core.POD_CLOUD_DIR = args.output_dir
    core.POD_PLY = args.output_dir / args.output_name
    core.VIEW_STRIDE = max(1, args.view_stride)
    core.VOTE_FRACTION = args.vote_fraction
    core.MIN_VISIBLE_VIEWS = args.min_visible_views
    core.MIN_POSITIVE_VOTES = args.min_positive_votes
    core.MASK_THRESHOLD = args.mask_threshold
    core.USE_ZBUFFER = args.use_zbuffer
    core.USE_BBOX = args.use_bbox
    core.BBOX_MIN = args.bbox_min
    core.BBOX_MAX = args.bbox_max

    core.main()


if __name__ == "__main__":
    main()
