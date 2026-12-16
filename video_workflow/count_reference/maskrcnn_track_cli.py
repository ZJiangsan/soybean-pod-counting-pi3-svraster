#!/usr/bin/env python3
import argparse, csv
from pathlib import Path
import maskrcnn_track_core as core


def main():
    ap = argparse.ArgumentParser(description="Sequential multiview 3D Mask R-CNN pod tracking/counting")
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--rgb-config", required=True, type=Path)
    ap.add_argument("--pod-ply", required=True, type=Path)
    ap.add_argument("--instance-root", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--instance-min-confidence", type=float, default=0.35)
    ap.add_argument("--view-stride", type=int, default=1)
    args = ap.parse_args()

    core.WS = args.workspace
    core.POD_PLY = args.pod_ply
    core.RGB_CONFIG = args.rgb_config
    core.INSTANCE_ROOT = args.instance_root
    core.INDIVIDUAL_MASK_DIR = args.instance_root / "individual_masks"
    core.INSTANCE_JSON_DIR = args.instance_root / "json"
    core.OUT_DIR = args.output_dir
    core.INSTANCE_MIN_CONFIDENCE = args.instance_min_confidence
    core.VIEW_STRIDE = max(1, args.view_stride)

    core.main()

    summary = core.OUT_DIR / "run_summary.csv"
    if summary.is_file():
        with open(summary, newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f), None)
        if row and row.get("final_count") not in (None, ""):
            print(f"POD_COUNT={int(float(row['final_count']))}", flush=True)


if __name__ == "__main__":
    main()
