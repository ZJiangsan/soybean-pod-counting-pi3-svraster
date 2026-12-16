"""Export unrefined Pi3 poses via the Nerfstudio dataparser, without training."""
import json
import math
from pathlib import Path
import sys

import numpy as np
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig


def export(dataset, output):
    parser = NerfstudioDataParserConfig(data=dataset).setup()
    (output / "images").mkdir(parents=True)
    all_frames = []
    for split in ("train", "test"):
        records = parser.get_dataparser_outputs(split=split)
        cameras = records.cameras
        frames = []
        for i, image in enumerate(records.image_filenames):
            name = image.name
            link = output / "images" / name
            link.symlink_to(image.resolve(strict=True))
            width, height = int(cameras.width[i].item()), int(cameras.height[i].item())
            fx, fy = float(cameras.fx[i].item()), float(cameras.fy[i].item())
            cx, cy = float(cameras.cx[i].item()), float(cameras.cy[i].item())
            if min(width, height, fx, fy) <= 0:
                raise ValueError(f"Invalid camera calibration for {image}")
            pose = np.eye(4)
            pose[:3] = cameras.camera_to_worlds[i].detach().cpu().numpy()
            if not np.isfinite(pose).all():
                raise ValueError(f"Invalid camera pose for {image}")
            frames.append(dict(file_path=f"images/{name}", w=width, h=height,
                               transform_matrix=pose.tolist(),
                               camera_angle_x=2 * math.atan(width / (2 * fx)),
                               camera_angle_y=2 * math.atan(height / (2 * fy)),
                               cx_p=cx / width, cy_p=cy / height))
        if not frames:
            raise ValueError(f"Empty {split} split")
        write(output, f"transforms_{split}.json", frames)
        all_frames.extend(frames)
    write(output, "transforms.json", all_frames)


def write(output, filename, frames):
    (output / filename).write_text(json.dumps(dict(camera_model="OPENCV", frames=frames), indent=2))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
