"""Export grouped Mask R-CNN predictions in the reference counter's format."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import soybean_seven_reference as reference
import train_soybean_seven as training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("transforms", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("score", type=float)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training.INPUT_SCALE = checkpoint["settings"].get("input_scale", 1.0)
    model = training.build_model(False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.cuda().eval()
    frames = json.loads(args.transforms.read_text())["frames"]
    paths = [args.transforms.parent / frame["file_path"] for frame in frames]
    if not paths or len({path.stem for path in paths}) != len(paths):
        raise RuntimeError("Expected a nonempty frame list with unique image stems")
    output = args.output
    (output / "json").mkdir(parents=True)
    (output / "combined_binary_masks").mkdir()
    for path in paths:
        with Image.open(path) as image:
            size = image.size
        detections = reference.infer(model, (path, size, []), args.score, torch)
        mask_dir = output / "individual_masks" / path.stem
        mask_dir.mkdir(parents=True)
        union = Image.new("L", size)
        instances = []
        for ident, (score, (box, pixels)) in enumerate(detections, 1):
            patch = Image.fromarray(pixels.astype("uint8") * 255)
            mask = Image.new("L", size)
            mask.paste(patch, box[:2])
            mask.save(mask_dir / f"instance_{ident:03d}_conf_{score:.4f}.png")
            union.paste(255, box, patch)
            instances.append({"local_instance_id": ident, "confidence": score})
        union.save(output / "combined_binary_masks" / f"{path.stem}.png")
        (output / "json" / f"{path.stem}.json").write_text(json.dumps({"instances": instances}))
        print(f"MASK_FRAME {path.stem} {len(instances)}", flush=True)


if __name__ == "__main__":
    main()
