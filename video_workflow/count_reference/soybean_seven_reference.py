#!/usr/bin/env python3
"""Full-image soybean instance segmentation without input resizing.

Requires torch, torchvision, numpy and Pillow in the existing Trinity environment.
"""
import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

VIEWS = ("1", "2", "3", "8.18-1", "8.18-2", "frame_00042", "frame_00073")


def annotations(data, stem):
    path = data / f"{stem}.json"
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    image_path = data / f"{stem}.png"
    with Image.open(image_path) as image:
        size = image.size
    if size != (record["imageWidth"], record["imageHeight"]):
        raise ValueError(f"Dimensions disagree for {stem}")
    instances = {}
    for index, shape in enumerate(record["shapes"]):
        if str(shape["label"]) != "1" or shape.get("shape_type") != "polygon":
            raise ValueError(f"Unexpected shape in {path}")
        polygon = [tuple(map(float, point)) for point in shape["points"]]
        if len(polygon) < 3 or not all(math.isfinite(v) for point in polygon for v in point):
            raise ValueError(f"Invalid polygon in {path}")
        if any(x < 0 or y < 0 or x > size[0] or y > size[1] for x, y in polygon):
            raise ValueError(f"Polygon outside image in {path}")
        group_id = shape.get("group_id")
        if group_id is None:
            key = ("ungrouped", index)
        elif isinstance(group_id, (int, str)) and not isinstance(group_id, bool) and str(group_id).strip():
            key = ("group", str(group_id).strip())
        else:
            raise ValueError(f"Invalid group_id {group_id!r} in {path}")
        instances.setdefault(key, []).append(polygon)
    return image_path, size, list(instances.values())


def rasterize_instance(size, polygons):
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        draw.polygon(polygon, fill=1)
    return mask


def sample(view, augment, torch):
    path, size, polygons = view
    with Image.open(path) as source:
        image = source.convert("RGB")
    flip = augment and random.random() < 0.5
    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if augment:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        image = ImageEnhance.Color(image).enhance(random.uniform(0.9, 1.1))
    masks, boxes = [], []
    for instance in polygons:
        mask = rasterize_instance(size, instance)
        if flip:
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        box = mask.getbbox()
        if box is None:
            raise ValueError(f"Empty pod polygon in {path}")
        boxes.append(box)
        masks.append(np.asarray(mask))
    image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)
    target = {
        "masks": torch.from_numpy(np.stack(masks) if masks else
                                 np.zeros((0, size[1], size[0]), np.uint8)),
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.ones(len(boxes), dtype=torch.int64),
    }
    return image_tensor, target


def build_model(pretrained):
    import torch
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    from torchvision.models.detection.transform import GeneralizedRCNNTransform
    from torchvision.ops import MultiScaleRoIAlign
    from torchvision.ops.misc import FrozenBatchNorm2d

    class NativeTransform(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            # Same input pixel scale in training and evaluation.
            return image, target

        def postprocess(self, result, image_shapes, original_image_sizes):
            # Keep per-ROI probability masks compact on GPU.
            # Full-resolution pasting happens one mask at a time on CPU.
            for observed, original in zip(image_shapes, original_image_sizes):
                if tuple(observed) != tuple(original):
                    raise RuntimeError(f"Unexpected image resize: {original} -> {observed}")
            return result

    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn(
        weights=weights, weights_backbone=None, box_detections_per_img=150,
        box_score_thresh=0.05,
    )

    def freeze_batchnorm(module):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.BatchNorm2d):
                frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
                frozen.weight.data.copy_(child.weight.data)
                frozen.bias.data.copy_(child.bias.data)
                frozen.running_mean.copy_(child.running_mean)
                frozen.running_var.copy_(child.running_var)
                setattr(module, name, frozen)
            else:
                freeze_batchnorm(child)

    freeze_batchnorm(model)
    old = model.transform
    model.transform = NativeTransform(
        min_size=1, max_size=100000,
        image_mean=old.image_mean, image_std=old.image_std,
        size_divisible=32,
    )
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 2)
    heads.mask_predictor = MaskRCNNPredictor(heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    # RoIAlign 28x28 followed by the predictor's 2x upsampling gives 56x56 masks.
    heads.mask_roi_pool = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"], output_size=28, sampling_ratio=2
    )
    model.backbone.requires_grad_(False)
    model.backbone.body.layer4.requires_grad_(True)
    model.backbone.fpn.requires_grad_(True)
    return model


def overlap(prediction, target):
    # Both masks are stored only within their nonzero bounding rectangle.
    a, amask = prediction
    b, bmask = target
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if left >= right or top >= bottom:
        return 0.0
    count = np.count_nonzero(
        amask[top-a[1]:bottom-a[1], left-a[0]:right-a[0]]
        & bmask[top-b[1]:bottom-b[1], left-b[0]:right-b[0]]
    )
    return count / (np.count_nonzero(amask) + np.count_nonzero(bmask) - count)


def ground_truth(view):
    _, size, polygons = view
    instances = []
    for instance in polygons:
        image = rasterize_instance(size, instance)
        box = image.getbbox()
        instances.append((box, np.asarray(image.crop(box), dtype=bool)))
    return instances


def score_masks(predictions, truth):
    result = {}
    for threshold in (0.25, 0.5):
        remaining = list(truth)
        matched = 0
        for _, prediction in predictions:
            if not remaining:
                break
            values = [overlap(prediction, item) for item in remaining]
            best = int(np.argmax(values))
            if values[best] >= threshold:
                matched += 1
                remaining.pop(best)
        total = len(predictions)
        denom = total + len(truth)
        result[f"{threshold:.2f}"] = {
            "matched": matched, "false_positives": total-matched,
            "missed": len(truth)-matched,
            "precision": matched/total if total else 0,
            "recall": matched/len(truth) if truth else 0,
            "f1": 2*matched/denom if denom else 0,
        }
    return result


def infer(model, view, threshold, torch):
    from torchvision.models.detection.roi_heads import paste_masks_in_image
    path, size, _ = view
    with Image.open(path) as source:
        array = np.array(source.convert("RGB"))
    image = torch.from_numpy(array).permute(2, 0, 1).float().div_(255).cuda()
    model.eval()
    # Float32 evaluation avoids making the resolution comparison depend on AMP.
    with torch.inference_mode():
        result = model([image])[0]
        keep = result["scores"] >= threshold
        masks = result["masks"][keep].float().cpu()
        boxes = result["boxes"][keep].float().cpu()
        scores = result["scores"][keep].float().cpu().tolist()
    del result, image
    instances = []
    for index, score in enumerate(scores):
        full = paste_masks_in_image(
            masks[index:index+1], boxes[index:index+1], (size[1], size[0])
        )[0, 0] >= 0.5
        ys, xs = torch.where(full)
        if not xs.numel():
            continue
        bounds = (int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1)
        x0, y0, x1, y1 = bounds
        instances.append((score, (bounds, full[y0:y1, x0:x1].numpy().copy())))
    return sorted(instances, key=lambda item: item[0], reverse=True)


def atomic_save(torch, value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "preflight", "train", "predict"))
    parser.add_argument("--data", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("runs/full_resolution"))
    parser.add_argument("--holdout", choices=VIEWS, default="8.18-2")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--min-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not 1 <= args.min_epochs <= args.epochs or args.repeats < 1 or args.patience < 1:
        parser.error("Require 1 <= min-epochs <= epochs and positive repeats/patience")
    if not 0 <= args.score <= 1:
        parser.error("--score must be in [0, 1]")
    views = {stem: annotations(args.data, stem) for stem in VIEWS}
    for stem, (_, size, polygons) in views.items():
        print(f"DATA {stem}: original={size} pods={len(polygons)}", flush=True)
    if args.mode == "check":
        return
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Submit the Slurm launcher.")
    if args.mode == "predict" and not args.checkpoint:
        parser.error("predict requires --checkpoint")
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"GPU {torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    model = build_model(args.mode != "predict").cuda()

    # Verify normalization and padding preserve the actual unpadded image shape.
    first = views["3"]
    image, target = sample(first, False, torch)
    with torch.no_grad():
        transformed, _ = model.transform([image.cuda()])
    observed = tuple(transformed.image_sizes[0])
    expected = (first[1][1], first[1][0])
    if observed != expected:
        raise RuntimeError(f"Input resized: {expected} -> {observed}")
    print(f"PREPROCESS original={expected} model={observed} "
          f"padded_batch={tuple(transformed.tensors.shape)} mask_logits=56x56", flush=True)
    del transformed, image, target

    def evaluate(export=False):
        predictions = infer(model, views[args.holdout], args.score, torch)
        metrics = score_masks(predictions, ground_truth(views[args.holdout]))
        if export:
            folder = args.out / "predictions"
            folder.mkdir(exist_ok=False)
            manifest = []
            view = views[args.holdout]
            for index, (confidence, (box, mask)) in enumerate(predictions, 1):
                canvas = Image.new("L", view[1])
                canvas.paste(Image.fromarray(mask.astype(np.uint8)*255), box[:2])
                name = f"pod_{index:03d}.png"
                canvas.save(folder / name)
                manifest.append({"mask": name, "score": confidence, "bbox_xyxy": box})
            (folder / "instances.json").write_text(json.dumps({
                "image": str(view[0]), "metrics": metrics, "instances": manifest,
            }, indent=2))
        return metrics

    if args.mode == "predict":
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        args.out.mkdir(parents=True, exist_ok=False)
        print("RESULT", json.dumps(evaluate(export=True)), flush=True)
        return

    groups = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 2e-5},
        {"params": [p for name, p in model.named_parameters()
                    if p.requires_grad and not name.startswith("backbone.")], "lr": 1e-4},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    try:
        scaler = torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler()

    def train_step(stem):
        model.train()
        image, target = sample(views[stem], True, torch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            losses = model([image.cuda()], [{key: val.cuda() for key, val in target.items()}])
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
        scaler.step(optimizer)
        scaler.update()
        return float(loss.detach())

    if args.mode == "preflight":
        print(f"PREFLIGHT training loss={train_step('3'):.4f}", flush=True)
        metrics = evaluate()
        print(f"PREFLIGHT evaluation={json.dumps(metrics)}", flush=True)
        print(f"PREFLIGHT PASSED peak_allocated_GiB="
              f"{torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=False)
    settings = {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()}
    settings.update(tile_size=None, resize=False, mask_resolution=56,
                    backbone_lr=2e-5, heads_lr=1e-4, augmentation="flip, brightness, contrast, color",
                    validation_note="One validation view selects checkpoints. No independent test score.")
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    best_f1, best_epoch = -1.0, 0
    order = random.Random(2026)
    with (args.out / "history.csv").open("w", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "matched", "unmatched", "missed", "f1"])
        for epoch in range(1, args.epochs+1):
            training = [stem for stem in VIEWS if stem != args.holdout] * args.repeats
            order.shuffle(training)
            total_loss = sum(train_step(stem) for stem in training) / len(training)
            print(f"EPOCH {epoch}/{args.epochs} loss={total_loss:.4f}", flush=True)
            # Patience measured in epochs, validation every five epochs.
            if epoch % 5 and epoch != args.epochs:
                continue
            metrics = evaluate()
            counts = metrics["0.50"]
            if counts["f1"] > best_f1:
                best_f1, best_epoch = counts["f1"], epoch
                atomic_save(torch, model.state_dict(), args.out / "best.pt")
                (args.out / "best.json").write_text(json.dumps({
                    "epoch": epoch, "metrics": metrics,
                }, indent=2))
            atomic_save(torch, {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch,
                "best_epoch": best_epoch, "best_f1": best_f1,
                "python_rng": random.getstate(), "order_rng": order.getstate(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "settings": settings,
            }, args.out / "last.pt")
            writer.writerow([epoch, total_loss, counts["matched"], counts["false_positives"],
                             counts["missed"], counts["f1"]])
            print(f"VALIDATION epoch={epoch} {json.dumps(metrics)} "
                  f"best_epoch={best_epoch}", flush=True)
            if epoch >= args.min_epochs and epoch-best_epoch >= args.patience:
                print(f"EARLY STOP epoch={epoch}", flush=True)
                break
    model.load_state_dict(torch.load(args.out / "best.pt", map_location="cpu", weights_only=True))
    print(f"BEST epoch={best_epoch} {json.dumps(evaluate(export=True))}", flush=True)


if __name__ == "__main__":
    main()
