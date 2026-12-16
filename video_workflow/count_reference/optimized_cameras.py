"""Recover camera matrices using the same ray correction as the RGB exporter."""

import torch
from nerfstudio.cameras.rays import RayBundle


@torch.no_grad()
def optimized_training_cameras(pipeline):
    cameras = pipeline.datamanager.train_dataset.cameras
    optimizer = pipeline.model.camera_optimizer
    poses = cameras.camera_to_worlds.to(pipeline.device)
    count = len(poses)
    # Probe the three camera-frame basis directions and common origin.
    rays = RayBundle(
        origins=poses[:, :, 3].repeat_interleave(3, dim=0).clone(),
        directions=poses[:, :, :3].transpose(1, 2).reshape(-1, 3).clone(),
        pixel_area=poses.new_ones((3 * count, 1)),
        camera_indices=torch.arange(count, device=poses.device).repeat_interleave(3)[:, None],
    )
    optimizer.apply_to_raybundle(rays)
    origins = rays.origins.reshape(count, 3, 3)
    if not torch.allclose(origins, origins[:, :1].expand_as(origins)):
        raise RuntimeError("Corrected rays do not share one origin per camera")
    rotations = rays.directions.reshape(count, 3, 3).transpose(1, 2)
    corrected = torch.cat((rotations, origins[:, 0, :, None]), dim=-1)
    if not torch.isfinite(corrected).all():
        raise RuntimeError("Invalid optimized camera matrices")
    cameras = cameras.to("cpu")
    cameras.camera_to_worlds = corrected.cpu()
    print(f"Using {count} cameras corrected with the exporter's ray transform", flush=True)
    return cameras
