"""Counting-only temporal subsampling on fixed, previously projected surfaces."""
from pathlib import Path
import sys
import numpy as np
from association import associate
from cleanup import cleanup, denoise
from common import read, write, sha, focus_from_cameras
from geometry import filter_instances
from owned import own
from expand import expand

HERE = Path(__file__).resolve().parent
ALPHA = Path('alphas/alpha_1p0')


def samples(frames):
    # Preserve the original camera order for association. Sample each split in time order.
    groups = []
    for train in (True, False):
        indices = [j for j,f in enumerate(frames) if (f.get('training_index') is not None) == train]
        groups.append(sorted(indices, key=lambda j: frames[j]['id']))
    yield 'all', list(range(len(frames)))
    for shift in (0,1):
        for level, offsets in [('half',{0,2}), ('three_quarters',{0,1,2})]:
            selected = [i for group in groups for pos,i in enumerate(group)
                        if (pos-shift)%4 in offsets]
            yield f'{level}_{shift}', sorted(selected)


def matched_views(guided, full):
    hashes = [sha(Path(f['source'])) for f in full]
    target = {sha(Path(f['source'])):f for f in guided}
    indices = [i for i,h in enumerate(hashes) if h in target]
    if len(indices)!=len(guided) or len(set(hashes[i] for i in indices))!=len(guided):
        raise ValueError('Ambiguous or incomplete match to the guided frames')
    for i in indices:
        if (target[hashes[i]].get('training_index') is None) != (full[i].get('training_index') is None):
            raise ValueError('Frame split changed')
    return indices


def count_route(info, frames, extra):
    root = Path(info['path'])/ALPHA
    initial = root/'core_initial'
    projection = initial/'projection'
    if read(projection/'settings.json')['mode'] != 'svraster_fixed_mesh':
        raise ValueError('Unexpected projection mode')
    poses = np.asarray([np.asarray(f['pose'])[:3,:4] for f in frames])
    scale = .0005*focus_from_cameras(poses)[1]
    with np.load(projection/'fused_surface.npz') as z:
        xyz, voxel = z['points'], float(z['voxel'])
    with np.load(initial/'counting/assignments.npz') as z:
        core, archived = z['labels'], z['assignment']
    with np.load(root/'final/counting/assignments.npz') as z:
        full, expected = z['labels'], z['assignment']
    if full.shape != core.shape or full.shape != (len(xyz),len(frames)):
        raise ValueError('Frame/point arrays disagree')
    results = {}
    for label, indices in [*samples(frames), *extra]:
        views = [frames[i] for i in indices]
        cameras = poses[indices,:3,3]
        dots = core[:,indices]
        visible = full[:,indices]
        initial_ids, rows, _ = associate(dots, xyz, cameras)
        owned, tracks, _ = own(xyz, initial_ids, dots, rows, cameras, views,
                               voxel, projection, True, 32, False)
        expanded = expand(owned, tracks, visible)
        ids, retained, _ = filter_instances(xyz, expanded, tracks)
        cleaned, masks, nearby = cleanup(xyz, visible, cameras, scale, ids)
        keep = denoise(xyz, cleaned, scale)
        count = len(np.unique(cleaned[keep]))
        if label == 'all':
            if not np.array_equal(initial_ids, archived) or not np.array_equal(ids, expected):
                raise ValueError('Full replay did not reproduce saved point assignments')
            if len(retained)!=info['baseline']:
                raise ValueError('Full replay did not reproduce archived counts')
            if keep.any():
                from common import write_ply
                colors = np.random.default_rng(42).integers(40,256,(int(cleaned.max())+1,3),dtype=np.uint8)
                write_ply(Path(info['path'])/'pods_cleaned.ply', xyz[keep], colors[cleaned[keep]], cleaned[keep])
        results[label] = dict(frames=len(views), frame_ids=[f['id'] for f in views],
                              initial=len(rows), owned=len(tracks), before_cleanup=len(retained),
                              mask_merges=len(masks), proximity_merges=len(nearby), count=count)
        print(info['path'],label,len(views),count,flush=True)
    return results


