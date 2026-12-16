"""Full-frame support and merging on the frozen 0.95 surface."""
from pathlib import Path
import sys
import numpy as np
from association import associate
from cleanup import cleanup, denoise
from common import read, write, sha, focus_from_cameras
from geometry import filter_instances
from owned import collect, qualify
from expand import expand

HERE = Path(__file__).resolve().parent
ALPHA = Path('alphas/alpha_1p0')


def check(src,i,case):
    run=src/str(i)
    work=run/'counting'
    settings=read(work/'settings.json')
    if any(settings.get(k)!=.95 for k in ('bound_scale','bbox_scale','rgb_crop_radius')):
        raise ValueError(f'{run} unexpected reconstruction settings')
    frames=read(work/'camera_manifest.json')['frames']
    root=work/ALPHA
    proj=root/'core_initial/projection'
    for path in [proj/'settings.json',proj/'fused_surface.npz',
                 *(root/d/'counting/assignments.npz' for d in ('core_initial','final')),
                 *(proj/(f['id']+'.npz') for f in frames)]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if [f['id'] for f in frames]!=case['ids']:raise ValueError('Frame mismatch')
    return root,frames


def run(src,out,i,case):
    root,frames=check(src,i,case)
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
    cameras=poses[:,:3,3]
    initial_ids,rows,_=associate(core,xyz,cameras)
    if not np.array_equal(initial_ids,archived):raise ValueError('Initial assignments changed')
    evidence=collect(xyz,initial_ids,core,rows,cameras,frames,voxel,projection)
    from variants import variants,LEVELS,METHODS
    folder=out/'assignments'/case['name']
    folder.mkdir(parents=True,exist_ok=True)
    def evaluate(minimum):
        owned,tracks,_=qualify(xyz,initial_ids,cameras,*evidence,minimum)
        expanded=expand(owned,tracks,full)
        ids,retained,_=filter_instances(xyz,expanded,tracks)
        if minimum==3 and not np.array_equal(ids,expected):raise ValueError('Point assignment mismatch')
        maps,masks,audit=variants(xyz,full,cameras,scale,ids)
        stats={}
        archive={}
        for method in METHODS:
            assignment=maps[method]
            keep=denoise(xyz,assignment,scale)
            count=len(np.unique(assignment[keep]))
            mask_n=0 if method=='none' else len(masks)
            prox_n=len(audit) if method=='original' else sum(int(a.get(method,False)) for a in audit)
            if count!=len(retained)-mask_n-prox_n:raise ValueError('Merge/count mismatch')
            stats[method]=dict(frames=len(frames),min_views=minimum,initial=len(rows),owned=len(tracks),
              before_cleanup=len(retained),mask_merges=mask_n,proximity_merges=prox_n,count=count,
              kept_points=int(keep.sum()))
            archive[method]=np.where(keep,assignment,0).astype(np.int32)
        np.savez_compressed(folder/f'views_{minimum}.npz',**archive)
        print(i,minimum,{k:v['count'] for k,v in stats.items()},flush=True)
        return dict(stats=stats,masks=masks,audit=audit)
    for p in (15,20):
        evaluate(max(3,(len(frames)*p+99)//100))
    return xyz,full,frames,folder
