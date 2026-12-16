"""Prepare full-view COLMAP, preserving the archived split and original mask IDs."""
import sys
from pathlib import Path
import numpy as np
from common import read, write
from benchmark import frames, image_key

HERE = Path(__file__).resolve().parent
SEEDS = Path.home()/'FieldSoybeanVideoRuns/shared_svraster_FcCm1fyM_rgb_trials/multiview'


def source(case):
    folder = Path(case['folder'])
    views = read(folder/'camera_manifest.json')['frames']
    if [f['id'] for f in views] != case['ids']:
        raise ValueError('Full-view manifest differs from the frame experiment')
    return folder, views


def seed_path(case):
    return SEEDS/(case['name']+'__rgb_dense.ply')


def check(cases):
    if len(set(c['name'] for c in cases)) != 28 or len(cases)!=28:
        raise ValueError('Invalid cohort')
    total = 0
    for case in cases:
        folder, views = source(case)
        total += len(views)
        for path in [seed_path(case)]:
            if not path.is_file():
                raise FileNotFoundError(path)
        for f in views:
            for path in [Path(f['source']), folder/'masks/metadata'/(f['id']+'.json'),
                         folder/'masks/instance_ids'/(f['id']+'.png')]:
                if not path.is_file():
                    raise FileNotFoundError(path)
    if total != 2608:
        raise ValueError(total)
    print('Verified 28 full-view manifests and 2608 input frames')


def transform(old, new):
    # Fit a proper similarity from the earlier seed coordinate system to COLMAP.
    x,y = [np.array([np.asarray(f['pose'])[:3,3] for f in views]) for views in (old,new)]
    a,b = x-x.mean(0), y-y.mean(0)
    u,s,v = np.linalg.svd(a.T@b)
    sign = np.array([1,1,np.sign(np.linalg.det(u@v))])
    rotation = (u*sign)@v
    scale = (s@sign)/np.sum(a*a)
    offset = y.mean(0) - scale*x.mean(0)@rotation
    error = np.sqrt(np.sum((scale*a@rotation-b)**2)/np.sum(b*b))
    if not np.isfinite(error) or error > .10:
        raise ValueError(f'Check seed alignment, relative camera RMSE {error}')
    return rotation,scale,offset,float(error)


def finish(case,run):
    import open3d as o3d
    geom = run/'geometry'
    _, old = source(case)
    by_id = frames(geom)
    new = [by_id[f['id']] for f in old]
    if len(by_id)!=len(old) or any(image_key(a)!=image_key(b) for a,b in zip(old,new)):
        raise ValueError('Frame bytes, dimensions or split disagree')
    write(geom/'camera_manifest.json',dict(frames=new))
    write(geom/'settings.json',dict(iterations=20000,resolution_downscale=2,alpha_threshold=.9,
                                   bound_scale=.95,bbox_scale=.95,rgb_crop_radius=.95))
    rot,scale,offset,rmse = transform(old,new)
    cloud = o3d.io.read_point_cloud(str(seed_path(case)))
    if len(cloud.points)<100:
        raise ValueError('Missing seed points')
    # clean.py reads only XYZ. Preserve the original ordering and precision.
    cloud.points = o3d.utility.Vector3dVector(scale*np.asarray(cloud.points)@rot+offset)
    if not o3d.io.write_point_cloud(str(run/'seed.ply'),cloud):
        raise OSError('Seed write failed')
    write(run/'alignment.json',dict(frames=len(new),scale=float(scale),rotation=rot.tolist(),
          offset=offset.tolist(),relative_camera_rmse=rmse,seed=str(seed_path(case))))



GUIDED=Path.home()/'FieldSoybeanVideoRuns/soybean_full_guided095.W53klail'
def guided(i,c):
    _,old=source(c)
    root=GUIDED/str(i)
    views=read(root/'counting/camera_manifest.json')['frames']
    if [f['id'] for f in views]!=c['ids']:raise ValueError('Guided frame order')
    for a,b in zip(old,views):
        if image_key(a)!=image_key(b):raise ValueError('Changed frame or split '+a['id'])
    masks=root/'counting/masks'
    if masks.resolve(strict=True)!=(Path(c['folder'])/'masks').resolve(strict=True):
        raise ValueError('Different mask archive')
    return views

if __name__=='__main__':
    cases=read(HERE/'cases.json')
    action=sys.argv[1]
    if action=='check':
        check(cases)
        if (GUIDED/'code/names.txt').read_text().splitlines()!=[q['name'] for q in cases]:raise ValueError('Guided run order')
        for i,c in enumerate(cases):guided(i,c)
        print('Verified guided frames, split and mask folders')
    else:
        i=int(sys.argv[2]);run=Path(sys.argv[3]);c=cases[i]
        if action=='prepare':
            views=guided(i,c)
            write(run/'camera_manifest.json',dict(frames=views))
            (run/'masks').symlink_to((Path(c['folder'])/'masks').resolve(strict=True))
        elif action=='finish':
            reg=read(run/'geometry/registration.json')
            if reg['missing'] or reg['registered']!=len(c['ids']):raise ValueError('Incomplete COLMAP registration')
            finish(c,run)
            old=read(run/'camera_manifest.json')['frames']
            new=read(run/'geometry/camera_manifest.json')['frames']
            delta=float(np.max(np.abs(np.array([f['intrinsics'] for f in new])-np.array([f['intrinsics'] for f in old]))))
            mode=(run.parent/'mode').read_text().strip()
            if mode=='fixed' and delta>1e-5:raise ValueError('Intrinsics changed')
            write(run/'check.json',dict(name=c['name'],mode=mode,frames=len(old),max_intrinsic_delta_px=delta))
