"""Prepare full-view Pi3, preserving the archived split and original mask IDs."""
import sys
from pathlib import Path
import numpy as np
from common import read, write
from benchmark import frames, image_key

HERE = Path(__file__).resolve().parent
SEEDS = Path.home()/'FieldSoybeanVideoRuns/shared_svraster_FcCm1fyM_rgb_trials/multiview'


def source(case):
    folder = Path(case['nerfacto']['path'])
    views = read(folder/'camera_manifest.json')['frames']
    if [f['id'] for f in views] != case['reference']['all']['frame_ids']:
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
        for path in [seed_path(case), Path(case['guided']['path'])/'camera_manifest.json']:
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


def prepare(case, run):
    folder, views = source(case)
    inputs = run/'frames'
    inputs.mkdir(parents=True)
    split = {'train':[], 'test':[]}
    for f in views:
        original = Path(f['source'])
        name = f['id']+original.suffix.lower()
        (inputs/name).symlink_to(original.resolve(strict=True))
        split['test' if f['training_index'] is None else 'train'].append('images/'+name)
    write(run/'split.json',split)
    (run/'masks').symlink_to((folder/'masks').resolve(strict=True))


def assign(run):
    split = read(run/'split.json')
    path = run/'processed/transforms.json'
    data = read(path)
    if sorted(f['file_path'] for f in data['frames'])!=sorted(split['train']+split['test']):
        raise ValueError('Pi3 did not process the full frame set')
    data.update(train_filenames=split['train'],val_filenames=split['test'],test_filenames=split['test'])
    write(path,data)


def transform(old, new):
    # Fit a proper similarity from the earlier seed coordinate system to guided BA.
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


if __name__=='__main__':
    cases=read(HERE/'cases.json')
    action=sys.argv[1]
    if action=='check':
        check(cases)
    else:
        case=cases[int(sys.argv[2])]
        run=Path(sys.argv[3])
        if action=='prepare':
            prepare(case,run)
        elif action=='assign':
            assign(run)
        elif action=='finish':
            finish(case,run)
        elif action=='count':
            from sweep import matched_views,count_route
            work=run/'counting'
            views=read(work/'camera_manifest.json')['frames']
            half=read(Path(case['guided']['path'])/'camera_manifest.json')['frames']
            indices=matched_views(half,views)
            baseline=read(work/'alphas/alpha_1p0/final/counting/counts.json')['estimated_pod_count']
            results=count_route(dict(path=str(work),baseline=baseline),views,[('exact_guided_frames',indices)])
            for label,r in results.items():
                if r['frame_ids']!=case['reference'][label]['frame_ids']:
                    raise ValueError('Unmatched counting subset '+label)
            write(run/'result.json',dict(results=results,alignment=read(run/'alignment.json'),
                  ba=read(run/'geometry/ba_audit.json'),mesh=read(run/'mesh.json')))
