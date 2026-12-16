"""Synthetic integration of two complete alpha-specific projection/counting branches."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
here=Path(__file__).absolute().parent;sys.path.insert(0,str(here/'pipeline'))
from common import read,write,sha
from count import project
from geometry import world_from_z
from alpha import run
from reuse import check_rgb
from collect import collect

with tempfile.TemporaryDirectory() as td:
    root=Path(td);g=root/'geometry'
    for name in ['projection','rendered','masks/instance_ids','masks/metadata']:(g/name).mkdir(parents=True)
    xy=np.linspace(-.12,.12,45);x,y=np.meshgrid(xy,xy);points=np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)]).astype('f4')
    np.savez_compressed(g/'projection/fused_surface.npz',points=points,colors=np.full((len(points),3),120,np.uint8),voxel=.001)
    write(g/'projection/settings.json',dict(mode='svraster_fixed_mesh',camera_distance=2.,min_accumulation=.9))
    frames=[]
    for i,s in enumerate([-1.,0.,1.]):
        c=np.array([s,0,2]);back=c/np.linalg.norm(c);right=np.cross([0,1,0],back);right/=np.linalg.norm(right);up=np.cross(back,right)
        pose=np.eye(4);pose[:3,:3]=np.column_stack([right,up,back]);pose[:3,3]=c
        f=dict(id=f'f{i}',pose=pose.tolist(),width=64,height=64,intrinsics=[100.,100.,32.,32.],distortion=[0.]*6,training_index=i,source=str(g/f'f{i}.png'))
        Image.fromarray(np.full((64,64,3),120,np.uint8)).save(f['source'])
        yy,xx=np.mgrid[:64,:64];mask=((xx-32)**2+(yy-32)**2<=13**2).astype('uint16');Image.fromarray(mask).save(g/'masks/instance_ids'/f'f{i}.png')
        write(g/'masks/metadata'/f'f{i}.json',dict(count=1,instances=[dict(id=1,bbox_xyxy=[19,19,46,46])]))
        uv=np.column_stack([xx.ravel()+.5,yy.ravel()+.5]);one=world_from_z(f,uv,np.ones(len(uv)));ray=one-c;d=(-c[2]/ray[:,2]).reshape(64,64).astype('f4')
        np.savez_compressed(g/'rendered'/f'f{i}.npz',depth=d,expected=d,alpha=np.ones_like(d))
        projected,z=project(points,f)
        np.savez_compressed(g/'projection'/f'f{i}.npz',points=points,coords_yx=projected[:,::-1]-.5,mask_ids=np.ones(len(points),int),
            reliable=np.ones(len(points),bool),inside_target=np.ones(len(points),bool),depth=z,expected=z,camera_z=z,alpha=np.ones(len(points)))
        frames.append(f)
    write(g/'camera_manifest.json',dict(frames=frames,training_names=[f['id'] for f in frames]))
    before=sha(g/'projection/fused_surface.npz');summary=run(g,root/'alphas',[1.,.6])
    assert [s['final_instances'] for s in summary]==[1,1],summary
    assert sha(g/'projection/fused_surface.npz')==before
    for s in summary:
        name='alpha_'+str(s['alpha']).replace('.','p');counts=read(root/'alphas'/name/'final/counting/counts.json')
        assert counts['association_rebuilt_per_alpha'] and counts['gt_used'] is False
        rows=read(root/'alphas'/name/'core_owned/counting/tracks.json');assert len(rows)==1
    # RGB reuse must depend on RGB/calibration, not segmentation weights.
    candidate=root/'old';candidate.mkdir()
    for file in ['train.complete.json','mesh.complete.json','render.complete.json','model/checkpoints/iter020000_model.pt','model/mesh/iter020000/surface.ply']:
        p=candidate/file;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    (candidate/'rendered').symlink_to(g/'rendered',target_is_directory=True)
    common=dict(repo_commit='test',iterations=20000,resolution_downscale=2.,alpha_threshold=.9)
    write(g/'settings.json',dict(common,weights='new_weights'));write(candidate/'settings.json',dict(common,weights='old_weights'))
    shutil_manifest=read(g/'camera_manifest.json');write(candidate/'camera_manifest.json',shutil_manifest)
    fp=dict(images={f['id']:sha(f['source']) for f in frames});write(candidate/'input_fingerprint.json',fp);write(g/'input_fingerprint.json',fp)
    assert check_rgb(candidate,g)[0]
    changed=read(candidate/'camera_manifest.json');changed['frames'][0]['intrinsics'][0]+=1;write(candidate/'camera_manifest.json',changed)
    assert not check_rgb(candidate,g)[0]
    # Failed plants must not appear as zero-count successes.
    batch=root/'batch.json';write(batch,dict(root=str(root),settings=dict(mask_alphas=[1.,.6]),datasets=[dict(plant='missing')]))
    result=collect(batch);assert all('count' not in r for r in result['plants']);assert all(r['count_MAE'] is None for r in result['count_metrics'])
print('PASS: fresh association at both alphas, fixed coordinates, core ownership/recovery, immutable inputs, RGB reuse gates and missing-case summary')
