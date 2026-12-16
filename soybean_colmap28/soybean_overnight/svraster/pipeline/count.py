import argparse,csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from common import read,write,write_ply
from association import associate
from fragment_merge import reconcile


def project(points,frame):
    pose=np.array(frame['pose']);q=(points-pose[:3,3])@pose[:3,:3];z=-q[:,2]
    fx,fy,cx,cy=frame['intrinsics'];k1,k2,k3,k4,p1,p2=frame['distortion'];safe=np.maximum(z,1e-12)
    x=q[:,0]/safe;y=-q[:,1]/safe;r=x*x+y*y;rad=1+r*(k1+r*(k2+r*(k3+r*k4)))
    return np.column_stack((fx*(x*rad+2*p1*x*y+p2*(r+2*x*x))+cx,
        fy*(y*rad+p1*(r+2*y*y)+2*p2*x*y)+cy)),z


def depth_supported(uv,z,local_ids,cache,voxel):
    """Same-instance nearest measured depth; no cross-mask sample crowding."""
    visible=np.zeros(len(z),bool)
    good=cache['reliable']&np.isfinite(cache['camera_z'])&(cache['camera_z']>0)
    if not good.any() or not len(z):return visible
    samples=cache['coords_yx'][good][:,::-1]+.5
    depth=cache['camera_z'][good];mask_ids=cache['mask_ids'][good]
    for local_id in np.unique(local_ids):
        target=np.flatnonzero(local_ids==local_id);sample_mask=mask_ids==local_id
        if not sample_mask.any():continue
        d,near=cKDTree(samples[sample_mask]).query(uv[target],k=1)
        expected=depth[sample_mask][near]
        visible[target]=(d<=5)&(np.abs(z[target]-expected)<=np.maximum(3*voxel,.03*expected))
    return visible


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    manifest=read(a.run/'camera_manifest.json');settings=read(a.run/'projection/settings.json');fused=np.load(a.run/'projection/fused_surface.npz')
    pts=fused['points'];rgb=fused['colors'];voxel=float(fused['voxel']);frames=manifest['frames'];labels=np.zeros((len(pts),len(frames)),np.int32)
    out=a.run/'counting';out.mkdir(exist_ok=True);viewstats=[]
    for view,f in enumerate(frames):
        uv,z=project(pts,f);valid=np.isfinite(uv).all(1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<f['width'])&(uv[:,1]>=0)&(uv[:,1]<f['height'])
        ids=np.flatnonzero(valid);pix=np.floor(uv[ids]).astype(int)
        with Image.open(a.run/'masks/instance_ids'/f'{f["id"]}.png') as im:labelmap=np.array(im)
        local_ids=labelmap[pix[:,1],pix[:,0]];positive=local_ids>0;ids=ids[positive];pix=pix[positive];local_ids=local_ids[positive]
        if settings.get('mode')=='svraster_fixed_mesh':
            # Dense TSDF vertices are not shared nearest-ray representatives.
            # Their visibility comes from full-scene rendered depth at this view.
            with np.load(a.run/'rendered'/f'{f["id"]}.npz') as cache:
                h,w=cache['depth'].shape
                rx=np.clip(np.floor(uv[ids,0]*w/f['width']).astype(int),0,w-1)
                ry=np.clip(np.floor(uv[ids,1]*h/f['height']).astype(int),0,h-1)
                d=cache['depth'][ry,rx];mean=cache['expected'][ry,rx];alpha=cache['alpha'][ry,rx]
                visible=np.isfinite(d)&np.isfinite(mean)&(d>0)&(mean>0)&(alpha>=settings['min_accumulation'])
                visible &= np.abs(d-mean)<=np.maximum(.005*settings['camera_distance'],.15*mean)
                visible &= np.abs(z[ids]-d)<=np.maximum(.005*settings['camera_distance'],.01*d)
        else:
            with np.load(a.run/'projection'/f'{f["id"]}.npz') as cache:
                visible=depth_supported(uv[ids],z[ids],local_ids,cache,voxel)
        labels[ids[visible],view]=local_ids[visible]
        viewstats.append(dict(frame=f['id'],supported_surface_points=int((labels[:,view]>0).sum())))
        print('DEPTH_CHECKED_EVIDENCE',f['id'],viewstats[-1]['supported_surface_points'],flush=True)
    centers=np.array([f['pose'] for f in frames])[:,:3,3]
    assignment,rows,stats=associate(labels,pts,centers)
    premerge=len(rows);assignment,rows,merge_audit=reconcile(pts,assignment,rows,labels,centers,voxel)
    colors=np.full((len(pts),3),130,np.uint8)
    for r in rows:colors[assignment==r['pod_id']]=np.random.default_rng(2026+r['pod_id']).integers(40,256,3)
    write_ply(out/'all_pods_with_unresolved.ply',pts,colors,assignment)
    selected=assignment>0;write_ply(out/'pods_instances.ply',pts[selected],colors[selected],assignment[selected])
    for r in rows:
        keep=assignment==r['pod_id'];write_ply(out/'pods'/f'pod_{r["pod_id"]:04}.ply',pts[keep],colors[keep],assignment[keep])
    np.savez_compressed(out/'assignments.npz',assignment=assignment,labels=labels)
    write(out/'fragment_merge_audit.json',merge_audit);write(out/'tracks.json',rows);write(out/'contact_merge_audit.json',merge_audit);write(out/'view_support.json',viewstats)
    with (out/'pods.csv').open('w',newline='') as fp:
        columns=['pod_id','points','unique_views','max_view_angle','median_vote_purity','x','y','z'];w=csv.DictWriter(fp,fieldnames=columns);w.writeheader();w.writerows([{k:r[k] for k in columns} for r in rows])
    report=dict(estimated_pod_count=len(rows),pre_contact_merge_tracks=premerge,contact_merges=premerge-len(rows),pipeline_version="projection_v2",fused_surface_points=len(pts),
        assigned_points=int(selected.sum()),unresolved_points=int((~selected).sum()),physical_count_verified=False,gt_used=False,roi_review_required=True,
        association=stats,note='Multi-view-supported hypotheses, not a verified physical count. Masks, NeRF depth and association errors may remain.')
    write(out/'counts.json',report);print('COUNT_COMPLETE',report,flush=True)
