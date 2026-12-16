"""Lift local instance masks onto FIXED TSDF vertices, with full-scene visibility.
Neither point coordinates nor SVRaster geometry are optimized using masks.
"""
import argparse,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
sys.path.insert(0,str(Path(__file__).parent/'pipeline'))
from common import read,write,write_ply,focus_from_cameras,stable_sample,sha
from count import project
from evaluate_soybean import ply
from geometry import world_from_z,depth_gate

def sample_render(frame,uv,cache):
    h,w=cache['depth'].shape
    x=np.clip(np.floor(uv[:,0]*w/frame['width']).astype(int),0,w-1)
    y=np.clip(np.floor(uv[:,1]*h/frame['height']).astype(int),0,h-1)
    return cache['depth'][y,x],cache['expected'][y,x],cache['alpha'][y,x]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    cfg=read(a.run/'settings.json');frames=read(a.run/'camera_manifest.json')['frames']
    poses=np.array([f['pose'] for f in frames]);focus,distance,residual=focus_from_cameras(poses)
    mesh=a.run/'model/mesh'/f'iter{cfg["iterations"]:06d}/surface.ply'
    data,_=ply(mesh);pts=np.column_stack([data[k] for k in ('x','y','z')]).astype('f4')
    if not len(pts) or not np.isfinite(pts).all():raise ValueError('Empty/nonfinite TSDF mesh')
    # Keep vertices unchanged. No synthetic point densification.
    radius=.85*distance;voxel=.0005*distance
    inside=np.linalg.norm(pts-focus,axis=1)<=radius
    chosen=np.zeros(len(pts),bool);votes=np.zeros(len(pts),np.uint16);best=np.full(len(pts),np.inf,'f4');color=np.zeros((len(pts),3),np.uint8)
    settings=dict(mode='svraster_fixed_mesh',pipeline_version='svraster_tsdf_instance_lifting',geometry='unmodified_TSDF_mesh_vertices',
        mesh_sha256=sha(mesh),voxel_size=voxel,target_focus=focus.tolist(),target_radius=radius,camera_distance=distance,
        focus_residual_fraction=residual,min_accumulation=cfg['alpha_threshold'],roi_review_required=True,
        depth_absolute_tolerance=.005*distance,depth_relative_tolerance=.01,
        source_ray_sampling=16384,mask_boundary_margin_pixels=1,
        note='Pinhole-only; native instance masks sampled at projected coordinates. Depth rendered at configured training scale. No GT input.')
    out=a.run/'projection';out.mkdir(exist_ok=True);write(out/'settings.json',settings)
    tree=None
    for f in frames:
        with np.load(a.run/'rendered'/(f['id']+'.npz')) as z:cache={k:z[k] for k in ('depth','expected','alpha')}
        with Image.open(a.run/'masks/instance_ids'/(f['id']+'.png')) as im:ids=np.array(im)
        with Image.open(f['source']) as im:rgb=np.array(im.convert('RGB'))
        if ids.shape!=(f['height'],f['width']):raise ValueError('Mask/calibration dimensions disagree')
        for start in range(0,len(pts),200000):
            ix=np.arange(start,min(start+200000,len(pts)));uv,z=project(pts[ix],f)
            good=inside[ix]&(z>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<f['width'])&(uv[:,1]>=0)&(uv[:,1]<f['height'])
            ix=ix[good];uv=uv[good];z=z[good];pix=np.floor(uv).astype(int)
            positive=ids[pix[:,1],pix[:,0]]>0;ix=ix[positive];uv=uv[positive];z=z[positive];pix=pix[positive]
            d,mean,alpha=sample_render(f,uv,cache)
            error=np.abs(z-d)
            consistent=depth_gate(d,mean,alpha,cfg['alpha_threshold'],distance)&(error<=np.maximum(.005*distance,.01*d))
            ix=ix[consistent];pix=pix[consistent];error=error[consistent]
            chosen[ix]=True;votes[ix]+=1
            improve=error<best[ix];color[ix[improve]]=rgb[pix[improve,1],pix[improve,0]];best[ix[improve]]=error[improve]
        print('TSDF_VISIBLE_MASK_SUPPORT',f['id'],'vertices',int(chosen.sum()),flush=True)
    pts=pts[chosen];color=color[chosen];votes=votes[chosen]
    if not len(pts):raise ValueError('No TSDF vertices supported by visible instance masks; inspect RGB checks and scene bound')
    tree=cKDTree(pts)
    np.savez_compressed(out/'fused_surface.npz',points=pts,colors=color,voxel=voxel)
    np.savez_compressed(out/'mesh_support.npz',positive_view_counts=votes,original_mesh_vertex_indices=np.flatnonzero(chosen))
    write_ply(out/'all_projected_pods_rgb.ply',pts,color)
    observations=[]
    for f in frames:
        with np.load(a.run/'rendered'/(f['id']+'.npz')) as z:cache={k:z[k] for k in ('depth','expected','alpha')}
        with Image.open(a.run/'masks/instance_ids'/(f['id']+'.png')) as im:ids=np.array(im)
        with Image.open(f['source']) as im:rgb=np.array(im.convert('RGB'))
        record=read(a.run/'masks/metadata'/(f['id']+'.json'));coords=[];maskids=[]
        for e in record['instances']:
            x0,y0,x1,y1=e['bbox_xyxy'];winning=ids[y0:y1,x0:x1]==e['id']
            interior=distance_transform_edt(np.pad(winning,1))[1:-1,1:-1]>1
            select=interior if interior.sum()>=max(16,.25*winning.sum()) else winning
            sample=stable_sample(select,16384,f['id']+'/'+str(e['id']),(y0,x0))
            coords.append(sample);maskids.extend([e['id']]*len(sample))
        coords=np.concatenate(coords) if coords else np.empty((0,2),int);uv=coords[:,::-1]+.5
        d,mean,alpha=sample_render(f,uv,cache)
        # Depth belongs to centers of the lower-resolution render grid.
        h,w=cache['depth'].shape
        actual=np.column_stack([(np.floor(uv[:,0]*w/f['width'])+.5)*f['width']/w,
                                (np.floor(uv[:,1]*h/f['height'])+.5)*f['height']/h])
        raw=world_from_z(f,actual,d).astype('f4')
        reliable=depth_gate(d,mean,alpha,cfg['alpha_threshold'],distance)&np.isfinite(raw).all(1)
        within=np.linalg.norm(raw-focus,axis=1)<=radius
        # Keep rejected/mismatched rays in the ownership denominator.
        dist=np.full(len(raw),np.inf);near=np.zeros(len(raw),int);valid=np.flatnonzero(reliable&within)
        if len(valid):dist[valid],near[valid]=tree.query(raw[valid])
        close=dist<=3*voxel
        snapped=raw.copy();snapped[close]=pts[near[close]]
        reliable &= close
        np.savez_compressed(out/(f['id']+'.npz'),points=snapped,depth=d,expected=mean,alpha=alpha,camera_z=d,
            coords_yx=actual[:,::-1]-.5,mask_ids=np.array(maskids,np.int32),colors=rgb[coords[:,0],coords[:,1]],
            reliable=reliable,inside_target=within,raw_render_points=raw,mesh_distance=dist)
        observations.append(dict(frame=f['id'],samples=len(raw),reliable=int(reliable.sum())))
    write(out/'complete.json',dict(fused_points=len(pts),observations=observations,coordinate_system='nerfstudio_normalized_world',
        note='SVRaster geometry uses the prior Nerfacto normalized world; no annotation registration presumed.'))
    print('LIFT_COMPLETE',len(pts),'TSDF vertices',flush=True)
