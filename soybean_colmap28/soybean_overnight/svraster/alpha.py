"""Re-project original per-instance dot masks and rebuild association per alpha."""
import argparse,csv,hashlib,shutil,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).parent/'pipeline'))
from common import read,write,write_ply
from count import project
from association import associate
from ownership_count import run_count
from ownership import assign_votes
from spatial_filter import filter_run
from reduction import reduced_mask,recover,SOURCE_GIT_BLOB,SOURCE_COMMIT

def export(root,points,assignment,labels,rows,report):
    out=root/'counting';out.mkdir(parents=True,exist_ok=True);colors=np.full((len(points),3),130,np.uint8)
    for row in rows:
        k=row['pod_id'];take=assignment==k;colors[take]=np.random.default_rng(2026+k).integers(40,256,3)
        write_ply(out/'pods'/f'pod_{k:04}.ply',points[take],colors[take],assignment[take])
    good=assignment>0;write_ply(out/'pods_instances.ply',points[good],colors[good],assignment[good]);write_ply(out/'all_pods_with_unresolved.ply',points,colors,assignment)
    np.savez_compressed(out/'assignments.npz',assignment=assignment,labels=labels)
    write(out/'tracks.json',rows);write(out/'counts.json',dict(**report,estimated_pod_count=len(rows),assigned_points=int(good.sum()),unresolved_points=int((~good).sum())))
    fields=['pod_id','points','unique_views','max_view_angle','median_vote_purity','x','y','z']
    with (out/'pods.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in rows])

def links(root,geometry,projection=None,masks=None):
    root.mkdir(parents=True,exist_ok=True)
    for name,path in [('projection',projection or geometry/'projection'),('masks',masks or geometry/'masks'),('rendered',geometry/'rendered')]:
        if not (root/name).exists():(root/name).symlink_to(path.absolute(),target_is_directory=True)
    shutil.copy2(geometry/'camera_manifest.json',root/'camera_manifest.json')

def full_visibility(geometry,points,frames,settings):
    labels=np.zeros((len(points),len(frames)),np.int32)
    for view,f in enumerate(frames):
        uv,z=project(points,f);good=np.isfinite(uv).all(1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<f['width'])&(uv[:,1]>=0)&(uv[:,1]<f['height'])
        ix=np.flatnonzero(good);pix=np.floor(uv[ix]).astype(int)
        with Image.open(geometry/'masks/instance_ids'/(f['id']+'.png')) as im:ids=np.array(im)
        if ids.shape!=(f['height'],f['width']):raise ValueError('Native mask/calibration resolution mismatch')
        local=ids[pix[:,1],pix[:,0]];positive=local>0;ix=ix[positive];local=local[positive]
        with np.load(geometry/'rendered'/(f['id']+'.npz')) as cache:
            h,w=cache['depth'].shape;rx=np.clip(np.floor(uv[ix,0]*w/f['width']).astype(int),0,w-1);ry=np.clip(np.floor(uv[ix,1]*h/f['height']).astype(int),0,h-1)
            d=cache['depth'][ry,rx];mean=cache['expected'][ry,rx];alpha=cache['alpha'][ry,rx]
            valid=np.isfinite(d)&np.isfinite(mean)&(d>0)&(mean>0)&(alpha>=settings['min_accumulation'])
            valid &= np.abs(d-mean)<=np.maximum(.005*settings['camera_distance'],.15*mean)
            valid &= np.abs(z[ix]-d)<=np.maximum(.005*settings['camera_distance'],.01*d)
        labels[ix[valid],view]=local[valid]
        print('FULL_SCENE_VISIBILITY',f['id'],int(valid.sum()),flush=True)
    return labels

def run(geometry,out,values):
    geometry=Path(geometry).absolute();out=Path(out).absolute();out.mkdir(parents=True,exist_ok=True)
    blob=(Path(__file__).parent/'original_masks.py').read_bytes()
    if hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()!=SOURCE_GIT_BLOB:raise ValueError('Original GitHub function differs from pinned source')
    frames=read(geometry/'camera_manifest.json')['frames'];settings=read(geometry/'projection/settings.json')
    with np.load(geometry/'projection/fused_surface.npz') as z:points=z['points'];voxel=float(z['voxel'])
    full=full_visibility(geometry,points,frames,settings);np.save(out/'full_depth_checked_labels.npy',full)
    cameras=np.array([f['pose'] for f in frames])[:,:3,3];preview=set(np.linspace(0,len(frames)-1,12).round().astype(int));summary=[]
    for alpha in values:
        name='alpha_'+str(float(alpha)).replace('.','p');root=out/name;root.mkdir();initial=root/'core_initial';initial.mkdir()
        masks=initial/'masks';(masks/'instance_ids').mkdir(parents=True);(masks/'metadata').mkdir();(root/'raw_dot_masks').mkdir()
        projection=initial/'projection';projection.mkdir();(projection/'fused_surface.npz').symlink_to(geometry/'projection/fused_surface.npz')
        write(projection/'settings.json',{**settings,'mask_alpha':alpha,'mask_reduction_commit':SOURCE_COMMIT,'association_rebuilt_per_alpha':True})
        shutil.copy2(geometry/'camera_manifest.json',initial/'camera_manifest.json');(initial/'rendered').symlink_to(geometry/'rendered',target_is_directory=True)
        corelabels=np.zeros_like(full);audit=[]
        for view,f in enumerate(frames):
            with Image.open(geometry/'masks/instance_ids'/(f['id']+'.png')) as im:ids=np.array(im)
            record=read(geometry/'masks/metadata'/(f['id']+'.json'));binary=np.zeros(ids.shape,np.uint8);core=np.zeros_like(ids);items=[]
            for e in record['instances']:
                x0,y0,x1,y1=e['bbox_xyxy'];original=ids[y0:y1,x0:x1]==e['id'];pad=max(8,min(original.shape)//2+3)
                reduced,detail=reduced_mask(np.pad(original,pad),alpha)
                Y0=max(0,y0-pad);Y1=min(ids.shape[0],y1+pad);X0=max(0,x0-pad);X1=min(ids.shape[1],x1+pad)
                part=reduced[Y0-(y0-pad):Y1-(y0-pad),X0-(x0-pad):X1-(x0-pad)]
                binary[Y0:Y1,X0:X1][part]=255
                own=part&(ids[Y0:Y1,X0:X1]==e['id'])
                core[Y0:Y1,X0:X1][own]=e['id']
                items.append(dict(local_id=e['id'],input_pixels=int(original.sum()),raw_dot_pixels=int(reduced.sum()),**detail))
            # Original local-ID/visibility gates remain authoritative. Raw disks
            # outside that support are saved but cannot take a neighbor's identity.
            core=core.astype('uint16');Image.fromarray(core).save(masks/'instance_ids'/(f['id']+'.png'))
            Image.fromarray(binary).save(root/'raw_dot_masks'/(f['id']+'.png'));Image.fromarray((core>0).astype('uint8')*255).save(masks/(f['id']+'.png'))
            write(masks/'metadata'/(f['id']+'.json'),record)
            ix=np.flatnonzero(full[:,view]>0);uv,z=project(points[ix],f);pix=np.floor(uv).astype(int)
            hit=core[pix[:,1],pix[:,0]]==full[ix,view];corelabels[ix[hit],view]=full[ix[hit],view]
            # Reuse the measured samples, but only samples belonging to this core
            # are eligible for whole-core ownership. Rejected core rays remain.
            with np.load(geometry/'projection'/(f['id']+'.npz')) as cache:
                count=len(cache['mask_ids']);uvraw=cache['coords_yx']+.5;xy=np.floor(uvraw).astype(int)
                valid=(xy[:,0]>=0)&(xy[:,0]<f['height'])&(xy[:,1]>=0)&(xy[:,1]<f['width'])
                selected=np.zeros(count,bool);ii=np.flatnonzero(valid)
                selected[ii]=(core[xy[ii,0],xy[ii,1]]==cache['mask_ids'][ii])&(cache['mask_ids'][ii]>0)
                data={key:cache[key][selected] if cache[key].ndim>0 and len(cache[key])==count else cache[key] for key in cache.files}
                np.savez_compressed(projection/(f['id']+'.npz'),**data)
            audit.append(dict(frame=f['id'],instances=items,core_visible_points=int(hit.sum()),sampled_core_rays=int(selected.sum())))
            if view in preview:
                with Image.open(f['source']) as im:rgb=np.array(im.convert('RGB'))
                left=rgb.copy();right=rgb.copy();left[ids>0]=(.5*rgb[ids>0]+[0,127,0]).astype('uint8');right[binary>0]=(.5*rgb[binary>0]+[127,127,0]).astype('uint8')
                left=Image.fromarray(left);right=Image.fromarray(right);left.thumbnail((600,1000));right.thumbnail((600,1000))
                panel=Image.new('RGB',(left.width+right.width,left.height+30),'white');panel.paste(left,(0,30));panel.paste(right,(left.width,30));ImageDraw.Draw(panel).text((5,5),f'{f["id"]}: full masks | original per-instance dot alpha={alpha}',fill='black')
                (root/'mask_panels').mkdir(exist_ok=True);panel.save(root/'mask_panels'/(f['id']+'.jpg'),quality=92)
            print('REDUCED_PROJECTION',name,f['id'],int(hit.sum()),flush=True)
        assignment,rows,stats=associate(corelabels,points,cameras)
        base_report=dict(pipeline_version='svraster_alpha_specific_association',alpha=alpha,association_rebuilt_per_alpha=True,fused_surface_points=len(points),
            association=stats,physical_count_verified=False,instance_accuracy_verified=False,gt_used=False,roi_review_required=True)
        export(initial,points,assignment,corelabels,rows,base_report)
        owned=root/'core_owned';links(owned,geometry,projection=projection,masks=masks);run_count(owned,initial)
        tracks=read(owned/'counting/tracks.json')
        with np.load(owned/'counting/assignments.npz') as z:coreassign=z['assignment']
        owner_ids=[r['pod_id'] for r in tracks];columns={k:i for i,k in enumerate(owner_ids)};votes=np.zeros((len(points),len(tracks)),np.uint16)
        lookup={}
        for row in tracks:
            for o in row['observations']:
                key=(o['view'],o['instance_id'])
                if key in lookup and lookup[key]!=row['pod_id']:raise ValueError('A detection was assigned to two core instances')
                lookup[key]=row['pod_id']
        for view in range(len(frames)):
            for local in np.unique(full[:,view]):
                owner=lookup.get((view,int(local)))
                if owner is not None:votes[full[:,view]==local,columns[owner]]+=1
        fullassign,wins,purity=assign_votes(votes,owner_ids)
        recovered=np.zeros(len(points),np.int32);recovery_audit=[];recovered_rows=[]
        for row in tracks:
            k=row['pod_id'];seeds=np.flatnonzero(coreassign==k);candidates=np.flatnonzero((fullassign==k)|(coreassign==k))
            selected,radius=recover(points,candidates,seeds,voxel,alpha)
            # Never absorb another qualified instance's core during expansion.
            selected=selected[(coreassign[selected]==0)|(coreassign[selected]==k)]
            conflict=(recovered[selected]>0)&(recovered[selected]!=k)
            if conflict.any():raise ValueError('Overlapping recovered identities; refusing a silent overwrite')
            recovered[selected]=k;c=np.median(points[selected],axis=0)
            row=dict(row,points=len(selected),x=float(c[0]),y=float(c[1]),z=float(c[2]),core_points=len(seeds));recovered_rows.append(row)
            recovery_audit.append(dict(pod_id=k,core_points=len(seeds),recovered_points=len(selected),radius=radius))
        rec=root/'recovered';links(rec,geometry)
        export(rec,points,recovered,full,recovered_rows,{**base_report,'core_association_instances':len(tracks),'note':'Alpha-specific core associations; original masks/depth recover surfaces without joining other cores. Not verified physical instances.'})
        removed=recovered==0;write_ply(root/'removed_or_unresolved_points.ply',points[removed],np.tile([255,100,50],(int(removed.sum()),1)))
        write(root/'recovery_audit.json',recovery_audit);write(root/'mask_audit.json',audit)
        final=filter_run(rec,root/'final');summary.append(dict(alpha=alpha,initial_instances=len(rows),qualified_cores=len(tracks),final_instances=final['estimated_pod_count'],points=final['assigned_points']))
    write(out/'prediction_summary.json',dict(variants=summary,association_rebuilt_per_alpha=True,gt_used=False,original_github_commit=SOURCE_COMMIT))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--values',type=float,nargs='+',default=[1.,.6]);a=p.parse_args();run(a.geometry,a.out,a.values)
