"""Cached whole-instance ownership and per-point multi-view reassignment."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from common import read,write,write_ply
from ownership import DEFAULTS,choose_owner,confirmed_owners,assign_votes,span


def run_count(run,source):
    manifest=read(run/'camera_manifest.json');rows=read(source/'counting/tracks.json');old=read(source/'counting/counts.json');frames=manifest['frames']
    with np.load(source/'projection/fused_surface.npz') as f:points=f['points'];rgb=f['colors'];voxel=float(f['voxel'])
    with np.load(source/'counting/assignments.npz') as f:original=f['assignment'];labels=f['labels']
    if len(points)!=len(original) or labels.shape!=(len(points),len(frames)):raise ValueError('Cached arrays and cameras disagree')
    if not np.isfinite(points).all():raise ValueError('Nonfinite fused geometry')
    ids={r['pod_id'] for r in rows}
    if {int(k) for k in np.unique(original) if k>0}!=ids:raise ValueError('Original tracks and assignment IDs disagree')
    cloud_mode=(read(source/'projection/settings.json').get('mode') in ('existing_cloud_no_nerf','svraster_fixed_mesh')) if (source/'projection/settings.json').is_file() else False
    tree=cKDTree(points);cameras=np.array([f['pose'] for f in frames])[:,:3,3]
    centers={r['pod_id']:np.array([r[k] for k in ('x','y','z')]) for r in rows};detections=[];per_view=[]
    # Read only positive native-mask rays. All accepted target rays remain in
    # the ownership denominator, including unresolved or unmatched samples.
    for view,frame in enumerate(frames):
        with np.load(source/'projection'/(frame['id']+'.npz')) as cache:
            raw=cache['points'];maskids=cache['mask_ids'];good=cache['reliable']&cache['inside_target']&np.isfinite(raw).all(1)
        indices=np.flatnonzero(good);near=np.full(len(raw),-1,int);distance=np.full(len(raw),np.inf)
        if len(indices):distance[indices],near[indices]=tree.query(raw[indices])
        close=good&(distance<=2*voxel);mapped=np.zeros(len(raw),np.int32);mapped[close]=original[near[close]]
        matches=[];view_records=[]
        for local_id in sorted(set(map(int,maskids))):
            if local_id<=0:continue
            inside=maskids==local_id;accepted=inside&good
            e=choose_owner(mapped[accepted],int(inside.sum()));e.update(view=view,frame=frame['id'],instance_id=local_id)
            detections.append(e);view_records.append(e)
            # A pre-existing cloud's z-buffer samples different vertices per
            # view. Use depth-checked full-cloud visibility labels for point
            # votes in this explicitly separate mode; raw nearest-voxel hits
            # remain the whole-detection ownership evidence.
            hits=np.flatnonzero(labels[:,view]==local_id) if cloud_mode else np.unique(near[inside&close]);matches.append(dict(instance_id=local_id,point_indices=hits))
        # One source track may explain multiple split detections. Only the
        # strongest gets to contribute ownership/votes in this frame; views
        # never count twice and ambiguous extra detections remain unresolved.
        for owner in sorted({e['owner'] for e in view_records if e['owner']>0}):
            contenders=[e for e in view_records if e['owner']==owner]
            contenders.sort(key=lambda e:(-e['accepted_rays']*e['owner_fraction'],-e['owner_margin'],e['instance_id']))
            for e in contenders[1:]:e['owner']=0;e['duplicate_owner_in_view']=True
        per_view.append(matches)
        print('OWNERSHIP_FRAME',frame['id'],'owned',sum(e['owner']>0 for e in view_records),'detections',len(view_records),flush=True)
    kept,track_audit=confirmed_owners(detections,centers,cameras)
    owner_ids=sorted(kept);owner_column={k:i for i,k in enumerate(owner_ids)}
    # One vote per camera and point. Pixel count and camera duplicates cannot
    # create more support within a single view.
    votes=np.zeros((len(points),len(owner_ids)),dtype=np.uint16)
    detection_lookup={(e['view'],e['instance_id']):e for e in detections}
    ambiguous_collisions=0
    for view,matches in enumerate(per_view):
        view_owner=np.zeros(len(points),np.int32)
        for match in matches:
            owner=detection_lookup[view,match['instance_id']]['owner']
            if owner not in owner_column:continue
            ix=match['point_indices'];previous=view_owner[ix];new=previous==0
            view_owner[ix[new]]=owner
            conflict=(previous>0)&(previous!=owner);view_owner[ix[conflict]]=-1
        ambiguous_collisions+=int((view_owner<0).sum())
        for owner in np.unique(view_owner[view_owner>0]):votes[view_owner==owner,owner_column[int(owner)]]+=1
    assignment,wins,purity=assign_votes(votes,owner_ids)
    # A mask-owned track still needs an adequately supported 3D surface.
    surviving=[k for k in owner_ids if np.count_nonzero(assignment==k)>=DEFAULTS['min_points']]
    dropped=set(owner_ids)-set(surviving)
    if dropped:
        columns=[owner_column[k] for k in surviving];votes=votes[:,columns];owner_ids=surviving
        assignment,wins,purity=assign_votes(votes,owner_ids)
        for e in track_audit:
            if e['source_track_id'] in dropped:e.update(independently_countable=False,reason='insufficient_multiview_assigned_surface')
    out=run/'counting';out.mkdir(exist_ok=True);tracks=[];compact=np.zeros_like(assignment)
    for k in owner_ids:
        ix=np.flatnonzero(assignment==k)
        if len(ix)<DEFAULTS['min_points']:continue
        center=np.median(points[ix],axis=0);observations=kept[k];views=sorted({e['view'] for e in observations});pod=len(tracks)+1;compact[ix]=pod
        tracks.append(dict(pod_id=pod,source_owner_track_id=k,source_track_ids=sorted(set(map(int,original[ix][original[ix]>0]))),points=len(ix),unique_views=len(views),max_view_angle=span(cameras,views,center),
                          median_vote_purity=float(np.median(purity[ix])),x=float(center[0]),y=float(center[1]),z=float(center[2]),
                          observations=[dict(view=e['view'],instance_id=e['instance_id']) for e in observations]))
    colors=np.full((len(points),3),130,np.uint8)
    for r in tracks:colors[compact==r['pod_id']]=np.random.default_rng(2026+r['pod_id']).integers(40,256,3)
    selected=compact>0;write_ply(out/'all_pods_with_unresolved.ply',points,colors,compact)
    write_ply(out/'pods_instances.ply',points[selected],colors[selected],compact[selected])
    for r in tracks:
        pick=compact==r['pod_id'];write_ply(out/'pods'/f'pod_{r["pod_id"]:04}.ply',points[pick],colors[pick],compact[pick])
    np.savez_compressed(out/'assignments.npz',assignment=compact,labels=labels)
    write(out/'tracks.json',tracks);write(out/'detection_ownership.json',detections);write(out/'track_qualification.json',track_audit);write(out/'ownership_settings.json',DEFAULTS)
    write(out/'unconfirmed_source_tracks.json',[e for e in track_audit if not e['independently_countable']])
    # Retain all old geometry in gray when unsupported. No fragment is merged
    # by proximity or deleted just because its count disagrees with GT.
    sensitivity=[]
    for fraction in (.4,.5,.6):
        alt=[]
        for record in detections:
            hist=record['assignment_histogram'];mapped=np.concatenate([np.full(n,int(k),int) for k,n in hist.items()]) if hist else np.empty(0,int)
            e=choose_owner(mapped,record['total_rays'],dict(min_owner_fraction=fraction));e.update(view=record['view'],instance_id=record['instance_id'])
            alt.append(e)
        for v in range(len(frames)):
            for k in set(e['owner'] for e in alt if e['view']==v and e['owner']>0):
                group=[e for e in alt if e['view']==v and e['owner']==k];group.sort(key=lambda e:(-e['accepted_rays']*e['owner_fraction'],-e['owner_margin'],e['instance_id']))
                for e in group[1:]:e['owner']=0
        qualified,_=confirmed_owners(alt,centers,cameras)
        sensitivity.append(dict(min_owner_fraction=fraction,mask_qualified_tracks=len(qualified),note='Before final per-point vote/surface qualification; not an accuracy score'))
    fields=['pod_id','points','unique_views','max_view_angle','median_vote_purity','x','y','z']
    with (out/'pods.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in tracks])
    report=dict(point_vote_source='depth_checked_cloud_visibility' if cloud_mode else 'source_ray_to_voxel_provenance',pipeline_version='whole_mask_ownership',estimated_pod_count=len(tracks),source_track_count=len(rows),
                unconfirmed_source_tracks=len(rows)-len(tracks),fused_surface_points=len(points),assigned_points=int(selected.sum()),unresolved_points=int((~selected).sum()),
                previously_unresolved_now_assigned=int(((original==0)&selected).sum()),previously_assigned_now_unresolved=int(((original>0)&~selected).sum()),
                ambiguous_sample_to_voxel_collisions=ambiguous_collisions,physical_count_verified=False,gt_used=False,roi_review_required=True,sensitivity=sensitivity,
                target_filter='Inherited broad camera-focus sphere; no reviewed plant-specific ROI',
                note='Whole-mask-supported pod hypotheses only. Unconfirmed tracks are unresolved, not proven false pods. Lower counts alone do not establish improvement.')
    write(out/'counts.json',report);write(run/'comparison_with_previous.json',dict(previous_count=old['estimated_pod_count'],new_count=len(tracks),
          previous_surface_points=len(points),new_surface_points=len(points),gt_used_in_prediction=False))
    print('OWNERSHIP_COUNT_COMPLETE',report,flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--source-run',type=Path,required=True);a=p.parse_args();run_count(a.run,a.source_run)
