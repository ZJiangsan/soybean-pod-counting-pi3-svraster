import numpy as np
from scipy.spatial import cKDTree
from ownership import choose_owner, confirmed_owners, assign_votes, span

def collect(points, original, labels, rows, cameras, frames, voxel, projection, cloud_mode=True):
    tree = cKDTree(points)

    centers={r['pod_id']:np.array([r[k] for k in ('x','y','z')]) for r in rows};detections=[];per_view=[]
    # Read only positive native-mask rays. All accepted target rays remain in
    # the ownership denominator, including unresolved or unmatched samples.
    for view,frame in enumerate(frames):
        with np.load(projection/(frame['id']+'.npz')) as cache:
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
    return centers,detections,per_view

def qualify(points,original,cameras,centers,detections,per_view,min_views):
    minimum=32
    kept,track_audit=confirmed_owners(detections,centers,cameras,dict(min_views=min_views))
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
    rescued = 0
    # A mask-owned track still needs an adequately supported 3D surface.
    surviving=[k for k in owner_ids if np.count_nonzero(assignment==k)>=minimum]
    dropped=set(owner_ids)-set(surviving)
    if dropped:
        columns=[owner_column[k] for k in surviving];votes=votes[:,columns];owner_ids=surviving
        previous = assignment
        assignment,wins,purity=assign_votes(votes,owner_ids)
        for e in track_audit:
            if e['source_track_id'] in dropped:e.update(independently_countable=False,reason='insufficient_multiview_assigned_surface')
    tracks=[];compact=np.zeros_like(assignment)
    for k in owner_ids:
        ix=np.flatnonzero(assignment==k)
        if len(ix)<minimum:continue
        center=np.median(points[ix],axis=0);observations=kept[k];views=sorted({e['view'] for e in observations});pod=len(tracks)+1;compact[ix]=pod
        tracks.append(dict(pod_id=pod,source_owner_track_id=k,source_track_ids=sorted(set(map(int,original[ix][original[ix]>0]))),points=len(ix),unique_views=len(views),max_view_angle=span(cameras,views,center),
                          median_vote_purity=float(np.median(purity[ix])),x=float(center[0]),y=float(center[1]),z=float(center[2]),
                          observations=[dict(view=e['view'],instance_id=e['instance_id']) for e in observations]))
    return compact, tracks, rescued
