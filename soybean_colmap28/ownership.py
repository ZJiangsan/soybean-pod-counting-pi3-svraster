"""Whole-detection ownership from saved rays; no ground-truth input."""
import numpy as np

DEFAULTS=dict(min_geometry_fraction=.25,min_rays=32,min_owner_fraction=.5,min_owner_margin=.15,min_views=3,min_angle=15.,min_point_votes=3,min_point_purity=.6,min_points=32)


def choose_owner(mapped,total_rays,settings=None):
    s={**DEFAULTS,**(settings or {})};mapped=np.asarray(mapped,dtype=int)
    ids,counts=np.unique(mapped[mapped>0],return_counts=True)
    order=sorted(zip(ids.tolist(),counts.tolist()),key=lambda x:(-x[1],x[0]))
    winner,n=order[0] if order else (0,0);second=order[1][1] if len(order)>1 else 0
    fraction=n/max(1,len(mapped));margin=(n-second)/max(1,len(mapped));geometry=len(mapped)/max(1,total_rays)
    tests=dict(enough_geometry=geometry>=s['min_geometry_fraction'],enough_rays=len(mapped)>=s['min_rays'],majority=fraction>=s['min_owner_fraction'],margin=margin>=s['min_owner_margin'])
    return dict(owner=int(winner) if all(tests.values()) else 0,top_candidate=int(winner),accepted_rays=len(mapped),total_rays=int(total_rays),
                geometry_fraction=float(geometry),owner_fraction=float(fraction),owner_margin=float(margin),tests=tests,
                assignment_histogram={str(k):int(v) for k,v in zip(*np.unique(mapped,return_counts=True))})


def span(camera_centers,views,center):
    if len(views)<2:return 0.
    d=camera_centers[views]-center;d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    return float(np.degrees(np.arccos(np.clip((d@d.T).min(),-1,1))))


def confirmed_owners(detections,track_centers,cameras,settings=None):
    s={**DEFAULTS,**(settings or {})};kept={};audit=[]
    for k,center in sorted(track_centers.items()):
        observations=[r for r in detections if r['owner']==k];views=sorted({r['view'] for r in observations});angle=span(cameras,views,center)
        threshold=s['min_views']
        if isinstance(threshold,dict):threshold=threshold[k]
        ok=len(views)>=threshold and angle>=s['min_angle']
        audit.append(dict(source_track_id=int(k),qualifying_views=len(views),angular_span=angle,independently_countable=bool(ok),
                          reason='whole_detection_ownership_supported' if ok else 'insufficient_whole_detection_support'))
        if ok:kept[k]=observations
    return kept,audit


def assign_votes(votes,owner_ids,settings=None):
    s={**DEFAULTS,**(settings or {})};n=votes.shape[0];assignment=np.zeros(n,np.int32)
    if votes.shape[1]==0:return assignment,np.zeros(n),np.zeros(n)
    best=votes.argmax(1);wins=votes[np.arange(n),best];purity=wins/np.maximum(votes.sum(1),1)
    valid=(wins>=s['min_point_votes'])&(purity>=s['min_point_purity'])
    assignment[valid]=np.array(owner_ids,dtype=np.int32)[best[valid]]
    return assignment,wins,purity
