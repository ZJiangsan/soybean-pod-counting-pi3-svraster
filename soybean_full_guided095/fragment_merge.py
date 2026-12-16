"""Conservative fragment reconciliation from geometry AND repeated 2D evidence.
No GT, nearest-centroid matching, or target-count parameter is accepted.
Different local IDs in a view are evidence, not an unconditional global veto.
"""
import numpy as np
from scipy.spatial import cKDTree


def view_summary(labels, indices):
    result={}
    for view in range(labels.shape[1]):
        ids,counts=np.unique(labels[indices,view],return_counts=True)
        pos=ids>0;ids,counts=ids[pos],counts[pos]
        if counts.sum()<max(8,int(np.ceil(.15*len(indices)))):continue
        result[view]={int(k):int(c) for k,c in zip(ids,counts)}
    return result


def angular_span(centers,views,center):
    if len(views)<2:return 0.
    d=centers[views]-center;d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    return float(np.degrees(np.arccos(np.clip((d@d.T).min(),-1,1))))


def pair_evidence(points,ia,ib,labels,centers,voxel):
    p,q=points[ia],points[ib]
    gap=np.linalg.norm(np.maximum(np.maximum(p.min(0)-q.max(0),q.min(0)-p.max(0)),0))
    if gap>5*voxel:return None
    d1=cKDTree(q).query(p)[0];d2=cKDTree(p).query(q)[0]
    ca,cb=int((d1<=5*voxel).sum()),int((d2<=5*voxel).sum())
    fa,fb=ca/len(p),cb/len(q)
    if min(ca,cb)<6 or min(fa,fb)<.01 or max(fa,fb)<.15:return None
    sa,sb=view_summary(labels,ia),view_summary(labels,ib)
    same=[];separate=[];uncertain=[]
    for v in sorted(sa.keys()&sb.keys()):
        a,b=sa[v],sb[v];na,nb=sum(a.values()),sum(b.values())
        # Both fragments must independently put most of their visible points
        # in the SAME mask. Merely touching in 3D is insufficient.
        shared=[k for k in a.keys()&b.keys() if min(a[k]/na,b[k]/nb)>=.6]
        ka=max(a,key=a.get);kb=max(b,key=b.get)
        if shared:same.append(v)
        elif ka!=kb and a[ka]/na>=.8 and b[kb]/nb>=.8 and a.get(kb,0)/na<=.1 and b.get(ka,0)/nb<=.1:
            separate.append(v)
        else:uncertain.append(v)
    midpoint=np.median(np.vstack((p,q)),axis=0)
    angle=angular_span(centers,same,midpoint)
    # Bound growth to prevent a chain of contacting pods collapsing together.
    extent=lambda x:float(np.linalg.norm(np.quantile(x,.95,axis=0)-np.quantile(x,.05,axis=0)))
    growth=extent(np.vstack((p,q)))/max(extent(p),extent(q),voxel)
    ratio=len(same)/max(1,len(same)+len(separate))
    accepted=(len(same)>=3 and angle>=10 and len(separate)<=1 and ratio>=.85 and growth<=1.35)
    return dict(accepted=bool(accepted),contact_points=[ca,cb],contact_fractions=[fa,fb],
                same_mask_views=same,separate_mask_views=separate,uncertain_views=uncertain,
                same_mask_angular_span=angle,same_mask_fraction=ratio,extent_growth=growth,
                reason='geometry_and_multiview_same_mask' if accepted else 'insufficient_or_conflicting_image_evidence')


def reconcile(points,assignment,rows,labels,centers,voxel):
    parent=list(range(len(rows)));sets=[np.flatnonzero(assignment==r['pod_id']) for r in rows]
    sources=[[r['pod_id']] for r in rows];observations=[list(r['observations']) for r in rows]
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    candidates=[];audit=[]
    for i in range(len(rows)):
        for j in range(i+1,len(rows)):
            e=pair_evidence(points,sets[i],sets[j],labels,centers,voxel)
            if e is not None:
                audit.append(dict(track_a=rows[i]['pod_id'],track_b=rows[j]['pod_id'],phase='candidate',**e))
                if e['accepted']:candidates.append((len(e['same_mask_views']),min(e['contact_fractions']),i,j))
    for _,_,i,j in sorted(candidates,reverse=True):
        a,b=root(i),root(j)
        if a==b:continue
        # Recheck complete accumulated groups to prevent transitive joins
        # overriding separation evidence from an earlier member.
        e=pair_evidence(points,sets[a],sets[b],labels,centers,voxel)
        if e is None:continue
        audit.append(dict(source_tracks_a=list(sources[a]),source_tracks_b=list(sources[b]),phase='group_recheck',merged=e['accepted'],**e))
        if not e['accepted']:continue
        parent[b]=a;sets[a]=np.concatenate((sets[a],sets[b]));sources[a]+=sources[b];observations[a]+=observations[b]
    result=[];out=np.zeros_like(assignment)
    for r in sorted({root(i) for i in range(len(rows))}):
        ix=sets[r];center=np.median(points[ix],axis=0)
        # Preserve split local masks in merged tracks without pretending that
        # one view supplied several independent confirmations.
        obs=sorted({(o['view'],o['instance_id']) for o in observations[r]})
        obs=[(v,k) for v,k in obs if np.count_nonzero(labels[ix,v]==k)>=8]
        views=sorted({v for v,k in obs});agree=np.zeros(len(ix),int)
        for v in views:agree+=np.isin(labels[ix,v],[k for w,k in obs if w==v])
        positive=(labels[ix]>0).sum(1)
        row=dict(pod_id=len(result)+1,points=len(ix),unique_views=len(views),max_view_angle=angular_span(centers,views,center),
                 median_vote_purity=float(np.median(agree/np.maximum(positive,1))),
                 x=float(center[0]),y=float(center[1]),z=float(center[2]),source_track_ids=sources[r],
                 observations=[dict(view=v,instance_id=k) for v,k in obs])
        out[ix]=row['pod_id'];result.append(row)
    return out,result,audit
