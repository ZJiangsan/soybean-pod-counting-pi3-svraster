"""Filter a common set of proximity proposals after the original mask pass."""
import numpy as np
from cleanup import cleanup
from fragment_merge import view_summary,angular_span
LEVELS=tuple(range(15,25))
METHODS=('mask','conservative','evidence','original','none')

def evidence(labels,ia,ib,cameras,center):
    a,b=view_summary(labels,ia),view_summary(labels,ib)
    same,split=[],[]
    for v in sorted(a.keys() & b.keys()):
        x,y=a[v],b[v]
        i,j=max(x,key=x.get),max(y,key=y.get)
        if min(x[i]/sum(x.values()),y[j]/sum(y.values()))>=.6:
            (same if i==j else split).append(v)
    angle=angular_span(cameras,same,center)
    return len(same),len(split),angle

def variants(xyz,labels,cameras,scale,ids):
    final,masks,near=cleanup(xyz,labels,cameras,scale,ids)
    masked=ids.copy()
    for m in masks:
        masked[ids==m['source']]=m['target']
    maps=dict(none=ids,mask=masked,original=final,conservative=masked.copy(),evidence=masked.copy())
    audit=[]
    replay=masked.copy()
    for pair in near:
        a,b=pair['source'],pair['target']
        ia,ib=np.flatnonzero(masked==a),np.flatnonzero(masked==b)
        replay[ia]=b
        same,split,angle=evidence(labels,ia,ib,cameras,np.median(xyz[np.r_[ia,ib]],axis=0))
        conservative=bool(len(ib)>=3*len(ia) and pair['median_gap']<=6*scale and pair['minimum_gap']<=3*scale)
        supported=bool(same>=2 and split==0 and angle>=10)
        if conservative:maps['conservative'][ia]=b
        if supported:maps['evidence'][ia]=b
        audit.append(dict(**pair,source_points=len(ia),target_points=len(ib),shared=same,
                          conflicting=split,angle=angle,conservative=conservative,evidence=supported))
    if not np.array_equal(replay,final):raise ValueError('Merge reconstruction mismatch')
    return maps,masks,audit
