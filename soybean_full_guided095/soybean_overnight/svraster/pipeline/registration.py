"""Geometry-only similarity registration proposals; never self-certify a mapping."""
import itertools
import numpy as np
from scipy.spatial import cKDTree


def similarity(source,target):
    a=np.asarray(source,float);b=np.asarray(target,float)
    ma=a.mean(0);mb=b.mean(0);x=a-ma;y=b-mb
    u,s,vt=np.linalg.svd(y.T@x/len(a));d=np.ones(3);d[-1]=np.sign(np.linalg.det(u@vt));r=u@np.diag(d)@vt
    scale=(s*d).sum()/np.maximum((x*x).sum()/len(a),1e-20)
    t=np.eye(4);t[:3,:3]=scale*r;t[:3,3]=mb-scale*r@ma
    return t


def apply(points,t):return np.asarray(points)@np.asarray(t)[:3,:3].T+np.asarray(t)[:3,3]


def candidates(source,target,initial=()):
    rng=np.random.default_rng(2026)
    a=np.asarray(source,float);b=np.asarray(target,float)
    a=a[np.isfinite(a).all(1)];b=b[np.isfinite(b).all(1)]
    if len(a)<100 or len(b)<100:raise ValueError('At least 100 geometry points required for registration proposal')
    if len(a)>6000:a=a[rng.choice(len(a),6000,replace=False)]
    if len(b)>6000:b=b[rng.choice(len(b),6000,replace=False)]
    ca=np.median(a,axis=0);cb=np.median(b,axis=0)
    # Eigenvectors give candidate orientations; enumerate 24 proper axis maps.
    _,va=np.linalg.eigh(np.cov((a-ca).T));_,vb=np.linalg.eigh(np.cov((b-cb).T))
    scale=np.median(np.linalg.norm(b-cb,axis=1))/max(np.median(np.linalg.norm(a-ca,axis=1)),1e-12)
    starts=list(initial)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            m=np.eye(3)[:,perm]@np.diag(signs);r=vb@m@va.T
            if np.linalg.det(r)<0:continue
            t=np.eye(4);t[:3,:3]=scale*r;t[:3,3]=cb-scale*r@ca;starts.append(t)
    tree=cKDTree(b);ranked=[]
    for t0 in starts:
        t=np.array(t0,float);start_scale=np.cbrt(abs(np.linalg.det(t[:3,:3])))
        for _ in range(30):
            distances,idx=tree.query(apply(a,t));keep=distances<=np.quantile(distances,.7)
            if keep.sum()<20:break
            new=similarity(a[keep],b[idx[keep]])
            newscale=np.cbrt(abs(np.linalg.det(new[:3,:3])))
            if not .5*start_scale<newscale<2*start_scale:break
            delta=np.max(np.abs(new-t));t=new
            if delta<1e-7:break
        transformed=apply(a,t);forward=tree.query(transformed)[0];reverse=cKDTree(transformed).query(b)[0]
        score=float(np.quantile(forward,.7)+np.quantile(reverse,.7))
        ranked.append(dict(matrix=t.tolist(),score=score,
            source_to_prediction_median=float(np.median(forward)),prediction_to_source_median=float(np.median(reverse))))
    ranked.sort(key=lambda r:r['score'])
    return ranked[:5]
