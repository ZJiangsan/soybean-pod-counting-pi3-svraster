"""Frozen-scene adapter for the UNCHANGED GitHub proportional-dot function."""
import numpy as np
from scipy.spatial import cKDTree
from original_masks import proportional_dot_mask

SOURCE_COMMIT='e8854a24c3ca8f541f5cbd57c317f3edf1d96eb9'
SOURCE_GIT_BLOB='8bb3ce362704359a46d0cb7d80bc6b72b6d5d111'

def reduced_mask(mask,alpha):
    """Call upstream on a 0/255 mask, retaining its unclipped disk output."""
    mask=np.asarray(mask,bool)
    out=proportional_dot_mask(mask.astype(np.uint8)*255,alpha=alpha)>0
    return out,dict(method='github_proportional_dot_mask',fallback=False,
        outside_input_pixels=int((out&~mask).sum()),empty=not bool(out.any()))

def recovery_radius(core,voxel,alpha):
    if alpha==1:return float('inf')
    centered=core-core.mean(axis=0)
    _,_,axes=np.linalg.svd(centered,full_matrices=False)
    q=centered@axes.T
    extents=np.quantile(q,.95,axis=0)-np.quantile(q,.05,axis=0)
    width=float(np.sort(extents)[-2]) if len(extents)>1 else 0.
    return max(3*voxel,.5*(1-alpha)/alpha*width)

def recover(points,indices,core_indices,voxel,alpha):
    if alpha==1:return np.asarray(indices),None
    radius=recovery_radius(points[core_indices],voxel,alpha)
    distances=cKDTree(points[core_indices]).query(points[indices])[0]
    return np.asarray(indices)[distances<=radius],radius
