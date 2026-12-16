import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
def project(points,frame):
    pose=np.array(frame['pose']);q=(points-pose[:3,3])@pose[:3,:3];z=-q[:,2]
    fx,fy,cx,cy=frame['intrinsics'];k1,k2,k3,k4,p1,p2=frame['distortion'];safe=np.maximum(z,1e-12)
    x=q[:,0]/safe;y=-q[:,1]/safe;r=x*x+y*y;rad=1+r*(k1+r*(k2+r*(k3+r*k4)))
    return np.column_stack((fx*(x*rad+2*p1*x*y+p2*(r+2*x*x))+cx,
        fy*(y*rad+p1*(r+2*y*y)+2*p2*x*y)+cy)),z


SETTINGS=dict(min_instances=10,min_main_fraction=.80,max_removed_fraction=.05,gap_multiplier=4.,pod_extent_multiplier=3.,separation_margin=1.25)


def filter_instances(points,assignment,rows,enabled=True):
    output=assignment.copy();audit=dict(enabled=bool(enabled),settings=SETTINGS,applied=False,excluded_instance_ids=[],review_required=False,gt_used=False)
    if not enabled:audit['reason']='Disabled by user';return output,list(rows),audit
    n=len(rows)
    if n<SETTINGS['min_instances']:
        audit.update(reason='Too few instances to establish a dominant spatial group',review_required=True);return output,list(rows),audit
    if n>2000:raise ValueError('Unexpected instance count >2000; review data before spatial filtering')
    indices=[np.flatnonzero(assignment==r['pod_id']) for r in rows]
    if any(not len(ix) for ix in indices):raise ValueError('Track without assigned points')
    centers=np.array([np.median(points[ix],axis=0) for ix in indices])
    extents=np.array([np.linalg.norm(np.quantile(points[ix],.95,axis=0)-np.quantile(points[ix],.05,axis=0)) for ix in indices])
    distance=cdist(centers,centers);positive=distance[distance>0];eps=max(float(np.median(positive))*1e-9,1e-12) if len(positive) else 1e-12
    safe=distance.copy();safe[(safe==0)&~np.eye(n,dtype=bool)]=eps
    edges=np.sort(minimum_spanning_tree(csr_matrix(safe)).data)
    # The largest 10% of MST edges must not set their own outlier threshold.
    core=edges[:max(1,int(np.ceil(.90*len(edges))))]
    median=float(np.median(core));q1,q3=np.quantile(core,[.25,.75]);extent=float(np.median(extents[extents>0])) if np.any(extents>0) else eps
    threshold=max(SETTINGS['gap_multiplier']*median,float(q3+3*(q3-q1)),SETTINGS['pod_extent_multiplier']*extent,eps)
    graph=(distance<=threshold)&~np.eye(n,dtype=bool);count,group=connected_components(csr_matrix(graph),directed=False)
    sizes=np.bincount(group);main=int(sizes.argmax());main_indices=np.flatnonzero(group==main);cap=max(1,int(np.floor(SETTINGS['max_removed_fraction']*n)))
    audit.update(cluster_distance=threshold,typical_mst_gap=median,median_pod_extent=extent,cluster_sizes=sizes.tolist(),main_fraction=float(sizes[main]/n),maximum_automatic_removals=cap)
    if count==1:audit['reason']='All pod instances belong to one spatial group';return output,list(rows),audit
    if sizes[main]/n<SETTINGS['min_main_fraction']:
        audit.update(reason='No sufficiently dominant group; all pods retained',review_required=True);return output,list(rows),audit
    main_points=np.concatenate([points[indices[i]] for i in main_indices]);tree=cKDTree(main_points);candidates=[];records=[]
    for c,size in enumerate(sizes):
        if c==main:continue
        members=np.flatnonzero(group==c);nearest=float(distance[np.ix_(members,main_indices)].min())
        candidate_points=np.concatenate([points[indices[i]] for i in members]);surface_gap=float(np.quantile(tree.query(candidate_points)[0],.10))
        eligible=bool(size<=cap and nearest>SETTINGS['separation_margin']*threshold and surface_gap>max(2*extent,2*median))
        record=dict(instance_ids=[rows[i]['pod_id'] for i in members],instances=int(size),nearest_main_center_distance=nearest,
                    surface_gap_q10=surface_gap,eligible_for_exclusion=eligible)
        records.append(record)
        if eligible:candidates.extend(record['instance_ids'])
    audit['separated_groups']=records
    if len(candidates)>cap:
        audit.update(reason='Too many candidate exclusions; all pods retained',review_required=True);return output,list(rows),audit
    if not candidates:
        audit.update(reason='Separated groups lack strong outlier evidence; all pods retained',review_required=True);return output,list(rows),audit
    output[np.isin(output,candidates)]=0;filtered=[r for r in rows if r['pod_id'] not in candidates]
    audit.update(applied=True,excluded_instance_ids=sorted(candidates),reason='Small groups strongly separated from dominant plant pod group',
                 review_required=True,spatial_exclusion_verified=False)
    return output,filtered,audit


