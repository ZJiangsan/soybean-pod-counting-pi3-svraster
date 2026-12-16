"""Conservative isolation filter on POD INSTANCES, never raw surface blobs.
Geometry-only evidence; no gravity assumption, ground truth or desired count.
"""
import argparse,csv,shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree,connected_components
from common import read,write,write_ply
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


def filter_run(source,out,enabled=True):
    source=Path(source);out=Path(out)
    if out.exists():raise FileExistsError('Output must be new; source results are never overwritten')
    with np.load(source/'projection/fused_surface.npz') as f:points=f['points']
    with np.load(source/'counting/assignments.npz') as f:assignment=f['assignment'];labels=f['labels']
    rows=read(source/'counting/tracks.json');counts=read(source/'counting/counts.json')
    if len(points)!=len(assignment) or len({r['pod_id'] for r in rows})!=len(rows):raise ValueError('Invalid geometry/instance data')
    if not np.isfinite(points).all():raise ValueError('Nonfinite geometry')
    if {int(k) for k in np.unique(assignment) if k>0}!={r['pod_id'] for r in rows}:raise ValueError('Assignments and track IDs differ')
    if counts['estimated_pod_count']!=len(rows):raise ValueError('Source count and tracks differ')
    result,retained,audit=filter_instances(points,assignment,rows,enabled);out.mkdir(parents=True);folder=out/'counting';folder.mkdir()
    for name in ('projection','masks','model_checks'):
        if (source/name).exists():(out/name).symlink_to((source/name).resolve(),target_is_directory=True)
    for name in ('camera_manifest.json','model_checks.json','environment.json'):
        if (source/name).exists():shutil.copy2(source/name,out/name)
    colors=np.full((len(points),3),130,np.uint8)
    for r in rows:colors[assignment==r['pod_id']]=np.random.default_rng(2026+r['pod_id']).integers(40,256,3)
    good=result>0;excluded=(assignment>0)&(result==0)
    fullcolors=colors.copy();fullcolors[excluded]=[130,130,130]
    write_ply(folder/'pods_instances.ply',points[good],colors[good],result[good])
    write_ply(folder/'all_pods_with_unresolved.ply',points,fullcolors,result)
    write_ply(folder/'excluded_spatial_instances.ply',points[excluded],colors[excluded],assignment[excluded])
    for r in retained:
        take=result==r['pod_id'];write_ply(folder/'pods'/f'pod_{r["pod_id"]:04}.ply',points[take],colors[take],result[take])
    np.savez_compressed(folder/'assignments.npz',assignment=result,labels=labels)
    write(folder/'tracks.json',retained);write(folder/'spatial_filter_audit.json',audit)
    write(folder/'excluded_spatial_tracks.json',[r for r in rows if r['pod_id'] in audit['excluded_instance_ids']])
    for name in ('detection_ownership.json','track_qualification.json','unconfirmed_source_tracks.json','ownership_settings.json'):
        if (source/'counting'/name).exists():shutil.copy2(source/'counting'/name,folder/name)
    fields=['pod_id','points','unique_views','max_view_angle','median_vote_purity','x','y','z']
    with (folder/'pods.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in retained])
    report={**counts,'pipeline_version':'whole_mask_ownership_spatial','before_spatial_filter_count':len(rows),'estimated_pod_count':len(retained),
            'spatial_excluded_instances':len(rows)-len(retained),'assigned_points':int(good.sum()),'unresolved_points':int((~good).sum()),
            'spatial_filter':audit,'physical_count_verified':False,'gt_used':False,
            'note':'Whole-mask ownership followed by conservative instance-center isolation filtering. Exclusions preserved for review; no desired count used.'}
    write(folder/'counts.json',report);write(out/'comparison_with_previous.json',dict(previous_count=len(rows),new_count=len(retained),gt_used_in_prediction=False))
    print('SPATIAL_FILTER_COMPLETE',json_summary(audit),flush=True);return report


def json_summary(audit):
    return {k:audit[k] for k in ('applied','excluded_instance_ids','reason','review_required')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--disabled',action='store_true');a=p.parse_args();filter_run(a.run,a.out,not a.disabled)
