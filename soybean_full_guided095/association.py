"""Associate 2D instances through shared, mask-supported surface points.
One track cannot contain two different detections from the same view.
No ground-truth input or desired count is accepted.
"""
import numpy as np
from collections import Counter


def associate(labels,points,camera_centers,min_points=32, angle_weight=False, link=False):
    directions = camera_centers - np.median(points, axis=0)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    angles = np.degrees(np.arccos(np.clip(directions @ directions.T, -1, 1)))
    n,nviews=labels.shape;nodes=[];node_lookup={};areas=[]
    for v in range(nviews):
        ids,counts=np.unique(labels[:,v][labels[:,v]>0],return_counts=True)
        for k,c in zip(ids,counts):
            if c<8:continue
            node_lookup[v,int(k)]=len(nodes);nodes.append((v,int(k)));areas.append(int(c))
    areas=np.array(areas);edges=[]
    for v in range(nviews):
        for w in range(v+1,nviews):
            valid=(labels[:,v]>0)&(labels[:,w]>0)
            if not valid.any():continue
            pairs,counts=np.unique(np.column_stack((labels[valid,v], labels[valid,w])),axis=0,return_counts=True)
            proposed=[]
            for (kv,kw),c in zip(pairs,counts):
                a=node_lookup.get((v,int(kv)));b=node_lookup.get((w,int(kw)))
                if a is None or b is None or c<8:continue
                small=c/min(areas[a],areas[b]);large=c/max(areas[a],areas[b])
                if (small>=.35 and large>=.10) or (link and small>=.60 and large>=.05 and c>=12):
                    # Prefer shared evidence over a moderate baseline when joining graph components.
                    weight = 1 + .25 * np.exp(-((angles[v,w]-25)/20)**2) if angle_weight else 1
                    proposed.append((weight*2*c/(areas[a]+areas[b]),int(c),a,b))
            # Keep reciprocal best correspondence within this camera pair.
            best={}
            for edge in proposed:
                score,c,a,b=edge
                for node in (a,b):
                    if node not in best or (score,c,-a,-b)>(best[node][0],best[node][1],-best[node][2],-best[node][3]):best[node]=edge
            for edge in proposed:
                if best[edge[2]]==edge and best[edge[3]]==edge:edges.append(edge)
    edges.sort(key=lambda e:(-e[0],-e[1],e[2],e[3]))
    parent=np.arange(len(nodes));members=[{v:k} for v,k in nodes];blocked=0
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    for _,_,a,b in edges:
        a,b=root(a),root(b)
        if a==b:continue
        common=members[a].keys()&members[b].keys()
        if any(members[a][v]!=members[b][v] for v in common):blocked+=1;continue
        if len(members[a])<len(members[b]):a,b=b,a
        parent[b]=a;members[a].update(members[b]);members[b]={}
    roots=sorted({root(i) for i in range(len(nodes))});rmap={r:i+1 for i,r in enumerate(roots)}
    mapped=np.zeros_like(labels,dtype=np.int32)
    for i,(v,k) in enumerate(nodes):mapped[labels[:,v]==k,v]=rmap[root(i)]
    winning=np.zeros(n,np.int32);votes=np.zeros(n,np.int32);purity=np.zeros(n,np.float32)
    for start in range(0,n,32768):
        for j,row in enumerate(mapped[start:start+32768],start):
            c=Counter(row[row>0].tolist())
            if c:
                k,num=min(c.items(),key=lambda x:(-x[1],x[0]));winning[j]=k;votes[j]=num;purity[j]=num/sum(c.values())
    assignment=np.zeros(n,np.int32);rows=[];rejected_tracks=0
    for root_id in roots:
        tid=rmap[root_id];selected=np.flatnonzero((winning==tid)&(votes>=3)&(purity>=.6))
        # A graph node can be linked by a few overlapping points. Count a view
        # only if it supports the FINAL assigned surface, not the whole root.
        evidence={v:k for v,k in members[root_id].items()
                  if np.count_nonzero(labels[selected,v]==k)>=max(8,int(np.ceil(.10*len(selected))))}
        views=sorted(evidence)
        if len(selected)<min_points or len(views)<3:rejected_tracks+=1;continue
        center=np.median(points[selected],axis=0);d=camera_centers[views]-center
        d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
        angle=float(np.degrees(np.arccos(np.clip((d@d.T).min(),-1,1))))
        if angle<10:rejected_tracks+=1;continue
        pod=len(rows)+1;assignment[selected]=pod
        rows.append(dict(pod_id=pod,points=len(selected),unique_views=len(views),max_view_angle=angle,
            median_vote_purity=float(np.median(purity[selected])),x=float(center[0]),y=float(center[1]),z=float(center[2]),
            observations=[dict(view=v,instance_id=evidence[v]) for v in views]))
    return assignment,rows,dict(observation_nodes=len(nodes),candidate_edges=len(edges),
        conflicting_track_merges_blocked=blocked,unsupported_tracks=rejected_tracks,
        min_points=min_points, angle_weight=angle_weight, link=link)
