"""Exploratory surface recovery. Run on Trinity with Python + NumPy + SciPy."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import csv,tempfile,zipfile,sys
def evaluate(x,a,b):
    if x.shape!=(len(a),3) or b.shape!=a.shape or not np.isfinite(x).all():raise ValueError('Invalid arrays')
    pts=x[b>0].astype(float)
    tree=cKDTree(pts)
    step=tree.query(pts,k=2)[0][:,1]
    unit=np.median(step[step>0])
    if not np.isfinite(unit):raise ValueError('No valid surface spacing')
    d=tree.query(x)[0]/unit
    out=b.astype(np.int32).copy()
    rows=[]
    for k in np.unique(a[a>0]):
        ii=np.where(a==k)[0]
        n=int((b[ii]>0).sum())
        gap=float(np.median(d[ii]))
        keep=n<=.05*len(ii) and gap>=10
        uid=0
        if keep:
            uid=int(out.max())+1
            out[ii[b[ii]==0]]=uid
        rows.append(dict(id15=int(k),points=len(ii),shared=n,median_gap=round(gap,4),added=int(keep),new_id=uid))
    assert (out[b>0]==b[b>0]).all()
    return out,rows
def save(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def count(a):return len(np.unique(a[a>0]))

import sweep
from common import read,write
from fragment_merge import view_summary,angular_span
def compare(x,y):
 same=[];diff=[]
 for v in sorted(x.keys()&y.keys()):
  a,b=x[v],y[v];i,j=max(a,key=a.get),max(b,key=b.get)
  if i==j and min(a[i]/sum(a.values()),b[j]/sum(b.values()))>=.6:same.append(v)
  if i!=j and min(a[i]/sum(a.values()),b[j]/sum(b.values()))>=.8 and max(a.get(j,0)/sum(a.values()),b.get(i,0)/sum(b.values()))<=.1:diff.append(v)
 return same,diff
def audit(out,name,x,a,b,labels,frames,targets):
 assert labels.shape==(len(x),len(frames))
 groups={int(j):np.where(b==j)[0] for j in np.unique(b[b>0])}
 for t in targets:
  j=int(t['new_id']);mask=a==int(t['id15'])
  assert j not in groups and mask.sum()==int(t['points']) and (mask&(b>0)).sum()==int(t['shared'])
  groups[j]=np.where(mask&(b==0))[0]
 views={k:view_summary(labels,ii) for k,ii in groups.items()}
 cams=np.array([f['pose'] for f in frames])[:,:3,3].astype(float)
 trees={k:cKDTree(x[ii]) for k,ii in groups.items()}
 photos={};records=[];sheets={}
 for t in targets:
  k=int(t['new_id']);ii=groups[k];center=np.median(x[ii],0)
  pairs=[]
  for j,jj in groups.items():
   if j==k:continue
   same,diff=compare(views[k],views[j])
   gap=np.percentile(trees[j].query(x[ii])[0],10)
   pairs.append((float(gap),j,same,diff))
  pairs.sort()
  for rank,(gap,j,same,diff) in enumerate(pairs,1):
   if rank<=5 or same:
    records.append(dict(name=name,candidate=k,other=j,other_is_added=int(j>b.max()),rank=rank,gap10=gap,same=len(same),distinct=len(diff),same_span=angular_span(cams,same,center),distinct_span=angular_span(cams,diff,center),same_frames=' '.join(frames[v]['id'] for v in same),distinct_frames=' '.join(frames[v]['id'] for v in diff)))
 return records

def decide(rows):
    def strong(n,span,m):
        return n>=3 and span>=10 and m<=1 and n>=.85*(n+m)
    near=next(r for r in rows if int(r['rank'])==1)
    veto=any(strong(int(r['same']),float(r['same_span']),int(r['distinct'])) for r in rows)
    return not veto and strong(int(near['distinct']),float(near['distinct_span']),int(near['same']))

def process(out,i):
    case=read(out/'code/cases.json')[i]
    name=case['name']
    xyz,labels,frames,folder=sweep.run(out,out,i,case)
    def load(p):
        with np.load(folder/('views_%s.npz'%max(3,(len(frames)*p+99)//100))) as z:return z['mask']
    a,b=load(15),load(20)
    c,rows=evaluate(xyz,a,b)
    targets=[t for t in rows if t['added']]
    pairs=audit(folder,name,xyz,a,b,labels,frames,targets) if targets else []
    for t in targets:
        k=t['new_id']
        t['strict']=int(decide([r for r in pairs if r['candidate']==k]))
        if not t['strict']:c[c==k]=0
    if count(c)!=count(b)+sum(t['strict'] for t in targets):raise ValueError('Label mismatch')
    np.savez_compressed(folder/'strict.npz',assignment=c)
    run=out/str(i)
    if pairs:save(run/'pairs.csv',pairs)
    for r in rows:r.setdefault('strict',0)
    save(run/'surfaces.csv',rows)
    result=dict(name=name,frames=len(frames),base=count(b),alternative=count(a),candidates=len(targets),strict=count(c))
    write(run/'result.json',result)
    print(result)
if __name__=='__main__':process(Path(sys.argv[1]),int(sys.argv[2]))
