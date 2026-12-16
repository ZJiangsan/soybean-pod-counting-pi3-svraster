from pathlib import Path
import os,sys,subprocess,time,socket,random
import numpy as np
from common import read,write
from benchmark import frames,image_key
here=Path(__file__).resolve().parent
home=Path.home()
root=home/'FieldSoybeanVideoRuns'
cases=read(here/'cases.json')
order=list(range(28))
random.Random(20261215).shuffle(order)
def source(c):
    src=root/'soybean_full_guided095.W53klail'/str(c['index'])/'counting/camera_manifest.json'
    if not src.is_file():
        src=root/'soy_col28_native_tDRXgrXv'/str(c['index'])/'camera_manifest.json'
    a=read(src)['frames']
    original=read(Path(c['folder'])/'camera_manifest.json')['frames']
    if [f['id'] for f in a]!=c['ids'] or [f['id'] for f in original]!=c['ids']:raise ValueError(src)
    for f,g in zip(a,original):
        if (f['training_index'] is None)!=(g['training_index'] is None):raise ValueError(f['id'])
        if not Path(g['source']).is_file():raise FileNotFoundError(g['source'])
        if Path(f['source']).is_file() and image_key(f)!=image_key(g):raise ValueError('Image mismatch '+f['id'])
        f['source']=g['source']
    return a
def check():
    assert len(set(c['name'] for c in cases))==len(cases)==28
    assert sum(len(source(c)) for c in cases)==2608
    print('Verified 28 full-view lists, 2608 frames and split membership')
def run(out,i):
    c=cases[i]; a=source(c); run=out/str(i); run.mkdir()
    mode=(out/'experiment').read_text().strip()
    write(run/'camera_manifest.json',dict(frames=a))
    split={'train':[],'test':[]}
    (run/'frames').mkdir();(run/'geometry').mkdir()
    keys={}
    for f in a:
        p=Path(f['source']);name=f['id']+p.suffix.lower()
        (run/'frames'/name).symlink_to(p.resolve(strict=True))
        split['test' if f['training_index'] is None else 'train'].append('images/'+name)
        keys[f['id']]=image_key(f)
    write(run/'split.json',split)
    methods=['guided','colmap'] if mode=='paired' else ['guided']
    if i in order[:14]:methods.reverse()
    res=dict(name=c['name'],index=i,frames=len(a),mode=mode,order=','.join(methods),
        node=socket.gethostname(),cpu=next((v.split(':',1)[-1].strip() for v in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in v),'unknown'),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip().replace('\n',', '),
        archived_colmap_s=c['archived'])
    py=sys.executable
    nerf=home/'venvs/camera_export/bin/python'
    col=home/'venvs/tomato_colmap/bin/python'
    def stage(key,*cmd):
        start=time.perf_counter()
        subprocess.run(cmd,check=True)
        res[key]=time.perf_counter()-start
    for method in methods:
        if method=='guided':
            start=time.perf_counter()
            stage('pi3_s',py,'-u',here/'pi3_frontend_seg7.py','--data',run/'frames','--out',run/'processed','--pi3_root',home/'Pi3','--ckpt',home/'Pi3/model.safetensors','--pixel_limit','255000','--max_frames','120','--no_seed_cloud')
            stage('split_s',py,here/'assign.py',run)
            stage('export_s',nerf,here/'export_pi3.py',run/'processed',run/'initial/data')
            stage('ba_s',py,'-u',here/'refine.py',run/'initial/data',run/'geometry')
            res['guided_s']=time.perf_counter()-start
            branch=run/'geometry'
            res['tracks']=read(branch/'ba_audit.json')['triangulated_tracks']
        else:
            branch=run/'colmap'
            stage('colmap_s',col,'-u',here/'colmap_baseline.py',run,branch)
            if read(branch/'registration.json')['missing']:raise ValueError('Incomplete registration')
        got=frames(branch)
        if set(got)!=set(keys):raise ValueError('Frame set changed')
        for k,f in got.items():
            if image_key(f)!=keys[k] or not np.isfinite(f['pose']).all():raise ValueError(k)
        write(run/(method+'.json'),res)
    write(run/'result.json',res)
    print(res)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:run(Path(sys.argv[1]),int(sys.argv[2]))
