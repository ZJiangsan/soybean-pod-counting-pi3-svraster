"""Compare RGB inputs independently of masks/GT before linking completed RGB stages."""
import json
from pathlib import Path
import numpy as np

def check_rgb(candidate,run):
    candidate=Path(candidate);run=Path(run)
    def read(p):return json.loads(p.read_text())
    needed=['train.complete.json','mesh.complete.json','render.complete.json','model/checkpoints/iter020000_model.pt',
            'model/mesh/iter020000/surface.ply','input_fingerprint.json','camera_manifest.json','settings.json']
    missing=[n for n in needed if not (candidate/n).is_file()]
    if missing:return False,'Missing completed RGB files: '+', '.join(missing)
    old=read(candidate/'settings.json');new=read(run/'settings.json')
    for key in ['repo_commit','iterations','resolution_downscale','alpha_threshold']:
        if old.get(key)!=new.get(key):return False,'RGB/extraction setting differs: '+key
    if read(candidate/'input_fingerprint.json')['images']!=read(run/'input_fingerprint.json')['images']:
        return False,'Source RGB image hashes differ'
    a=read(candidate/'camera_manifest.json');b=read(run/'camera_manifest.json')
    if a['training_names']!=b['training_names'] or len(a['frames'])!=len(b['frames']):return False,'Train split or frame count differs'
    for f,g in zip(a['frames'],b['frames']):
        if any(f[k]!=g[k] for k in ['id','width','height','training_index']):return False,'Frame identity differs'
        for key in ['pose','intrinsics','distortion']:
            if not np.allclose(f[key],g[key],rtol=0,atol=1e-7):return False,'Camera calibration differs: '+key
        if not (candidate/'rendered'/(f['id']+'.npz')).is_file():return False,'Missing cached render '+f['id']
    return True,'RGB hashes, calibrated poses, intrinsics, split, settings and completed files match; mask weights may differ'
