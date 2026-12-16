import argparse,copy,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent/'pipeline'))
from common import read,write,sha
from geometry import pose4

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
cfg=read(a.run/'settings.json');source=Path(cfg['source_run']);original=read(source/'camera_manifest.json')
frames=copy.deepcopy(original['frames']);data=a.run/'data';(data/'images').mkdir(parents=True,exist_ok=True)
all_frames=[];image_hashes={}
for f in frames:
    path=Path(f['source'])
    with Image.open(path) as im:
        im.load()
        if im.size!=(f['width'],f['height']):raise ValueError('Image dimensions changed: '+str(path))
    if not np.allclose(f['distortion'],0,atol=1e-12):
        raise ValueError('Nonzero distortion. Undistort BOTH source images and masks before this pinhole-only trial; do not silently drop coefficients.')
    t=pose4(f['pose']);fx,fy,cx,cy=f['intrinsics'];w=f['width'];h=f['height']
    if min(fx,fy)<=0:raise ValueError('Non-positive focal length')
    image_hashes[f['id']]=sha(path)
    link=data/'images'/(f['id']+path.suffix.lower())
    if not link.exists():link.symlink_to(path.absolute())
    entry=dict(file_path=str(link.relative_to(data)),w=w,h=h,transform_matrix=t.tolist(),
               camera_angle_x=float(2*np.arctan(w/(2*fx))),camera_angle_y=float(2*np.arctan(h/(2*fy))),cx_p=cx/w,cy_p=cy/h)
    all_frames.append(entry)
    f['source']=str(link)
names=set(original['training_names'])
train=[e for f,e in zip(frames,all_frames) if Path(f['source']).stem in names]
test=[e for f,e in zip(frames,all_frames) if Path(f['source']).stem not in names]
if not train or not test:raise ValueError('Cannot preserve original Nerfacto training/held-out split')
for name,selected in [('transforms_train.json',train),('transforms_test.json',test),('transforms.json',all_frames)]:
    write(data/name,dict(camera_model='OPENCV',frames=selected))
manifest={**original,'frames':frames,'geometry_backend':'svraster','pose_source':str(source/'camera_manifest.json'),
          'note':'Same optimized native OpenGL cameras and normalized world as the previous run. No new pose estimation.'}
write(a.run/'camera_manifest.json',manifest)
weights=Path(cfg['weights']);weight_sha=sha(weights)
fingerprint=dict(settings=cfg,source_manifest_sha256=sha(source/'camera_manifest.json'),weights_sha256=weight_sha,images=image_hashes)
old=a.run/'input_fingerprint.json'
if old.exists() and read(old)!=fingerprint:raise ValueError('Trial inputs changed; submit a new trial instead of mixing cached stages')
write(old,fingerprint)
reuse=source/'masks';valid=False
if (reuse/'settings.json').is_file():
    valid=read(reuse/'settings.json').get('checkpoint_sha256')==weight_sha
    for f in frames:
        m=reuse/'metadata'/(f['id']+'.json')
        if not m.is_file() or not (reuse/'instance_ids'/(f['id']+'.png')).is_file():valid=False;break
        record=read(m)
        if record.get('signature',{}).get('source_sha256')!=image_hashes[f['id']]:valid=False;break
        if any(not (reuse/e['mask']).is_file() for e in record['instances']):valid=False;break
if valid and not (a.run/'masks').exists():(a.run/'masks').symlink_to(reuse.absolute(),target_is_directory=True)
write(a.run/'preparation.json',dict(reused_masks=valid,weights_sha256=weight_sha,training_views=len(train),heldout_views=len(test),
    image_resolution='native; training/rendering downscale stored separately',distortion='all zero, explicitly verified',gt_used=False))
print('PREPARED',len(frames),'views; masks reused:',valid,flush=True)
