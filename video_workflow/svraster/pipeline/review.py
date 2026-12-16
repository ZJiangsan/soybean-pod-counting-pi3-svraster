import argparse,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import read,write
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    manifest=read(a.run/'camera_manifest.json');tracks=read(a.run/'counting/tracks.json');mapping={}
    for track in tracks:
        for o in track['observations']:mapping[o['view'],o['instance_id']]=track['pod_id']
    out=a.run/'reviews';out.mkdir(exist_ok=True);registered=a.run/'associated_masks';registered.mkdir(exist_ok=True)
    for view,frame in enumerate(manifest['frames']):
        with Image.open(frame['source']) as im:rgb=np.array(im.convert('RGB'))
        with Image.open(a.run/'masks/instance_ids'/f'{frame["id"]}.png') as im:ids=np.array(im)
        local=read(a.run/'masks/metadata'/f'{frame["id"]}.json');global_ids=np.zeros(ids.shape,np.uint16)
        colors=rgb.copy();text=[]
        for e in local['instances']:
            chosen=ids==e['id'];pod=mapping.get((view,e['id']),0)
            color=np.random.default_rng(2026+pod).integers(40,256,3) if pod else np.array([255,180,0])
            colors[chosen]=(.5*colors[chosen]+.5*color).astype(np.uint8)
            if pod:global_ids[chosen]=pod
            text.append((tuple(e['bbox_xyxy'][:2]),f'P{pod}' if pod else f'U{e["id"]}'))
        overlay=Image.fromarray(colors);draw=ImageDraw.Draw(overlay)
        try:font=ImageFont.truetype('DejaVuSans.ttf',max(16,frame['height']//90))
        except OSError:font=ImageFont.load_default()
        for xy,label in text:draw.text(xy,label,fill='white',font=font,stroke_width=1,stroke_fill='black')
        overlay.thumbnail((1200,1600));overlay.save(out/f'{frame["id"]}.jpg',quality=90)
        Image.fromarray(global_ids).save(registered/f'{frame["id"]}.png')
    with zipfile.ZipFile(a.run/'review_package.zip','w',zipfile.ZIP_DEFLATED) as z:
        for folder in ('reviews','model_checks'):
            for f in (a.run/folder).glob('*'):
                if f.is_file():z.write(f,str(f.relative_to(a.run)))
        for filename in ('camera_manifest.json','model_checks.json','counting/counts.json','counting/pods.csv','counting/tracks.json',
            'counting/fragment_merge_audit.json','counting/contact_merge_audit.json','counting/view_support.json','projection/settings.json','projection/complete.json',
            'evaluation/evaluation.json','evaluation/PROVISIONAL_position_metrics.json','evaluation/registration_candidates.json','environment.json'):
            f=a.run/filename
            if f.exists():z.write(f,filename)
    print('REVIEW_PACKAGE',a.run/'review_package.zip',flush=True)
