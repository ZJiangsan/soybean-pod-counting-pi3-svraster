"""Cache SVRaster depth/alpha using exact camera intrinsics, then sample TSDF vertices."""
import argparse,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).parent/'pipeline'))
from common import read,write
from geometry import pose4
sys.path.insert(0,str(a.repo))
import torch
from src.config import cfg,update_config
from src.cameras import MiniCam
from src.sparse_voxel_model import SparseVoxelModel
settings=read(a.run/'settings.json');model_dir=a.run/'model'
update_config(str(model_dir/'config.yaml'))
model=SparseVoxelModel(n_samp_per_vox=cfg.model.n_samp_per_vox,sh_degree=cfg.model.sh_degree,
    ss=cfg.model.ss,white_background=cfg.model.white_background,black_background=cfg.model.black_background)
model.load_iteration(str(model_dir),settings['iterations']);model.freeze_vox_geo()
out=a.run/'rendered';out.mkdir(exist_ok=True);checks=a.run/'rgb_checks';checks.mkdir(exist_ok=True);metrics=[]
manifest=read(a.run/'camera_manifest.json')
with torch.no_grad():
    for f in manifest['frames']:
        path=out/(f['id']+'.npz');fx,fy,cx,cy=f['intrinsics'];W=f['width'];H=f['height'];ds=settings['resolution_downscale']
        w=round(W/ds);h=round(H/ds);t=pose4(f['pose']);t[:3,1:3]*=-1
        cam=MiniCam(c2w=t.astype('f4'),fovx=2*np.arctan(W/(2*fx)),fovy=2*np.arctan(H/(2*fy)),
                    width=w,height=h,cx_p=cx/W,cy_p=cy/H,image_name=f['id'])
        if path.is_file():
            with np.load(path) as cache:metrics.append(dict(frame=f['id'],psnr=float(cache['psnr']),heldout=f['training_index'] is None))
            continue
        pkg=model.render(cam,output_depth=True,output_T=True)
        depth=pkg['raw_depth'][2].detach().cpu().numpy().astype('f4')
        mean=pkg['raw_depth'][0].detach().cpu().numpy().astype('f4')
        alpha=(1-pkg['raw_T']).squeeze().detach().cpu().numpy().astype('f4')
        rgb=pkg['color'].clamp(0,1).permute(1,2,0).detach().cpu().numpy()
        with Image.open(f['source']) as im:target=np.array(im.convert('RGB').resize((w,h),Image.Resampling.LANCZOS))
        psnr=float(-10*np.log10(max(np.mean((rgb-target/255.)**2),1e-12)))
        # Verify that raw depth is camera-z using the official depth2pts API.
        rd=cam.compute_rd();lookat=cam.lookat[:,None,None]
        if not torch.allclose((rd*lookat).sum(0),torch.ones((h,w),device='cuda'),atol=1e-4):
            raise ValueError('Official SVRaster ray parameterization changed; refusing a ray-distance/camera-z mixup')
        del rd,lookat
        np.savez_compressed(path,depth=depth,expected=mean,alpha=alpha,psnr=psnr)
        panel=Image.new('RGB',(w*2,h+30));panel.paste(Image.fromarray(target),(0,30));panel.paste(Image.fromarray((rgb*255).astype('uint8')),(w,30))
        ImageDraw.Draw(panel).text((10,5),f'{f["id"]} RGB | SVRaster: PSNR {psnr:.2f}; heldout={f["training_index"] is None}',fill='white')
        panel.thumbnail((1800,1800));panel.save(checks/(f['id']+'.jpg'),quality=90)
        metrics.append(dict(frame=f['id'],psnr=psnr,heldout=f['training_index'] is None))
        del pkg,cam;torch.cuda.empty_cache()
        print('SVRASTER_RENDER',f['id'],w,h,'PSNR',psnr,flush=True)
write(a.run/'rgb_metrics.json',dict(frames=metrics,heldout_mean_psnr=float(np.mean([m['psnr'] for m in metrics if m['heldout']])),
    note='Same held-out image names as original Nerfacto; their poses were estimated using the full scene. Not unseen-plant generalization.'))
