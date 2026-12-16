import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import read,write,sha
import mask_model

def export_instances(image,instances,root,stem,signature):
    """Highest score wins only in the ID image; individual masks preserve overlaps."""
    W,H=image.size;union=np.zeros((H,W),np.uint8);ids=np.zeros((H,W),np.uint16)
    overlay=np.array(image);entries=[]
    (root/'instances'/stem).mkdir(parents=True,exist_ok=True)
    for i,(score,box,mask) in enumerate(instances,1):
        if i>65535:raise ValueError('Too many instances for uint16 IDs')
        x0,y0,x1,y1=box
        if mask.shape!=(y1-y0,x1-x0):raise ValueError('Cropped mask size mismatch')
        filename=f'instances/{stem}/pod_{i:04}.png'
        Image.fromarray(mask.astype(np.uint8)*255).save(root/filename)
        union[y0:y1,x0:x1][mask]=255
        take=mask&(ids[y0:y1,x0:x1]==0);ids[y0:y1,x0:x1][take]=i
        patch=overlay[y0:y1,x0:x1];patch[take]=(.55*patch[take]+.45*np.array([0,255,0])).astype(np.uint8)
        entries.append(dict(id=i,score=score,bbox_xyxy=list(box),mask=filename,mask_format='cropped_binary_png'))
    Image.fromarray(union).save(root/f'{stem}.png')
    (root/'instance_ids').mkdir(exist_ok=True);Image.fromarray(ids).save(root/'instance_ids'/f'{stem}.png')
    preview=Image.fromarray(overlay);draw=ImageDraw.Draw(preview)
    try:font=ImageFont.truetype('arial.ttf',max(16,round(H/80)))
    except OSError:font=ImageFont.load_default()
    for e in entries:draw.text(tuple(e['bbox_xyxy'][:2]),str(e['id']),font=font,fill='white',stroke_width=1,stroke_fill='black')
    preview.thumbnail((1920,1920));(root/'overlays').mkdir(exist_ok=True);preview.save(root/'overlays'/f'{stem}.jpg',quality=92)
    write(root/'metadata'/f'{stem}.json',dict(width=W,height=H,count=len(entries),instances=entries,signature=signature,
        note='Raw 2D Mask R-CNN detections. IDs are local to this image; no distance filtering or 3D association.'))
    return len(entries)

def infer(model,image,device,score_threshold,mask_threshold,torch):
    from torchvision.models.detection.roi_heads import paste_masks_in_image
    a=np.array(image);tensor=torch.from_numpy(a).permute(2,0,1).float().div_(255).to(device)
    with torch.inference_mode():
        result=model([tensor])[0];keep=(result['scores']>=score_threshold)&(result['labels']==1)
        masks=result['masks'][keep].float().cpu();boxes=result['boxes'][keep].float().cpu();scores=result['scores'][keep].float().cpu().tolist()
    del tensor,result
    instances=[];W,H=image.size
    for i,score in enumerate(scores):
        full=paste_masks_in_image(masks[i:i+1],boxes[i:i+1],(H,W))[0,0]>=mask_threshold
        y,x=torch.where(full)
        if not x.numel():continue
        box=(int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1);x0,y0,x1,y1=box
        instances.append((float(score),box,full[y0:y1,x0:x1].numpy().copy()))
    return sorted(instances,key=lambda e:e[0],reverse=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--score',type=float,default=.5);p.add_argument('--mask',type=float,default=.5);p.add_argument('--nms',type=float,default=.5);a=p.parse_args()
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for native-resolution Mask R-CNN')
    checkpoint=torch.load(a.weights,map_location='cpu',weights_only=True)
    settings=checkpoint['settings'];required={'1','2','3','8.18-1','8.18-2','frame_00042','frame_00073'}
    if settings.get('architecture')!='maskrcnn_resnet50_fpn_v2' or set(settings['training_views'])!=required:raise RuntimeError('Expected latest all-seven Mask R-CNN V2 checkpoint')
    mask_model.INPUT_SCALE=float(settings.get('input_scale',1.))
    model=mask_model.build_model(False);model.load_state_dict(checkpoint['model'],strict=True);del checkpoint
    model.roi_heads.nms_thresh=a.nms
    model=model.cuda().eval();manifest=read(a.run/'camera_manifest.json');out=a.run/'masks';out.mkdir(exist_ok=True)
    signature=dict(checkpoint_sha256=sha(a.weights),score=a.score,mask_threshold=a.mask,nms_threshold=a.nms,input_scale=mask_model.INPUT_SCALE,training_views=sorted(required))
    write(out/'settings.json',signature)
    for frame in manifest['frames']:
        name=frame['id'];path=Path(frame['source']);done=out/'metadata'/f'{name}.json'
        image_signature={**signature,'source_sha256':sha(path)}
        if done.exists() and read(done).get('signature')==image_signature and (out/f'{name}.png').exists() and (out/'instance_ids'/f'{name}.png').is_file() and all((out/e['mask']).is_file() for e in read(done).get('instances',[])):continue
        with Image.open(path) as im:image=im.convert('RGB')
        predictions=infer(model,image,'cuda',a.score,a.mask,torch)
        count=export_instances(image,predictions,out,name,image_signature)
        print('MASK_FRAME',name,'detections',count,flush=True)
    write(out/'complete.json',signature)
