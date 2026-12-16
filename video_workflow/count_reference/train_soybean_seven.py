#!/usr/bin/env python3
"""Manual-only Mask R-CNN V2 at a fixed, matched training/inference input scale."""
import argparse
from copy import deepcopy
import csv
import io
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy.optimize import linear_sum_assignment

import soybean_seven_reference as reference
from check_soybean_seven import inspect_dataset
from resolution_ops import resize_input, restore_boxes, scaled_hw
INPUT_SCALE = 1.0


def affine_coefficients(size,angle,dx,dy):
    # PIL wants the inverse mapping from output pixel to source pixel.
    width,height=size;cx,cy=width/2,height/2
    a=math.radians(angle);c,s=math.cos(a),math.sin(a)
    return (c,s,cx-c*(cx+dx)-s*(cy+dy),-s,c,cy+s*(cx+dx)-c*(cy+dy))


def augmented_sample(view,torch,augment=True):
    path,size,polygons=view
    with Image.open(path) as source:image=source.convert('RGB')
    affine=affine_coefficients(size,random.uniform(-7,7),random.uniform(-.02,.02)*size[0],
                               random.uniform(-.02,.02)*size[1]) if augment and random.random()<.5 else None
    flip=augment and random.random()<.5
    if affine:image=image.transform(size,Image.Transform.AFFINE,affine,resample=Image.Resampling.BILINEAR,fillcolor=(120,120,120))
    if flip:image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if augment:
        for enhancer,limits in [(ImageEnhance.Brightness,(.75,1.25)),(ImageEnhance.Contrast,(.8,1.2)),(ImageEnhance.Color,(.8,1.2))]:
            image=enhancer(image).enhance(random.uniform(*limits))
        if random.random()<.15:image=image.filter(ImageFilter.GaussianBlur(random.uniform(.3,.8)))
        if random.random()<.15:
            stream=io.BytesIO();image.save(stream,format='JPEG',quality=random.randint(75,98));stream.seek(0)
            with Image.open(stream) as decoded:image=decoded.convert('RGB')
    masks=[];boxes=[]
    for instance in polygons:
        mask=reference.rasterize_instance(size,instance)
        if affine:mask=mask.transform(size,Image.Transform.AFFINE,affine,resample=Image.Resampling.NEAREST,fillcolor=0)
        if flip:mask=mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        box=mask.getbbox()
        if box is None or box[2]-box[0]<2 or box[3]-box[1]<2:continue
        masks.append(np.array(mask));boxes.append(box)
    rgb=torch.from_numpy(np.array(image)).permute(2,0,1).float()/255
    target=dict(masks=torch.from_numpy(np.stack(masks) if masks else np.zeros((0,size[1],size[0]),np.uint8)),
                boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),labels=torch.ones(len(boxes),dtype=torch.int64))
    return rgb,target


def build_model(pretrained):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.transform import GeneralizedRCNNTransform
    from torchvision.ops import MultiScaleRoIAlign
    from torchvision.ops.misc import FrozenBatchNorm2d

    class NativeTransform(GeneralizedRCNNTransform):
        def resize(self,image,target=None):return resize_input(image,target,INPUT_SCALE)
        def postprocess(self,result,image_shapes,original_image_sizes):
            return restore_boxes(result,image_shapes,original_image_sizes,INPUT_SCALE)
    model=maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,box_detections_per_img=200,box_score_thresh=.05)
    def freeze_bn(module):
        for name,child in list(module.named_children()):
            if isinstance(child,torch.nn.BatchNorm2d):
                frozen=FrozenBatchNorm2d(child.num_features,eps=child.eps)
                with torch.no_grad():
                    for key in ('weight','bias','running_mean','running_var'):getattr(frozen,key).copy_(getattr(child,key))
                setattr(module,name,frozen)
            else:freeze_bn(child)
    freeze_bn(model)
    old=model.transform
    model.transform=NativeTransform(1,100000,old.image_mean,old.image_std,size_divisible=32)
    heads=model.roi_heads
    heads.box_predictor=FastRCNNPredictor(heads.box_predictor.cls_score.in_features,2)
    # Preserve the pretrained mask decoder; replace only its class logits.
    heads.mask_predictor.mask_fcn_logits=torch.nn.Conv2d(heads.mask_predictor.mask_fcn_logits.in_channels,2,1)
    torch.nn.init.normal_(heads.mask_predictor.mask_fcn_logits.weight,std=.001)
    torch.nn.init.zeros_(heads.mask_predictor.mask_fcn_logits.bias)
    heads.mask_roi_pool=MultiScaleRoIAlign(['0','1','2','3'],28,2)
    model.rpn.anchor_generator=AnchorGenerator(((16,),(32,),(64,),(128,),(256,)),((.5,1.,2.),)*5)
    model.backbone.body.requires_grad_(False)
    model.backbone.body.layer3.requires_grad_(True);model.backbone.body.layer4.requires_grad_(True)
    model.backbone.fpn.requires_grad_(True)
    return model


def match_metrics(predictions,truth):
    if predictions and truth:
        iou=np.array([[reference.overlap(p[1],t) for t in truth] for p in predictions])
    else:iou=np.zeros((len(predictions),len(truth)))
    result={}
    for threshold in (.25,.5):
        # Prioritize maximum match cardinality, then IoU; each GT is used once.
        weight=(iou>=threshold).astype(float)+iou/(min(iou.shape,default=0)+1)
        r,c=linear_sum_assignment(-weight) if iou.size else ([],[])
        tp=sum(iou[a,b]>=threshold for a,b in zip(r,c));fp=len(predictions)-tp;fn=len(truth)-tp
        result[f'{threshold:.2f}']=dict(matched=int(tp),false_positives=int(fp),missed=int(fn),
            precision=float(tp/len(predictions)) if predictions else 0.,recall=float(tp/len(truth)) if truth else 0.,
            f1=float(2*tp/(len(predictions)+len(truth))) if predictions or truth else 0.)
    return result


def evaluate(model,views,torch,score):
    totals={k:dict(matched=0,false_positives=0,missed=0) for k in ('0.25','0.50')}
    per_view={}
    for stem,view in views.items():
        metrics=match_metrics(reference.infer(model,view,score,torch),reference.ground_truth(view));per_view[stem]=metrics
        for threshold in totals:
            for key in totals[threshold]:totals[threshold][key]+=metrics[threshold][key]
    for counts in totals.values():
        tp,fp,fn=counts['matched'],counts['false_positives'],counts['missed']
        counts.update(precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,
                      f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return dict(pooled=totals,per_view=per_view)


def export_prediction(model,path,folder,torch,score):
    with Image.open(path) as im:overlay=im.convert('RGB');size=im.size
    predictions=reference.infer(model,(path,size,[]),score,torch)
    folder.mkdir(parents=True,exist_ok=False);(folder/'instances').mkdir();union=Image.new('L',size);entries=[]
    try:font=ImageFont.truetype('DejaVuSans.ttf',28)
    except OSError:font=ImageFont.load_default()
    for index,(confidence,(box,mask)) in enumerate(predictions,1):
        canvas=Image.new('L',size);canvas.paste(Image.fromarray(mask.astype(np.uint8)*255),box[:2])
        name=f'instances/pod_{index:03}.png';canvas.save(folder/name)
        union.paste(255,mask=canvas)
        patch=np.array(overlay.crop(box));patch[mask]=(.55*patch[mask]+.45*np.array([0,255,0])).astype(np.uint8)
        overlay.paste(Image.fromarray(patch),box[:2]);ImageDraw.Draw(overlay).text(box[:2],str(index),fill='white',font=font,stroke_width=2,stroke_fill='black')
        entries.append(dict(id=index,mask=name,score=confidence,bbox_xyxy=list(box)))
    overlay.save(folder/'review.jpg',quality=92);union.save(folder/'all_pods.png')
    (folder/'instances.json').write_text(json.dumps(dict(image=str(path.resolve()),count=len(entries),instances=entries,
        note='Raw supervised predictions; no geometry filtering.'),indent=2))
    return len(entries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,required=True)
    p.add_argument('--holdout',choices=reference.VIEWS);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--min-epochs',type=int,default=100);p.add_argument('--patience',type=int,default=20)
    p.add_argument('--repeats',type=int,default=4);p.add_argument('--score',type=float,default=.5)
    p.add_argument('--images',type=Path,default=Path('111-1-1_images'))
    p.add_argument('--teacher',type=Path,default=Path('runs/allfive_14067/best_allfive.pt'))
    p.add_argument('--resume',type=Path);p.add_argument('--no-video',action='store_true')
    p.add_argument('--scale',type=float,choices=(1.,.75,.5),default=1.)
    p.add_argument('--skip-teacher',action='store_true')
    args=p.parse_args()
    global INPUT_SCALE
    INPUT_SCALE=args.scale
    if not 100<=args.min_epochs<=args.epochs:p.error('Require 100 <= min-epochs <= epochs.')
    if args.repeats<1 or args.patience<1 or not 0<=args.score<=1:p.error('Invalid training arguments.')
    import torch,torchvision
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; submit the GPU batch job.')
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
    manifest=inspect_dataset(args.data)
    views={stem:reference.annotations(args.data,stem) for stem in reference.VIEWS}
    training={s:v for s,v in views.items() if s!=args.holdout}
    for s,v in views.items():print('MANUAL_DATA',s,'size',v[1],'pods',len(v[2]),'training',s in training,flush=True)
    if args.out.exists() and not args.resume:raise RuntimeError('Output exists; choose a new output or use --resume.')
    args.out.mkdir(parents=True,exist_ok=bool(args.resume))
    settings={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    settings.update(dataset_manifest=manifest,annotation_policy='labelme_group_id_union_per_image',architecture='maskrcnn_resnet50_fpn_v2',training_views=list(training),pseudo_labels=False,
        native_resolution=args.scale==1.,input_scale=args.scale,output_native_resolution=True,mask_logits=56,anchors=[16,32,64,128,256],frozen_batchnorm=True,
        backbone_layers=['layer3','layer4'],base_lr=dict(body=1e-5,fpn=5e-5,heads=1e-4),
        schedule='5 epoch warmup; cosine to 0.1x by epoch 100; floor thereafter',
        augmentation='joint flip, rotation +-7 degrees, translation +-2%; brightness/contrast/color; occasional mild blur/JPEG',
        checkpoint_selection='held-out EMA mask F1' if args.holdout else 'fixed-budget final EMA; training fit is sanity only',
        torch=str(torch.__version__),torchvision=str(torchvision.__version__))
    (args.out/'settings.json').write_text(json.dumps(settings,indent=2))
    print('ENV',torch.__version__,torchvision.__version__,torch.cuda.get_device_name(),flush=True)
    model=build_model(not bool(args.resume)).cuda();ema=deepcopy(model).eval().requires_grad_(False)
    groups=[dict(params=[x for n,x in model.named_parameters() if x.requires_grad and n.startswith('backbone.body.')],lr=1e-5,base_lr=1e-5),
            dict(params=[x for n,x in model.named_parameters() if x.requires_grad and n.startswith('backbone.fpn.')],lr=5e-5,base_lr=5e-5),
            dict(params=[x for n,x in model.named_parameters() if x.requires_grad and not n.startswith('backbone.')],lr=1e-4,base_lr=1e-4)]
    optimizer=torch.optim.AdamW(groups,weight_decay=1e-4)
    try:scaler=torch.amp.GradScaler('cuda')
    except (AttributeError,TypeError):scaler=torch.cuda.amp.GradScaler()
    start=1;updates=0;best=-1.;best_epoch=0
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=False)
        if checkpoint['settings']['training_views']!=list(training):raise RuntimeError('Resume training split differs.')
        if checkpoint['settings'].get('input_scale',1.)!=args.scale:raise RuntimeError('Resume input scale differs.')
        model.load_state_dict(checkpoint['raw'],strict=True);ema.load_state_dict(checkpoint['ema'],strict=True)
        optimizer.load_state_dict(checkpoint['optimizer']);scaler.load_state_dict(checkpoint['scaler'])
        start=checkpoint['epoch']+1;updates=checkpoint['updates'];best=checkpoint['best'];best_epoch=checkpoint['best_epoch']
        random.setstate(checkpoint['python_rng']);torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    if start>args.epochs:raise RuntimeError('This checkpoint has already reached the requested epoch budget.')
    image,target=augmented_sample(next(iter(training.values())),torch,False)
    with torch.no_grad():transformed,_=model.transform([image.cuda()])
    original=tuple(image.shape[-2:]);expected=scaled_hw(*original,args.scale);observed=tuple(transformed.image_sizes[0])
    if expected!=observed:raise RuntimeError('Requested input scale was not preserved.')
    print('PREPROCESS original',original,'model',observed,'scale',args.scale,'padded',tuple(transformed.tensors.shape),flush=True)
    del transformed
    model.train();optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):loss=sum(model([image.cuda()],[{k:v.cuda() for k,v in target.items()}]).values())
    if not torch.isfinite(loss):raise RuntimeError('Preflight loss is not finite.')
    scaler.scale(loss).backward();optimizer.zero_grad(set_to_none=True)
    reference.infer(ema,next(iter(training.values())),args.score,torch)
    print('PREFLIGHT_PASSED loss',float(loss.detach()),'peak_GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
    del loss,image,target
    history=args.out/'history.csv'
    with history.open('a' if args.resume else 'w',newline='',buffering=1) as stream:
        writer=csv.writer(stream)
        if not args.resume:writer.writerow(['epoch','loss','body_lr','fpn_lr','heads_lr','evaluation_kind','mask_f1_iou50'])
        for epoch in range(start,args.epochs+1):
            factor=.1+.9*(epoch-1)/4 if epoch<=5 else .1+.9*(1+math.cos(math.pi*min(1.,(epoch-5)/95)))/2
            for g in optimizer.param_groups:g['lr']=g['base_lr']*factor
            order=list(training)*args.repeats;random.shuffle(order);losses=[]
            for stem in order:
                model.train();image,target=augmented_sample(training[stem],torch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):parts=model([image.cuda()],[{k:v.cuda() for k,v in target.items()}]);loss=sum(parts.values())
                if not torch.isfinite(loss):raise RuntimeError(f'Non-finite loss at epoch {epoch}')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],5.)
                before=scaler.get_scale();scaler.step(optimizer);scaler.update()
                if scaler.get_scale()>=before:
                    updates+=1;decay=min(.999,(1+updates)/(10+updates))
                    with torch.no_grad():
                        for old,new in zip(ema.parameters(),model.parameters()):old.mul_(decay).add_(new,alpha=1-decay)
                        for old,new in zip(ema.buffers(),model.buffers()):old.copy_(new)
                losses.append(float(loss.detach()))
                del image,target,parts,loss
            value='';kind=''
            if epoch%5==0 or epoch==args.epochs:
                kind='HELDOUT' if args.holdout else 'TRAINING_FIT'
                result=evaluate(ema,{args.holdout:views[args.holdout]} if args.holdout else views,torch,args.score)
                value=result['pooled']['0.50']['f1'];print(kind,'epoch',epoch,json.dumps(result),flush=True)
                if args.holdout and value>best:
                    best=value;best_epoch=epoch
                    reference.atomic_save(torch,dict(model=ema.state_dict(),epoch=epoch,settings=settings),args.out/'best_validation.pt')
                    (args.out/'best_validation.json').write_text(json.dumps(dict(epoch=epoch,metrics=result),indent=2))
                reference.atomic_save(torch,dict(raw=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
                    scaler=scaler.state_dict(),epoch=epoch,updates=updates,best=best,best_epoch=best_epoch,settings=settings,
                    python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),args.out/'last.pt')
            writer.writerow([epoch,np.mean(losses),*[g['lr'] for g in optimizer.param_groups],kind,value])
            print('EPOCH',epoch,'loss',round(float(np.mean(losses)),5),'lr',[g['lr'] for g in optimizer.param_groups],flush=True)
            if args.holdout and epoch>=args.min_epochs and epoch-best_epoch>=args.patience:
                print('EARLY_STOP',epoch,'best_epoch',best_epoch,flush=True);break
    if args.holdout:
        checkpoint=torch.load(args.out/'best_validation.pt',map_location='cpu',weights_only=True);ema.load_state_dict(checkpoint['model'],strict=True)
    reference.atomic_save(torch,dict(model=ema.state_dict(),epoch=epoch,settings=settings),args.out/'fresh_model.pt')
    final=evaluate(ema,{args.holdout:views[args.holdout]} if args.holdout else views,torch,args.score)
    (args.out/'final_metrics.json').write_text(json.dumps(dict(kind='heldout_validation' if args.holdout else 'training_fit_only',metrics=final),indent=2))
    del model,optimizer;torch.cuda.empty_cache()
    if not args.no_video:
        images=sorted(args.images.glob('*.png'))
        if not images:raise RuntimeError('No video PNGs found.')
        compare={'frame_00001','frame_00015','frame_00030','frame_00042','frame_00055','frame_00073','frame_00085','frame_00094'}
        counts={}
        for path in images:
            counts[path.stem]=export_prediction(ema,path,args.out/'video_predictions'/path.stem,torch,args.score)
            print('RAW_VIDEO',path.stem,counts[path.stem],flush=True)
        del ema;torch.cuda.empty_cache()
        if args.teacher.is_file() and not args.skip_teacher:
            teacher=reference.build_model(False).cuda();teacher.load_state_dict(torch.load(args.teacher,map_location='cpu',weights_only=True),strict=True)
            comparisons=[];(args.out/'comparison').mkdir()
            for path in images:
                if path.stem not in compare:continue
                folder=args.out/'teacher_predictions'/path.stem
                count=export_prediction(teacher,path,folder,torch,args.score)
                with Image.open(folder/'review.jpg') as left,Image.open(args.out/'video_predictions'/path.stem/'review.jpg') as right:
                    panel=Image.new('RGB',(left.width+right.width,left.height+60));panel.paste(left,(0,60));panel.paste(right,(left.width,60))
                    draw=ImageDraw.Draw(panel);draw.text((20,10),'Existing all-five teacher',fill='white');draw.text((left.width+20,10),'Fresh supervised V2',fill='white')
                    panel.save(args.out/'comparison'/f'{path.stem}.jpg',quality=92)
                comparisons.append(dict(frame=path.stem,teacher_raw_count=count,fresh_raw_count=counts[path.stem]))
            with (args.out/'comparison_counts.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['frame','teacher_raw_count','fresh_raw_count']);writer.writeheader();writer.writerows(comparisons)
            print('TEACHER_COMPARISON_COMPLETE',flush=True)
        else:print('OLD_TEACHER_COMPARISON_SKIPPED use the dependent three-scale comparison',flush=True)
    print('TRAINING_COMPLETE',args.out,flush=True)


if __name__=='__main__':main()
