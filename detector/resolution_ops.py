"""Explicit image/label scaling and restoration of original-coordinate boxes."""
def scaled_hw(height,width,scale):
    if not 0<scale<=1:raise ValueError('Scale must be in (0,1].')
    return max(1,round(height*scale)),max(1,round(width*scale))


def box_factors(source_hw,target_hw):
    sh,sw=source_hw;th,tw=target_hw
    return tw/sw,th/sh,tw/sw,th/sh


def resize_input(image,target,scale):
    import torch
    import torch.nn.functional as F
    old_hw=tuple(image.shape[-2:]);new_hw=scaled_hw(*old_hw,scale)
    if old_hw==new_hw:return image,target
    image=F.interpolate(image[None],size=new_hw,mode='bilinear',align_corners=False,antialias=True)[0]
    if target is not None:
        target=dict(target)
        target['boxes']=target['boxes']*target['boxes'].new_tensor(box_factors(old_hw,new_hw))
        if 'masks' in target:
            masks=target['masks']
            if len(masks):
                # Chunk masks to avoid a full N*H*W float32 allocation at 4K.
                target['masks']=torch.cat([F.interpolate(part[:,None].float(),size=new_hw,mode='nearest')[:,0].to(masks.dtype)
                                           for part in masks.split(8)],dim=0)
            else:target['masks']=masks.new_zeros((0,*new_hw))
    return image,target


def restore_boxes(results,image_shapes,original_sizes,scale):
    for result,observed,original in zip(results,image_shapes,original_sizes):
        if tuple(observed)!=scaled_hw(*original,scale):
            raise RuntimeError(f'Unexpected scaling: {original} -> {observed}, requested {scale}')
        result['boxes']=result['boxes']*result['boxes'].new_tensor(box_factors(observed,original))
        # ROI mask probabilities remain compact; the reference infer function
        # pastes them into original-size images using these restored boxes.
    return results
