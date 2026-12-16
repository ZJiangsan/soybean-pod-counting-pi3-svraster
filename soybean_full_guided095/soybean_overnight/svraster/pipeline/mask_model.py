"""Exact model builder from the seven-image training script."""
from resolution_ops import resize_input,restore_boxes
INPUT_SCALE=1.0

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
