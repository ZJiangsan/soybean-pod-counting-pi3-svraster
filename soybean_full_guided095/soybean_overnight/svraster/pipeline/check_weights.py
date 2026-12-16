import sys,json
from pathlib import Path
import torch,torchvision
import mask_model
p=Path(sys.argv[1]);checkpoint=torch.load(p,map_location='cpu',weights_only=True)
s=checkpoint['settings'];required={'1','2','3','8.18-1','8.18-2','frame_00042','frame_00073'}
if s.get('architecture')!='maskrcnn_resnet50_fpn_v2' or set(s.get('training_views',[]))!=required:raise RuntimeError('Wrong Mask R-CNN checkpoint; expected production all-seven V2')
mask_model.INPUT_SCALE=float(s.get('input_scale',1.));model=mask_model.build_model(False);model.load_state_dict(checkpoint['model'],strict=True)
torchvision.ops.nms(torch.tensor([[0.,0.,2.,2.]]),torch.tensor([1.]),.5)
print('MASK_CHECKPOINT_PREFLIGHT_PASSED',json.dumps(dict(input_scale=mask_model.INPUT_SCALE,training_views=s['training_views'],architecture=s['architecture'])),flush=True)
