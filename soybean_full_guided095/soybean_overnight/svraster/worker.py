"""One GPU per plant; two independent reduced-mask association/counting branches."""
import argparse,datetime,json,os,shutil,subprocess,sys,traceback,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'pipeline'))
from common import read,write,sha
from reuse import check_rgb

p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args()
batch=read(a.batch);cfg=batch['settings'];dataset=batch['datasets'][a.index];plant=dataset['plant'];root=Path(batch['root'])/plant
root.mkdir(exist_ok=True);code=Path(__file__).absolute().parent;python=Path(sys.executable).absolute();repo=Path(cfg['svraster_repo'])
geom=root/'geometry';geom.mkdir(exist_ok=True);stage='preflight'

def command(label,args,cwd=None):
    global stage
    stage=label;write(root/'worker_state.json',dict(status='running',plant=plant,stage=stage))
    print('STAGE',plant,label,flush=True)
    environment=os.environ.copy()
    if str(args[0])==cfg['mask_python']:
        # A separate Mask R-CNN interpreter must load its own CUDA libraries,
        # rather than the SVRaster Conda prefix exported for this batch worker.
        prefix=str(Path(python).parent.parent)
        for key in ['CUDA_HOME','CUDA_PATH','CONDA_PREFIX','CONDA_DEFAULT_ENV','CC','CXX','CUDAHOSTCXX']:environment.pop(key,None)
        for key in ['PATH','LD_LIBRARY_PATH']:
            environment[key]=':'.join(v for v in environment.get(key,'').split(':') if v and not v.startswith(prefix+'/'))
    with (root/(label+'.log')).open('a') as fp:
        fp.write('\nSTART '+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n');fp.flush()
        subprocess.run(list(map(str,args)),cwd=cwd,stdout=fp,stderr=subprocess.STDOUT,check=True,env=environment)

def done(label):return (root/(label+'.complete.json')).is_file()
def complete(label):write(root/(label+'.complete.json'),dict(complete=True))

try:
    if (root/'worker_state.json').is_file() and read(root/'worker_state.json').get('status')=='complete':
        print('ALREADY_COMPLETE',plant,flush=True);raise SystemExit(0)
    import torch,svraster_cuda
    if not torch.cuda.is_available():raise RuntimeError('Slurm GPU is not visible')
    actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if actual!=cfg['repo_commit']:raise ValueError('SVRaster commit differs from the verified build')
    settings={k:cfg[k] for k in ['weights','mask_python','ground_truth','repo_commit','iterations','resolution_downscale','alpha_threshold']}
    settings.update(plant=plant,source_run=dataset['source_run'])
    if (geom/'settings.json').is_file() and read(geom/'settings.json')!=settings:raise ValueError('Existing plant inputs changed; submit a new batch')
    write(geom/'settings.json',settings)
    write(root/'environment.json',dict(python=str(python),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),job=os.environ.get('SLURM_JOB_ID'),array_task=os.environ.get('SLURM_ARRAY_TASK_ID'),svraster_commit=actual))
    command('prepare',[python,code/'prepare.py','--run',geom])
    candidate=dataset.get('reuse_rgb_run');reused=False
    if candidate:
        reused,reason=check_rgb(candidate,geom);write(root/'rgb_reuse.json',dict(candidate=candidate,reused=reused,reason=reason))
        if reused:
            for name in ['model','rendered','rgb_checks']:
                old=Path(candidate)/name;target=geom/name
                if old.exists() and not target.exists():target.symlink_to(old.absolute(),target_is_directory=True)
    if not done('mask_preflight'):
        command('mask_preflight',[cfg['mask_python'],code/'pipeline/check_weights.py',cfg['weights']]);complete('mask_preflight')
    if not (geom/'masks/complete.json').is_file():
        command('segment',[cfg['mask_python'],code/'pipeline/segment.py','--run',geom,'--weights',cfg['weights']])
    model=geom/'model';iterations=cfg['iterations']
    if not reused and not done('train'):
        cmd=[python,repo/'train.py','--source_path',geom/'data','--model_path',model,'--n_iter',iterations,'--bound_mode','camera_median',
            '--bound_scale','.85','--res_downscale',cfg['resolution_downscale'],'--eval','--save_optimizer','--checkpoint_iterations','5000','10000','15000',str(iterations)]
        checkpoints=sorted((model/'checkpoints').glob('iter*_model.pt'))
        if checkpoints:
            latest=checkpoints[-1];step=int(latest.stem.split('_')[0][4:]);optim=model/'optim.pt'
            if not optim.is_file() or optim.stat().st_mtime<latest.stat().st_mtime:raise ValueError('Incomplete optimizer/checkpoint save; refusing unsafe resume')
            state=torch.load(optim,map_location='cpu',weights_only=False)
            if abs(int(state['sched']['last_epoch'])-step)>1:raise ValueError('Optimizer/checkpoint iteration mismatch')
            del state;cmd+=['--load_iteration',str(step),'--load_optimizer']
        command('train',cmd,cwd=repo)
        if not (model/'checkpoints'/f'iter{iterations:06d}_model.pt').is_file():raise RuntimeError('Final SVRaster RGB checkpoint missing')
        complete('train')
    if not reused and not done('mesh'):
        command('mesh',[python,repo/'extract_mesh.py',model,'--iteration',iterations,'--progressive','--init_lv','8','--final_lv','10',
            '--bbox_scale','.8','--bandwidth_vox','5','--crop_border','.01','--alpha_thres',cfg['alpha_threshold'],'--save_gpu','--mesh_fname','surface'],cwd=repo);complete('mesh')
    if not reused and not done('render'):
        command('render',[python,code/'render_geometry.py','--run',geom,'--repo',repo]);complete('render')
    if not done('full_lifting'):
        reuse_projection=False
        if reused and (Path(candidate)/'projection/complete.json').is_file():
            old=Path(candidate)
            reuse_projection=read(old/'masks/settings.json')==read(geom/'masks/settings.json')
            for frame in read(geom/'camera_manifest.json')['frames']:
                for folder in ['instance_ids','metadata']:
                    suffix='.png' if folder=='instance_ids' else '.json';rel=Path('masks')/folder/(frame['id']+suffix)
                    if not (old/rel).is_file() or sha(old/rel)!=sha(geom/rel):reuse_projection=False;break
        if reuse_projection:
            if not (geom/'projection').exists():(geom/'projection').symlink_to(Path(candidate)/'projection',target_is_directory=True)
            write(root/'projection_reuse.json',dict(source=candidate,exact_mask_files_verified=True))
        else:command('full_lifting',[python,code/'lift_surface.py','--run',geom])
        complete('full_lifting')
    if not done('alphas'):
        # Partial products are preserved, and a fresh attempt is used on resume.
        if (root/'alphas').exists():(root/'alphas').rename(root/('incomplete_alphas_'+datetime.datetime.now().strftime('%H%M%S_%f')))
        command('alphas',[python,code/'alpha.py','--geometry',geom,'--out',root/'alphas','--values',*cfg['mask_alphas']]);complete('alphas')
    # GT is staged/read only after BOTH alpha branches finish all prediction stages.
    gt=root/'evaluation_input';gt.mkdir(exist_ok=True)
    for suffix in ['.bin','.ply','_pods.csv']:
        original=Path(cfg['ground_truth'])/(plant+suffix);target=gt/(plant+suffix)
        if original.is_file() and not target.exists():target.symlink_to(original.absolute())
    explicit_csv=Path(dataset.get('gt_csv') or '')
    if explicit_csv.is_file() and not (gt/(plant+'_pods.csv')).exists():shutil.copy2(explicit_csv,gt/(plant+'_pods.csv'))
    variants=[]
    for alpha in cfg['mask_alphas']:
        name='alpha_'+str(float(alpha)).replace('.','p');folder=root/'alphas'/name
        command(name+'_evaluation',[python,code/'pipeline/evaluate.py','--run',folder/'final','--plant',plant,'--gt',gt])
        command(name+'_review',[python,code/'pipeline/review.py','--run',folder/'final'])
        counts=read(folder/'final/counting/counts.json');evaluation=read(folder/'final/evaluation/evaluation.json')
        variants.append(dict(alpha=alpha,count=counts['estimated_pod_count'],surface_points=counts['assigned_points'],
            ground_truth_count=evaluation.get('ground_truth_count'),signed_count_error=evaluation.get('signed_count_error'),absolute_count_error=evaluation.get('absolute_count_error'),
            positional_status=evaluation.get('position_status'),instance_accuracy_verified=False,gt_used_in_prediction=False,
            cloud=str(folder/'final/counting/pods_instances.ply'),core_cloud=str(folder/'core_owned/counting/pods_instances.ply')))
    summary=dict(plant=plant,variants=variants,rgb_reused=reused,mask_method='original GitHub proportional_dot_mask per native padded instance ROI',
        alpha_1_is_dot_mask_not_unchanged=True,association_rebuilt_per_alpha=True,instance_accuracy_verified=False,gt_used_in_prediction=False)
    write(root/'summary.json',summary)
    with zipfile.ZipFile(root/'review.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in [root/'summary.json',root/'environment.json',root/'rgb_reuse.json']:
            if path.is_file():archive.write(path,path.relative_to(root))
        for variant in variants:
            folder=root/'alphas'/('alpha_'+str(float(variant['alpha'])).replace('.','p'))
            for relative in ['final/counting/pods_instances.ply','core_owned/counting/pods_instances.ply','removed_or_unresolved_points.ply',
                'final/counting/tracks.json','final/evaluation/evaluation.json','recovery_audit.json','mask_audit.json']:
                path=folder/relative
                if path.exists():archive.write(path,path.relative_to(root))
            for path in (folder/'mask_panels').glob('*.jpg'):archive.write(path,path.relative_to(root))
    write(root/'worker_state.json',dict(status='complete',plant=plant,stage='complete',summary=str(root/'summary.json'),review=str(root/'review.zip')))
    print('PLANT_COMPLETE',json.dumps(summary),flush=True)
except Exception as e:
    write(root/'worker_state.json',dict(status='failed',plant=plant,stage=stage,error=str(e)));(root/'error.txt').write_text(traceback.format_exc());raise
