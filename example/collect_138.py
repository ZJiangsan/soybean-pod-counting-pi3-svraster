"""Collect only the 138-3-1 study example. Nothing is uploaded without --publish."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, tempfile, zipfile

HOME = Path.home()
ROOT = HOME/'FieldSoybeanVideoRuns'
NAME = 'FieldSoybeanVideos__138-3-1'
REPO = 'ZJiangsan/soybean-pod-counting-pi3-svraster'
TAG = 'plant-138-3-1-v1'

def read(p):
    return json.loads(p.read_text())

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4194304), b''):
            h.update(b)
    return h.hexdigest()

def select(label, paths):
    found = sorted({p.resolve() for p in paths if p.is_file() and p.stat().st_size})
    print(label, *found, sep='\n  ')
    if len(found) != 1:
        raise SystemExit(f'Expected one {label}. Found {len(found)}. Supply the corresponding option shown by --help.')
    return found[0]

def videos():
    for folder in [HOME/'FieldSoybeanVideos', ROOT/'FieldSoybeanVideos']:
        yield from folder.glob('138-3-1.*')
    for batch in ROOT.glob('*/batch.json'):
        for row in read(batch).get('videos', []):
            if isinstance(row,dict) and row.get('plant')=='138-3-1' and row.get('dataset')=='FieldSoybeanVideos':
                yield Path(row['path'])

def locate_video():
    matches = [p for p in videos() if p.is_file()]
    if not matches:
        for root, dirs, files in os.walk(HOME):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venvs','node_modules','site-packages')]
            if Path(root).name=='FieldSoybeanVideos':
                matches.extend(Path(root)/f for f in files if Path(f).stem=='138-3-1')
    return [p for p in matches if p.suffix.lower() in ('.mov','.mp4','.m4v','.mkv','.avi')]

def locate_nerf():
    for folder in ROOT.glob('*/FieldSoybeanVideos/nerfacto/138-3-1'):
        files = sorted(folder.glob('outputs/rgb/nerfacto/train/nerfstudio_models/step-*.ckpt'))
        if files:
            yield files[-1]

def clean(text):
    return text.replace(str(HOME),'.').replace('/trinity/home/'+HOME.name,'.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['video','nerfacto','mask','run']:
        ap.add_argument('--'+arg,type=Path)
    ap.add_argument('--publish',action='store_true',help='Create a public GitHub release with the verified example')
    a=ap.parse_args()
    run=a.run or ROOT/'soybean_full_guided095.W53klail/15'
    geom=run/'geometry'
    work=run/'counting'
    manifest=read(geom/'camera_manifest.json')['frames']
    cases=read(run.parent/'code/cases.json')
    case=cases[int(run.name)]
    ids=[f['id'] for f in manifest]
    if case['name']!=NAME or len(set(ids))!=76 or ids!=case['reference']['all']['frame_ids']:
        raise SystemExit('Unexpected plant or frame set')
    mask=select('mask',[a.mask] if a.mask else HOME.glob('*Soybean_segmentation/runs/grouped_maskrcnn_DUHOWcp0/allseven/fresh_model.pt'))
    sha=digest(mask)
    metadata=work/'masks/metadata'
    if not metadata.exists():metadata=run/'masks/metadata'
    for f in manifest:
        sig=read(metadata/(f['id']+'.json'))['signature']
        if sig['checkpoint_sha256']!=sha or sig['source_sha256']!=digest(Path(f['source'])):
            raise SystemExit('Detector or image hash mismatch for '+f['id'])
    video=select('video',[a.video] if a.video else locate_video())
    nerf=select('nerfacto',[a.nerfacto] if a.nerfacto else locate_nerf())
    if video.stem!='138-3-1' or '138-3-1' not in str(nerf) or nerf.suffix!='.ckpt':
        raise SystemExit('Video and Nerfacto checkpoint must identify 138-3-1')
    model=geom/'model'
    weights=[select('SVRaster',[model/'checkpoints/iter020000_model.pt'])]
    if not weights or read(geom/'settings.json')['iterations']!=20000:
        raise SystemExit(f'Inspect SVRaster iteration files under {model}')

    if a.publish:
        if not shutil.which('gh'):raise SystemExit('GitHub CLI (gh) required for --publish. Run without --publish for local files.')
        subprocess.run(['gh','auth','status','--hostname','github.com'],check=True)
    out=Path(tempfile.mkdtemp(prefix='soybean-138-',dir=HOME))
    print('Output directory',out,flush=True)
    archive=out/'plant-138.zip'
    alpha=Path('alphas/alpha_1p0')
    proj=alpha/'core_initial/projection'
    with zipfile.ZipFile(archive,'w',allowZip64=True) as z:
        def add(src,dst):
            dst=str(dst)
            if src.suffix in ('.json','.yml','.yaml'):
                z.writestr(dst,clean(src.read_text()))
            else:z.write(src,dst)
        add(video,'video/'+video.name)
        add(mask,'mask.pt')
        add(nerf,'nerfacto/nerfstudio_models/'+nerf.name)
        add(nerf.parent.parent/'config.yml','nerfacto/config.yml')
        for ancestor in nerf.parents:
            transforms=ancestor/'processed/transforms.json'
            if ancestor.name=='138-3-1' and transforms.is_file():
                add(transforms,'nerfacto/processed/transforms.json')
                break
        add(model/'config.yaml','geometry/model/config.yaml')
        for p in weights:add(p,'geometry/model/'+p.relative_to(model).as_posix())
        add(geom/'settings.json','geometry/settings.json')
        for f in manifest:
            p=Path(f['source'])
            f['source']='frames/'+f['id']+p.suffix.lower()
            add(p,f['source'])
            meta=read(metadata/(f['id']+'.json'))
            z.writestr('expected/'+f['id']+'.json',json.dumps(dict(count=meta['count'],signature=meta['signature'])))
        z.writestr('geometry/camera_manifest.json',clean(json.dumps(dict(frames=manifest))))
        files=[proj/'settings.json',proj/'fused_surface.npz',alpha/'core_initial/counting/assignments.npz',alpha/'final/counting/assignments.npz']
        for rel in files+[proj/(i+'.npz') for i in ids]:
            add(work/rel,Path('counting')/rel)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise SystemExit('Archive CRC failed')
    parts=[archive]
    if archive.stat().st_size>1800000000:
        parts=[]
        with archive.open('rb') as f:
            while f.tell()<archive.stat().st_size:
                p=out/f'plant-138.zip.part{len(parts):04d}'
                with p.open('wb') as g:
                    for _ in range(400):
                        b=f.read(4194304)
                        if not b:break
                        g.write(b)
                parts.append(p)
        if sum(p.stat().st_size for p in parts)!=archive.stat().st_size:raise SystemExit('Split failed')
        archive.unlink()
    sums=out/'SHA256SUMS'
    sums.write_text(''.join(digest(p)+'  '+p.name+'\n' for p in parts))
    if a.publish:
        subprocess.run(['gh','release','create',TAG,'--repo',REPO,'--target','main','--title','Plant 138-3-1 | video and model checkpoints','--notes','Selected exact-count example. See example/README.md for test instructions.',str(sums),*map(str,parts)],check=True)
        subprocess.run(['gh','release','view',TAG,'--repo',REPO,'--json','url,assets'],check=True)
    else:print('Local package only. No upload requested.')

if __name__=='__main__':main()
