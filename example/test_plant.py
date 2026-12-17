"""Run from the extracted plant directory using the selected stage's environment."""
from pathlib import Path
import argparse, json, subprocess, sys, shutil
ROOT=Path(__file__).resolve().parents[1]
PIPE=ROOT/'soybean_full_guided095/soybean_overnight/svraster'
BASE=ROOT/'soybean_colmap28'

def read(p):
    return json.loads(Path(p).read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['count','mask','render'])
    ap.add_argument('--repo',type=Path)
    a=ap.parse_args()
    frames=read('geometry/camera_manifest.json')['frames']
    case=read(BASE/'cases.json')[15]
    if case['name']!='FieldSoybeanVideos__138-3-1' or [f['id'] for f in frames]!=case['ids']:
        raise ValueError('Unexpected plant or different frame order')
    if a.stage=='count':
        sys.path.insert(0,str(BASE))
        import strict
        dest=Path('recount')
        (dest/'code').mkdir(parents=True,exist_ok=True)
        (dest/'0').mkdir(exist_ok=True)
        (dest/'code/cases.json').write_text(json.dumps([case]))
        work=dest/'0/counting'
        work.mkdir(exist_ok=True)
        for name in ['settings.json','camera_manifest.json']:
            shutil.copyfile(Path('geometry')/name,work/name)
        link=work/'alphas'
        if not link.exists():link.symlink_to(Path('counting/alphas').resolve(strict=True),target_is_directory=True)
        strict.process(dest,0)
        n=read(dest/'0/result.json')['strict']
        print('Recovered count', n, 'reviewed count',55)
        if n!=55:raise SystemExit('Count differs from reviewed reference count')
    elif a.stage=='render':
        if not a.repo:ap.error('Supply --repo /path/to/svraster')
        subprocess.run([sys.executable,PIPE/'render_geometry.py','--run','geometry','--repo',a.repo],check=True)
    else:
        f=next(x for x in frames if x['training_index'] is None)
        expected=read('expected/'+f['id']+'.json')
        sig=expected['signature']
        sys.path.insert(0,str(PIPE/'pipeline'))
        from common import sha
        if sha(Path('mask.pt'))!=sig['checkpoint_sha256'] or sha(Path(f['source']))!=sig['source_sha256']:
            raise ValueError('Detector or frame checksum differs')
        d=Path('mask_test')
        d.mkdir(exist_ok=True)
        (d/'camera_manifest.json').write_text(json.dumps(dict(frames=[f])))
        subprocess.run([sys.executable,PIPE/'pipeline/segment.py','--run',d,'--weights','mask.pt',
                        '--score',str(sig['score']),'--mask',str(sig['mask_threshold']),
                        '--nms',str(sig['nms_threshold'])],check=True)
        n=read(d/'masks/metadata'/(f['id']+'.json'))['count']
        print('Frame',f['id'],'detections',n,'archived',expected['count'])
        if n!=expected['count']:raise SystemExit('Detector count differs')

if __name__=='__main__':main()
