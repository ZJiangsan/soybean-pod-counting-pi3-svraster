from pathlib import Path
import sys,csv,zipfile,json
import numpy as np
from common import read
def metrics(rows):
    i=np.random.default_rng(20261214).integers(28,size=(30000,28))
    def ci(v):
        return [round(float(x),5) for x in [v.mean(),*np.quantile(v[i].mean(1),[.025,.975])]]
    def col(k):return np.array([int(r[k]) for r in rows])
    output=['Each estimate is followed by the paired plant bootstrap 95% interval (30000 resamples).']
    for ref in ['reviewed','manual']:
        y=col(ref)
        output.append(f'Reference {ref}, total {sum(y)}')
        for m in ['guided','colmap']:
            e=col(m)-y
            output.append(f'{m} total {sum(col(m))}, MAE {ci(abs(e))}, MAPE (%) {ci(100*abs(e)/y)}, bias {ci(e)}, RMSE {np.sqrt(np.mean(e**2)):.4f}')
        d=abs(col('guided')-y)-abs(col('colmap')-y)
        output.append(f'Guided minus COLMAP MAE {ci(d)}, MAPE (percentage points) {ci(100*d/y)}, guided better/equal/worse {sum(d<0)}/{sum(d==0)}/{sum(d>0)}')
    output.append('Median COLMAP camera preparation seconds %.3f'%np.median([r['seconds'] for r in rows]))
    return output

def main(out):
    code=out/'code'
    refs=sorted(csv.DictReader((code/'references.csv').open()),key=lambda r:r['recording'])
    names=(code/'names.txt').read_text().splitlines()
    mode=(out/'mode').read_text().strip()
    rows=[];fail=[]
    assert len(refs)==len(set(names))==28 and sorted(names)==[r['recording'] for r in refs]
    assert sum(int(r['strict']) for r in refs)==2288 and sum(int(r['reviewed']) for r in refs)==2320
    dest=Path.home()/(out.name+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(out/'mode','mode.txt')
        z.write(code/'references.csv','references.csv')
        for r in refs:
            n=r['recording'];i=names.index(n);run=out/str(i)
            for rel in ['result.json','geometry/registration.json','alignment.json','check.json','mesh.json','pairs.csv','surfaces.csv','camera_seconds.txt']:
                if (run/rel).exists():z.write(run/rel,n+'/'+rel)
            try:
                x=read(run/'result.json');check=read(run/'check.json')
                assert x['name']==check['name']==n and x['frames']==check['frames']==int(r['frames']) and check['mode']==mode
                assert not read(run/'geometry/registration.json')['missing']
                rows.append(dict(name=n,frames=x['frames'],manual=r['manual'],reviewed=r['reviewed'],guided=r['strict'],colmap=x['strict'],colmap_base=x['base'],candidates=x['candidates'],seconds=float((run/'camera_seconds.txt').read_text())))
            except Exception as exc:
                fail.append(f'{i} {n} {exc!r}')
                for p in out.glob(f'*-{i}.log'):
                    z.writestr('errors/'+p.name,p.read_bytes()[-12000:])
        if rows:
            with (out/'paired.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            z.write(out/'paired.csv','paired.csv')
        lines=[f'Full-view COLMAP {mode}, completed {len(rows)} of 28']
        lines+=['Incomplete. No aggregate scores.',*fail] if fail else metrics(rows)
        txt='\n'.join(lines)+'\n'
        (out/'summary.txt').write_text(txt);z.writestr('summary.txt',txt)
    print(txt,flush=True);print('Return',dest)
    if fail:sys.exit(1)
if __name__=='__main__':main(Path(sys.argv[1]))
