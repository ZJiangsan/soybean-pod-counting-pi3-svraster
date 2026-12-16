import sys,zipfile,csv,io
from pathlib import Path
import numpy as np
from common import read
def report(out,dest):
    cases=read(out/'code/cases.json')
    mode=(out/'experiment').read_text().strip()
    rows=[];errors=[]
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for c in cases:
            i=c['index'];p=out/str(i)
            try:
                r=read(p/'result.json')
                assert r['index']==i and r['name']==c['name'] and r['frames']==len(c['ids']) and mode==r['mode']
                ref=r['colmap_s'] if mode=='paired' else c['archived']
                assert 0<ref<np.inf and 0<r['guided_s']<np.inf
                r['guided_pct']=100*r['guided_s']/ref
                r['saved_pct']=100-r['guided_pct']
                r['speedup']=ref/r['guided_s']
                rows.append(r)
            except Exception as exc:
                errors.append(f"{i} {c['name']} {exc!r}")
                log=out/f'task-{i}.log'
                if log.exists():z.writestr(log.name,log.read_bytes()[-12000:])
            for file in ['geometry/ba_audit.json','colmap/registration.json','guided.json','colmap.json']:
                if (p/file).exists():z.write(p/file,str(i)+'/'+file)
        if rows:
            buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            z.writestr('times.csv',buf.getvalue())
        lines=[f'Mode {mode}. Completed {len(rows)} of 28. Camera preparation only.']
        if mode=='guided':lines+=['Archived COLMAP timing. Hardware matching unverified.']
        if len(rows)==28 and len({r['name'] for r in rows})==28 and sum(r['frames'] for r in rows)==2608:
            idx=np.random.default_rng(20261215).integers(28,size=(30000,28))
            for key in ['guided_s','colmap_s' if mode=='paired' else 'archived_colmap_s','guided_pct','saved_pct','speedup']:
                v=np.array([r[key] for r in rows])
                lo,hi=np.percentile(np.median(v[idx],axis=1),[2.5,97.5])
                lines.append(f'{key} median {np.median(v):.4f} (95% bootstrap interval {lo:.4f} to {hi:.4f})')
            lines.append('Guided faster on %d/28'%sum(r['saved_pct']>0 for r in rows))
        else:lines+=['Incomplete, no aggregate estimates.',*errors]
        txt='\n'.join(lines)+'\n';z.writestr('summary.txt',txt)
        (out/'summary.txt').write_text(txt)
        print(txt,'Return',dest)
    return len(rows)==28
if __name__=='__main__':
    out=Path(sys.argv[1])
    sys.exit(0 if report(out,Path.home()/(out.name+'.zip')) else 1)
