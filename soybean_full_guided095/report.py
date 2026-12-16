import csv
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from common import read, write


def summarize(records):
    draws = np.random.default_rng(42).integers(len(records), size=(30000,len(records)))
    summary = {}
    for group in ('half','three_quarters','all','exact_guided_frames'):
        if group=='exact_guided_frames' and group not in records[0][0]:
            continue
        keys = [group] if group in ('all','exact_guided_frames') else [group+'_0',group+'_1']
        errors = np.array([[r[k]['count']-manual for k in keys] for r,manual in records])
        n = np.array([[r[k]['frames'] for k in keys] for r,manual in records])
        manual = np.array([m for r,m in records])
        baseline = np.array([abs(r['all']['count']-m) for r,m in records])
        absolute = abs(errors).mean(axis=1)
        delta = absolute-baseline
        pct = 100*delta/manual
        def interval(x):
            return np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()
        summary[group] = dict(recordings=len(records), offsets=len(keys), frames_mean=float(n.mean()),
            frames_range=[int(n.min()),int(n.max())], mae=float(absolute.mean()),
            mape_pct=float((100*absolute/manual).mean()), bias=float(errors.mean()),
            mae_change_vs_all=float(delta.mean()), paired_ci95=interval(delta),
            mape_change_pp=float(pct.mean()), mape_change_ci95=interval(pct),
            better=int(sum(delta<0)), same=int(sum(delta==0)), worse=int(sum(delta>0)))
    return summary



def paired(records, comparator):
    rng = np.random.default_rng(42)
    draws = rng.integers(0,len(records),size=(30000,len(records)))
    delta = []
    for case,current in records:
        actual = case['manual']
        previous = comparator(case)
        change = abs(current['all']['count']-actual)-abs(previous-actual)
        delta.append([change,100*change/actual])
    data = np.asarray(delta)
    return dict(mae_change=float(data[:,0].mean()),mape_change_pp=float(data[:,1].mean()),
                intervals_95=np.quantile(data[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                better=int(sum(data[:,0]<0)),same=int(sum(data[:,0]==0)),worse=int(sum(data[:,0]>0)))


def report(out):
    cases=read(Path(__file__).with_name('cases.json'))
    records=[]
    rows=[]
    missing=[]
    with ZipFile(str(out)+'.zip','w',ZIP_DEFLATED) as archive:
        for i,case in enumerate(cases):
            path=out/str(i)/'result.json'
            if not path.is_file():
                missing.append(case['name'])
                for label in ('gpu','cpu'):
                    log=out/f'{label}-{i}.log'
                    if log.exists():
                        with log.open('rb') as stream:
                            stream.seek(max(0,log.stat().st_size-10000))
                            archive.writestr(log.name,stream.read())
                continue
            current=read(path)['results']
            archive.write(path,case['name']+'.json')
            records.append((case,current))
            for label,v in current.items():
                actual=case['manual']
                rows.append(dict(recording=case['name'],selection=label,manual=actual,
                    guided_old=case['guided']['cleaned'],nerfacto_same_views=case['reference'][label]['count'],
                    guided_new_error=v['count']-actual,ape_pct=100*abs(v['count']-actual)/actual,
                    **{k:x for k,x in v.items() if k!='frame_ids'}))
        if rows:
            with (out/'per_video.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            archive.write(out/'per_video.csv','per_video.csv')
        summary=dict(completed=len(records),missing=missing)
        if len(records)==28:
            summary['guided_full_geometry']=summarize([(r,c['manual']) for c,r in records])
            summary['nerfacto_full_geometry']=summarize([(c['reference'],c['manual']) for c,r in records])
            summary['all_minus_old_guided']=paired(records,lambda c:c['guided']['cleaned'])
            summary['all_minus_nerfacto']=paired(records,lambda c:c['nerfacto']['cleaned'])
            summary['below_5_percent']=summary['guided_full_geometry']['all']['mape_pct']<5
        write(out/'evaluation.json',summary)
        archive.write(out/'evaluation.json','evaluation.json')
    print(summary)
    print(str(out)+'.zip')
    if missing:
        raise SystemExit('Incomplete run. Log tails included in ZIP.')


if __name__=='__main__':
    report(Path(sys.argv[1]))
