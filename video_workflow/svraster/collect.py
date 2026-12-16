"""Collect observed totals; missing cases are never replaced by zero."""
import argparse,csv,json
from pathlib import Path

def collect(batch_path):
    batch=json.loads(Path(batch_path).read_text());root=Path(batch['root']);rows=[]
    for d in batch['datasets']:
        folder=root/d['plant'];state=json.loads((folder/'worker_state.json').read_text()) if (folder/'worker_state.json').is_file() else dict(status='not_started')
        if state.get('status')=='complete' and (folder/'summary.json').is_file():
            summary=json.loads((folder/'summary.json').read_text())
            for v in summary['variants']:rows.append(dict(plant=d['plant'],status='complete',rgb_reused=summary.get('rgb_reused'),**v))
        else:
            for alpha in batch['settings']['mask_alphas']:rows.append(dict(plant=d['plant'],alpha=alpha,status=state.get('status'),stage=state.get('stage'),error=state.get('error')))
    metrics=[]
    for alpha in batch['settings']['mask_alphas']:
        eligible=[r for r in rows if r['alpha']==alpha and r.get('absolute_count_error') is not None]
        metrics.append(dict(alpha=alpha,evaluated_plants=len(eligible),count_MAE=sum(r['absolute_count_error'] for r in eligible)/len(eligible) if eligible else None,
            mean_signed_count_error=sum(r['signed_count_error'] for r in eligible)/len(eligible) if eligible else None))
    result=dict(plants=rows,count_metrics=metrics,instance_accuracy_verified=False,
        note='Total-count errors only. Equal totals can hide merged pods, missed pods and stems counted as pods. Positional matches are provisional without reviewed registration.')
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    fields=['plant','alpha','status','count','ground_truth_count','signed_count_error','absolute_count_error','surface_points','rgb_reused','cloud']
    with (root/'comparison.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=fields);writer.writeheader();writer.writerows([{k:r.get(k) for k in fields} for r in rows])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);a=p.parse_args();print(json.dumps(collect(a.batch),indent=2))
