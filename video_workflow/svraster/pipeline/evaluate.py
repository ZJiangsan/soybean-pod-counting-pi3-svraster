import argparse,csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from common import read,write,write_ply
from evaluate_soybean import ply,match
from extract_cc_picks import extract
from registration import apply,candidates
def homogeneous(t):
    t=np.asarray(t,float)
    return np.vstack([t,[0,0,0,1]]) if t.shape==(3,4) else t

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--plant',required=True)
    p.add_argument('--gt',type=Path,required=True);p.add_argument('--mapping',type=Path);a=p.parse_args()
    out=a.run/'evaluation';out.mkdir(exist_ok=True);pred=list(csv.DictReader((a.run/'counting/pods.csv').open()))
    centers=np.array([[float(r[k]) for k in ('x','y','z')] for r in pred]).reshape(-1,3)
    gt_csv=a.gt/(a.plant+'_pods.csv');gt_ply=a.gt/(a.plant+'.ply')
    report=dict(plant=a.plant,prediction_count=len(pred),gt_used_in_prediction=False,physical_count_verified=False)
    try:
        if gt_csv.exists():
            rows=list(csv.DictReader(gt_csv.open()));gt=np.array([[float(r[k]) for k in ('x','y','z')] for r in rows]).reshape(-1,3)
        else:
            rows=extract(a.gt/(a.plant+'.bin'),gt_ply);gt=np.array([[r[k] for k in ('x','y','z')] for r in rows])
        if len({str(r['pod_id']) for r in rows})!=len(rows) or not np.isfinite(gt).all():raise ValueError('Invalid/duplicate GT entries')
        with (out/'ground_truth_pods.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        report.update(ground_truth_count=len(gt),signed_count_error=len(pred)-len(gt),absolute_count_error=abs(len(pred)-len(gt)),
            relative_absolute_count_error=abs(len(pred)-len(gt))/len(gt) if len(gt) else None)
    except Exception as e:
        report.update(gt_status='requires supported BIN/PLY or explicit one-row-per-pod CSV',gt_error=str(e),position_status='not_evaluated')
        write(out/'evaluation.json',report);print('GT_REQUIRES_ATTENTION',report,flush=True);raise SystemExit(0)
    spec=read(a.mapping).get(a.plant,{}) if a.mapping and a.mapping.exists() else {}
    if spec.get('verified') is True:
        t=np.array(spec['gt_to_model'],float);sv=np.linalg.svd(t[:3,:3],compute_uv=False)
        if t.shape!=(4,4) or not np.allclose(t[3],[0,0,0,1]) or not np.isfinite(t).all() or sv.min()<=0 or not np.allclose(sv,sv.mean(),rtol=1e-3):raise ValueError('Invalid verified similarity map')
        tol=float(spec['distance_tolerance'])
        if tol<=0:raise ValueError('Positive positional tolerance required')
        truth=apply(gt,t);metrics,pairs,_=match(centers,truth,tol)
        report.update(position_status='evaluated_with_user_verified_mapping',distance_tolerance=tol,position_metrics=metrics)
        write(out/'position_matches.json',[dict(predicted_id=pred[i]['pod_id'],gt_id=rows[j]['pod_id'],distance=d) for i,j,d in pairs])
        write_ply(out/'gt_picks_in_model_frame.ply',truth,np.tile([255,40,40],(len(truth),1)))
    else:
        report['position_status']='provisional_geometry_registration_requires_review'
        try:
            reference,_=ply(gt_ply);ref=np.column_stack([reference[k] for k in ('x','y','z')])
            data=np.load(a.run/'projection/fused_surface.npz');assigned=np.load(a.run/'counting/assignments.npz')['assignment']>0
            target=data['points'][assigned] if assigned.any() else data['points']
            manifest=read(a.run/'camera_manifest.json');saved=manifest['normalization']['saved'];normal=homogeneous(saved['transform']);normal[:3]*=float(saved['scale'])
            proposals=candidates(ref,target,initial=(np.eye(4),normal));t=np.array(proposals[0]['matrix']);truth=apply(gt,t)
            write(out/'registration_candidates.json',dict(candidates=proposals,verified=False,
                method='Geometry-only PCA hypotheses and trimmed similarity ICP. Pod annotation positions and counts were NOT used for registration.'))
            cloud=apply(ref,t);stride=max(1,len(cloud)//150000)
            write_ply(out/'candidate_gt_reference_cloud.ply',cloud[::stride],np.tile([240,100,100],(len(cloud[::stride]),1)))
            write_ply(out/'candidate_gt_picks.ply',truth,np.tile([255,0,0],(len(truth),1)))
            write_ply(out/'predicted_centers.ply',centers,np.tile([0,255,0],(len(centers),1)))
            nearest=cKDTree(truth).query(truth,k=2)[0][:,1] if len(truth)>1 else np.array([.01])
            spacing=float(np.median(nearest[nearest>0]))
            curve=[]
            for fraction in (.1,.25,.5):
                tol=fraction*spacing;metrics,pairs,_=match(centers,truth,tol);curve.append(dict(tolerance_fraction_of_median_gt_spacing=fraction,tolerance=tol,**metrics))
            write(out/'PROVISIONAL_position_metrics.json',dict(verified=False,curve=curve,
                note='Not certified positional accuracy. Candidate registration can be wrong; inspect both clouds in CloudCompare.'))
            report['registration_review_files']=['candidate_gt_reference_cloud.ply','candidate_gt_picks.ply','predicted_centers.ply','registration_candidates.json']
        except Exception as e:report.update(position_status='not_evaluated_registration_failed',registration_error=str(e))
    write(out/'evaluation.json',report);print('EVALUATION_COMPLETE',report,flush=True)
