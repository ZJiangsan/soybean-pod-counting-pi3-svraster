#!/usr/bin/env python3
"""Audit CloudCompare exports, then evaluate only explicitly identified pod ground truth."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

TYPES={'char':'i1','int8':'i1','uchar':'u1','uint8':'u1','short':'i2','int16':'i2','ushort':'u2','uint16':'u2','int':'i4','int32':'i4','uint':'u4','uint32':'u4','float':'f4','float32':'f4','double':'f8','float64':'f8'}

def read(path):return json.loads(Path(path).read_text())
def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def ply(path):
    with Path(path).open('rb') as f:
        header=[];element=None;count=None;properties=[];fmt=None
        for _ in range(10000):
            line=f.readline().decode('ascii').strip();header.append(line);parts=line.split()
            if not parts:raise ValueError('Malformed PLY header')
            if parts[0]=='format':fmt=parts[1]
            if parts[0]=='element':
                if count is None and parts[1]!='vertex' and int(parts[2])>0:raise ValueError('Non-vertex data precedes vertices; export a point-only PLY.')
                element=parts[1]
                if element=='vertex':count=int(parts[2])
            if parts[0]=='property' and element=='vertex':
                if parts[1]=='list':raise ValueError('Vertex list properties unsupported; export scalar vertex properties.')
                properties.append((parts[2],TYPES[parts[1]]))
            if line=='end_header':break
        else:raise ValueError('PLY header too large')
        if count is None or count>10000000:raise ValueError('Missing vertex count or >10 million vertices; export a smaller GT cloud.')
        if fmt=='ascii':
            rows=[f.readline().split() for _ in range(count)]
            data=np.array([[float(v) for v in row] for row in rows],dtype=float).reshape(count,len(properties))
            values={name:data[:,i] for i,(name,_) in enumerate(properties)}
        elif fmt in ('binary_little_endian','binary_big_endian'):
            endian='<' if fmt=='binary_little_endian' else '>'
            data=np.fromfile(f,dtype=np.dtype([(n,endian+t) for n,t in properties]),count=count)
            if len(data)!=count:raise ValueError('Truncated PLY')
            values={n:data[n] for n,_ in properties}
        else:raise ValueError('Unsupported PLY format')
    return values,header

def audit(values,header):
    result=dict(header=header,vertices=len(next(iter(values.values()))),fields={})
    for name,array in values.items():
        if name.lower() in {'x','y','z','red','green','blue','alpha','nx','ny','nz'}:continue
        v=array[np.isfinite(array)];unique=np.unique(v)
        result['fields'][name]=dict(unique_values=len(unique),minimum=float(v.min()) if len(v) else None,maximum=float(v.max()) if len(v) else None,
                                   values=unique.tolist() if len(unique)<=100 else None)
    if {'x','y','z'}<=set(values):result['xyz_bounds']=[[float(values[k].min()),float(values[k].max())] for k in ('x','y','z')]
    return result

def ground_truth(folder,name,spec,values):
    # This convention explicitly means one CSV row per manually annotated pod.
    path=folder/spec.get('centers_csv',name+'_pods.csv')
    if path.is_file():
        with path.open() as f:rows=list(csv.DictReader(f))
        ids=[str(r['pod_id']) for r in rows]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate GT pod_id in centers CSV')
        centers=np.array([[float(r[k]) for k in ('x','y','z')] for r in rows]).reshape(-1,3)
        return ids,centers,'manual_centers_csv'
    if 'label_field' in spec:
        if values is None:raise ValueError('No PLY available for selected label field')
        field=spec['label_field']
        if field not in values:raise ValueError('Selected GT field not present: '+field)
        if 'background_values' not in spec:raise ValueError('Explicit background_values required, including [] when no background exists.')
        label=values[field];finite=np.isfinite(label)
        if not np.allclose(label[finite],np.round(label[finite])):raise ValueError('GT label field must contain integer pod IDs, not confidence/continuous values.')
        xyz=np.column_stack([values[k] for k in ('x','y','z')]);finite &= np.isfinite(xyz).all(1)
        ids=[x for x in np.unique(label[finite]) if x not in spec['background_values']]
        centers=np.array([xyz[finite&(label==i)].mean(0) for i in ids]).reshape(-1,3)
        return [str(int(i)) for i in ids],centers,'explicit_ply_instance_field'
    if 'count' in spec:
        count=spec['count']
        if not isinstance(count,int) or count<0:raise ValueError('GT count must be a nonnegative integer')
        return [str(i) for i in range(count)],None,'manual_count_only'
    return None,None,None

def match(pred,truth,tolerance):
    distance=np.linalg.norm(pred[:,None,:]-truth[None,:,:],axis=2)
    if distance.size:
        weight=(distance<=tolerance).astype(float)+np.clip(1-distance/tolerance,0,1)/(min(distance.shape)+1)
        a,b=linear_sum_assignment(-weight);pairs=[(int(i),int(j),float(distance[i,j])) for i,j in zip(a,b) if distance[i,j]<=tolerance]
    else:pairs=[]
    tp=len(pairs);fp=len(pred)-tp;fn=len(truth)-tp
    return dict(matched=tp,false_positives=fp,missed=fn,precision=tp/len(pred) if len(pred) else 0.,
                recall=tp/len(truth) if len(truth) else 0.,f1=2*tp/(len(pred)+len(truth)) if len(pred)+len(truth) else 0.,
                localization_rmse=float(np.sqrt(np.mean([p[2]**2 for p in pairs]))) if pairs else None),pairs,distance

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--gt',type=Path,required=True)
    p.add_argument('--mapping',type=Path);p.add_argument('--out',type=Path)
    args=p.parse_args();out=args.out or args.batch/'evaluation';out.mkdir(parents=True,exist_ok=True)
    mapping=read(args.mapping) if args.mapping else {};batch=read(args.batch/'batch.json');rows=[];audits={}
    for dataset in batch['datasets']:
        run=args.batch/Path(dataset).name;name=run.name.removesuffix('_out');spec=mapping.get(name,{})
        row=dict(plant=name,status='needs_GT_definition',prediction_count='',gt_count='',signed_error='',absolute_error='',relative_absolute_error='',position_status='not_evaluated')
        values=None;file=args.gt/(name+'.ply')
        try:
            if file.exists():values,header=ply(file);audits[name]=audit(values,header)
            else:audits[name]={'error':'No matching PLY'}
            audits[name]['bin_exists']=(args.gt/(name+'.bin')).exists()
            audits[name]['note']='BIN scene labels are not decoded by this evaluator. PLY scalar fields are not assumed to be pod IDs.'
            counts=read(run/'counting/counts.json');row['prediction_count']=counts['estimated_pod_count']
            ids,centers,source=ground_truth(args.gt,name,spec,values)
            if ids is None:
                rows.append(row);continue
            n=len(ids);pred_count=int(row['prediction_count']);error=pred_count-n
            row.update(status='count_evaluated',gt_count=n,signed_error=error,absolute_error=abs(error),relative_absolute_error=abs(error)/n if n else '')
            if centers is not None:
                if not np.isfinite(centers).all():raise ValueError('Non-finite GT positions')
                # An explicit GT->prediction transform must include scale, origin and any CC global shift.
                if 'gt_to_prediction_matrix' not in spec:row['position_status']='needs_explicit_GT_to_NeRF_transform'
                elif 'distance_tolerance' not in spec:row['position_status']='needs_distance_tolerance'
                else:
                    matrix=np.array(spec['gt_to_prediction_matrix'],float);tolerance=float(spec['distance_tolerance'])
                    if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]) or tolerance<=0:raise ValueError('Invalid transform/tolerance')
                    singular=np.linalg.svd(matrix[:3,:3],compute_uv=False)
                    if singular[-1]<=0 or not np.allclose(singular,singular[0],rtol=1e-3) or np.linalg.det(matrix[:3,:3])<=0:raise ValueError('Transform must be a positive-scale rigid similarity, not a warped fit.')
                    truth=centers@matrix[:3,:3].T+matrix[:3,3]
                    with (run/'counting/pods.csv').open() as f:predrows=list(csv.DictReader(f))
                    pred=np.array([[float(r[k]) for k in ('x','y','z')] for r in predrows]).reshape(-1,3)
                    if len(pred)!=pred_count:raise ValueError('pods.csv disagrees with reported count')
                    metrics,pairs,distances=match(pred,truth,tolerance)
                    detail=dict(ground_truth_source=source,metrics=metrics,tolerance=tolerance,units='prediction normalized-world units',
                        matches=[dict(predicted_id=predrows[i]['pod_id'],gt_id=ids[j],distance=d) for i,j,d in pairs],
                        gt_with_multiple_predictions_nearby=int(((distances<=tolerance).sum(0)>1).sum()),
                        predictions_near_multiple_GT=int(((distances<=tolerance).sum(1)>1).sum()),
                        note='Nearby multiplicities are diagnostics, not verified split/merge classifications. Approximate GT positions are evaluated as landmarks, not instance-mask IoU.')
                    write(out/(name+'_positions.json'),detail);row.update(position_status='evaluated',**metrics)
                    transformed=dict(ids=ids,xyz=truth.tolist());write(out/(name+'_GT_in_prediction_coordinates.json'),transformed)
        except Exception as error:
            row['status']='error';row['error']=str(error);print('EVALUATION_ERROR',name,str(error),flush=True)
        rows.append(row)
    write(out/'gt_schema_report.json',audits)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/'evaluation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    valid=[r for r in rows if r['status']=='count_evaluated']
    write(out/'summary.json',dict(plants_evaluated=len(valid),plants_total=len(rows),count_MAE=float(np.mean([r['absolute_error'] for r in valid])) if valid else None,
        count_RMSE=float(np.sqrt(np.mean([r['signed_error']**2 for r in valid]))) if valid else None,
        mean_bias=float(np.mean([r['signed_error'] for r in valid])) if valid else None,
        note='Metrics use all supported hypotheses, including ambiguous ones; not the unambiguous subset. No count accuracy or GT instance labels are inferred from point counts, colors or object filenames.'))
    for row in rows:print(json.dumps(row),flush=True)
    print('EVALUATION_OUTPUT',out,flush=True)
if __name__=='__main__':main()
