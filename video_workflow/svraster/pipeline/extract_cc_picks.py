#!/usr/bin/env python3
"""Conservative CCB2/v50 single-point-label extraction, verified against matching PLY XYZ bytes."""
import argparse,re,struct,csv
from pathlib import Path
import numpy as np
from evaluate_soybean import ply

def extract(bin_path,ply_path):
    b=Path(bin_path).read_bytes()
    if b[:4]!=b'CCB2' or struct.unpack_from('<I',b,4)[0]!=50:
        raise ValueError('Only the inspected CCB2/v50 layout is supported; export picked-point CSV from CloudCompare for other versions.')
    values,_=ply(ply_path);points=np.column_stack([values[k] for k in ('x','y','z')]).astype('<f4')
    raw=points.tobytes();positions=[];start=0
    while True:
        at=b.find(raw,start)
        if at<0:break
        if at>=5 and struct.unpack_from('<I',b,at-4)[0]==len(points) and b[at-5]==3:positions.append(at)
        start=at+len(raw)
    if not positions:raise ValueError('PLY point ordering/coordinates do not exactly match a BIN cloud; refusing guessed positions.')
    cloud_headers=[]
    pattern=struct.pack('<Q',257)
    for m in re.finditer(re.escape(pattern),b):
        offset=m.start()
        if offset+16>len(b):continue
        uid=struct.unpack_from('<I',b,offset+8)[0];n=struct.unpack_from('>I',b,offset+12)[0]
        if not 0<n<=8192 or n%2 or offset+16+n>len(b):continue
        try:name=b[offset+16:offset+16+n].decode('utf-16-be')
        except UnicodeError:continue
        if name and all(c.isprintable() for c in name):cloud_headers.append((offset,uid,name))
    valid_clouds={}
    for at in positions:
        candidates=[h for h in cloud_headers if 0<at-h[0]<65536]
        if not candidates:continue
        h=max(candidates);valid_clouds[h[1]]=h[2]
    if not valid_clouds:raise ValueError('Cannot validate BIN cloud IDs.')
    rows=[]
    for m in re.finditer(rb'(?:\x00[\x20-\x7e]){3,}',b):
        name=m.group().decode('utf-16-be')
        match=re.fullmatch(r'Point #(\d+)',name)
        if not match:continue
        if m.start()<16 or m.end()+28>len(b):continue
        if struct.unpack_from('<Q',b,m.start()-16)[0]!=35:continue
        if struct.unpack_from('>I',b,m.start()-4)[0]!=len(m.group()):continue
        # The inspected layout has no metadata entries and one picked point.
        if b[m.end():m.end()+8]!=bytes.fromhex('02 00 00 00 00 00 00 00'):raise ValueError('Unrecognized label metadata layout')
        if struct.unpack_from('<I',b,m.end()+12)[0]!=0 or struct.unpack_from('<I',b,m.end()+16)[0]!=1:raise ValueError('Label is not a supported single-point pick')
        index,cloud=struct.unpack_from('<II',b,m.end()+20)
        if cloud not in valid_clouds:raise ValueError('Numbered label refers to a different cloud than the matching PLY.')
        if index>=len(points):raise ValueError('Picked-point index out of range')
        xyz=points[index]
        rows.append(dict(pod_id=int(match[1]),x=float(xyz[0]),y=float(xyz[1]),z=float(xyz[2]),label=name,point_index=index,cloud_id=cloud))
    if not rows:raise ValueError('No validated numbered labels')
    rows.sort(key=lambda r:r['pod_id'])
    if [r['pod_id'] for r in rows]!=list(range(len(rows))):raise ValueError('Numbered labels are not a unique contiguous 0-based list; manual review required.')
    if len({(r['cloud_id'],r['point_index']) for r in rows})!=len(rows):raise ValueError('Duplicate picked location')
    return rows
