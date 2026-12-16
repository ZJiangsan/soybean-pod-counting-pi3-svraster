"""Shared file formats and pure geometry for the soybean pipeline."""
import hashlib,json,os
from pathlib import Path
import numpy as np


def read(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    if Path(path).name == 'cases.json':
        text = text.replace('$HOME/', Path.home().as_posix() + '/')
    return json.loads(text)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def focus_from_cameras(poses):
    """Least-squares intersection of optical axes in OpenGL camera convention."""
    centers=poses[:,:3,3];directions=-poses[:,:3,2]
    directions=directions/np.linalg.norm(directions,axis=1,keepdims=True)
    projectors=np.eye(3)[None]-directions[:,:,None]*directions[:,None,:]
    a=projectors.sum(0);b=np.einsum('nij,nj->i',projectors,centers)
    if np.linalg.cond(a)>1e6:raise ValueError('Camera axes do not constrain a target center; supply an explicit region.json.')
    focus=np.linalg.solve(a,b)
    residual=np.linalg.norm(np.einsum('nij,nj->ni',projectors,focus-centers),axis=1)
    distance=float(np.median(np.linalg.norm(centers-focus,axis=1)))
    if distance<=0 or not np.isfinite(distance):raise ValueError('Invalid camera geometry.')
    return focus,distance,float(np.median(residual)/distance)


def region_from_cameras(poses,radius_fraction=.18,height_fraction=.50):
    focus,distance,residual=focus_from_cameras(poses)
    half=np.array([radius_fraction,radius_fraction,height_fraction])*distance
    return dict(minimum=(focus-half).tolist(),maximum=(focus+half).tolist(),
                center=focus.tolist(),camera_distance=distance,focus_residual_fraction=residual,
                source='automatic_camera_focus_box',review_required=True,
                coordinate_system='nerfstudio_normalized_world',units='arbitrary reconstruction units')


def inside(points,region,margin=0.):
    return ((points>=np.array(region['minimum'])-margin)&(points<=np.array(region['maximum'])+margin)).all(1)


def stable_sample(mask,count,key,offset=(0,0)):
    y,x=np.nonzero(mask)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'))
    if not len(x):return np.empty((0,2),np.int64)
    select=rng.choice(len(x),min(count,len(x)),replace=False)
    return np.column_stack((y[select]+offset[0],x[select]+offset[1]))


def reliable_depth(points,depth,expected,alpha,absolute=.005,relative=.10,min_alpha=.9):
    return (np.isfinite(points).all(1)&np.isfinite(depth)&np.isfinite(expected)&np.isfinite(alpha)&
            (depth>0)&(expected>0)&(alpha>=min_alpha)&(np.abs(depth-expected)<=np.maximum(absolute,relative*depth)))


def voxel_reduce(points,colors,voxel):
    if not len(points):return np.empty((0,3)),np.empty((0,3),np.uint8)
    _,indices=np.unique(np.floor(points/voxel).astype(np.int64),axis=0,return_index=True)
    return points[indices],colors[indices]


def write_ply(path,points,colors,ids=None):
    """Binary PLY with optional per-point integer instance_id; no Open3D needed."""
    points=np.asarray(points).reshape(-1,3);colors=np.asarray(colors,dtype=np.uint8).reshape(-1,3)
    if len(points)!=len(colors):raise ValueError('PLY points/colors mismatch')
    fields=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]
    if ids is not None:fields.append(('instance_id','<i4'))
    array=np.empty(len(points),dtype=fields)
    for i,k in enumerate(('x','y','z')):array[k]=points[:,i]
    for i,k in enumerate(('red','green','blue')):array[k]=colors[:,i]
    if ids is not None:array['instance_id']=ids
    header='ply\nformat binary_little_endian 1.0\ncomment pipeline world coordinates; see camera_manifest.json; arbitrary units\nelement vertex '+str(len(points))+'\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n'
    if ids is not None:header+='property int instance_id\n'
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('wb') as f:f.write((header+'end_header\n').encode());f.write(array.tobytes())
