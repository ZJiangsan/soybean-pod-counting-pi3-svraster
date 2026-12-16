"""Pinhole conventions shared by preparation, rendering, and CPU checks."""
import numpy as np

def pose4(value):
    a=np.asarray(value,dtype=np.float64)
    if a.shape==(3,4):a=np.vstack([a,[0,0,0,1]])
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
        raise ValueError('Invalid OpenGL camera-to-world pose')
    if not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-3) or np.linalg.det(a[:3,:3])<.99:
        raise ValueError('Camera rotation is not orthonormal')
    return a

def world_from_z(frame,uv,z):
    """uv is pixel center in the NATIVE calibration; z is forward camera depth."""
    fx,fy,cx,cy=frame['intrinsics'];uv=np.asarray(uv);z=np.asarray(z)
    local=np.column_stack([(uv[:,0]-cx)/fx*z,-(uv[:,1]-cy)/fy*z,-z])
    t=pose4(frame['pose'])
    return local@t[:3,:3].T+t[:3,3]

def depth_gate(z,mean,alpha,alpha_min,scene_distance):
    return (np.isfinite(z)&np.isfinite(mean)&np.isfinite(alpha)&(z>0)&(mean>0)&
            (alpha>=alpha_min)&(np.abs(z-mean)<=np.maximum(.005*scene_distance,.15*mean)))
