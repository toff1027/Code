"""Place each speed candidate on the path actually used by the official lateral controller."""
import numpy as np

def along_path(distances,path):
    path=np.asarray(path,dtype=float);points=np.vstack([np.zeros((1,2)),path]);keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-5];points=points[keep]
    if len(points)<2:return np.stack([distances,np.zeros_like(distances)],-1).astype('float32')
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    target=np.asarray(distances);out=np.stack([np.interp(target,lengths,points[:,j]) for j in range(2)],-1)
    extra=target>lengths[-1]
    tangent=(points[-1]-points[-2])/np.linalg.norm(points[-1]-points[-2]);out[extra]=points[-1]+(target[extra]-lengths[-1])[:,None]*tangent
    return out.astype('float32')
