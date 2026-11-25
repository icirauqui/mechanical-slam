"""Metric material association and robust camera feedback from predicted shape."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


def ray_surface(vertices, faces, directions):
    """Return front-most triangle coordinates for rays with positive camera z."""
    a,b,c = vertices[faces].transpose(1,0,2)
    e0,e1 = b-a,c-a
    normals=np.cross(e0,e1)
    denom=np.einsum("ki,fi->kf",directions,normals)
    d=np.einsum("fi,fi->f",normals,a)
    z=np.divide(d,denom,out=np.full_like(denom,-1.),where=abs(denom)>1e-12)
    points=z[...,None]*directions[:,None]-a
    uu,vv,uv = (np.einsum("fi,fi->f",p,q) for p,q in ((e0,e0),(e1,e1),(e0,e1)))
    u=np.einsum("kfi,fi->kf",points,e0)
    v=np.einsum("kfi,fi->kf",points,e1)
    det=np.maximum(uu*vv-uv**2,1e-25)
    x,y=(u*vv-v*uv)/det,(v*uu-u*uv)/det
    inside=(x>=-1e-7)&(y>=-1e-7)&(x+y<=1+1e-7)&(z>0.)
    front=np.where(inside,z,np.inf)
    f=front.argmin(axis=1)
    i=np.arange(len(f))
    return faces[f],np.stack([1-x[i,f]-y[i,f],x[i,f],y[i,f]],axis=1),front[i,f]


def associate(points, model, fixture, refine=True):
    rays=points/points[:,2:]
    if refine:
        def residual(delta):
            _,_,z=ray_surface(model.rest+fixture+delta,model.faces,rays)
            error=np.where(np.isfinite(z),np.clip(z-points[:,2],-.023,.023),.023)
            return np.r_[error/.0015,delta/.008]
        fit=least_squares(residual,np.zeros(3),diff_step=.01,loss="soft_l1",
                          bounds=(-.013,.013),max_nfev=20)
        fixture=fixture+fit.x
    nodes,weights,z=ray_surface(model.rest+fixture,model.faces,rays)
    keep=np.abs(z-points[:,2])<=.014
    interpolation=np.zeros((len(points),len(model.rest)))
    interpolation[np.arange(len(points))[:,None],nodes]=np.where(keep[:,None],weights,0.)
    return interpolation,keep,fixture


@dataclass(frozen=True)
class Pose:
    center: np.ndarray
    rotation: np.ndarray
    mode: str
    residual_m: float
    inliers: int

    def world(self, camera):
        return camera@self.rotation+self.center


def recover_pose(observed, target, precision, previous=None, *, mode="mechanical"):
    if len(target)<12:
        return None
    weights=np.asarray(precision,dtype=float)
    robust=np.ones(len(weights))
    for _ in range(5):
        use=weights*robust
        a=np.average(observed,axis=0,weights=use)
        b=np.average(target,axis=0,weights=use)
        M=((observed-a)*use[:,None]).T@(target-b)
        u,s,v=np.linalg.svd(M)
        if s[1]<.018*s[0]:
            return None
        R=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
        center=b-a@R
        residual=np.linalg.norm(observed@R+center-target,axis=1)
        robust=1./np.maximum(1.,residual/.0014)
    valid=residual<.0028
    if valid.sum()<12 or valid.mean()<.55 or np.median(residual)>.002:
        return None
    if previous is not None and np.linalg.norm(center-previous.center)>.048:
        return None
    return Pose(center,R,mode,float(np.median(residual)),int(valid.sum()))


def laplacian(faces, size):
    edges=np.zeros((size,size))
    for i in range(3):
        a,b=faces[:,i],faces[:,(i+1)%3]
        edges[a,b]=edges[b,a]=1.
    L=np.diag(edges.sum(axis=1))-edges
    fixed=np.zeros(size)
    fixed[:16]=fixed[-16:]=1.
    return .045*(L.T@L)+np.diag(fixed*5.+.003)


def surface_update(B, measurements, predicted, regularizer, strength):
    if not len(B):
        return predicted.copy()
    g=B.T@B
    return predicted+np.linalg.solve(g+strength*regularizer,B.T@(measurements-B@predicted))


def extrapolate(static, index):
    """Short constant-twist extrapolation from the four latest static poses."""
    from scipy.spatial.transform import Rotation
    if len(static)<4:
        return None
    sample=static[-4:]
    frames=np.array([j for j,_ in sample])
    target=index-frames[-1]
    if target<=0 or target>10 or np.max(np.diff(frames))>3:
        return None
    anchor=sample[-1][1]
    dx=np.stack([q.center-anchor.center for _,q in sample])
    dr=Rotation.from_matrix(np.stack([q.rotation@anchor.rotation.T for _,q in sample])).as_rotvec()
    time=frames-frames[-1]
    slope=lambda y: (time@y)/(time@time)
    return Pose(anchor.center+target*slope(dx),
                Rotation.from_rotvec(target*slope(dr)).as_matrix()@anchor.rotation,
                "motion",0.,0)


def regularized_pose(observed,target,precision,motion,*,mode,shape_modes=None):
    """Use a motion prior only when a two-dimensional metric support is present."""
    from scipy.spatial.transform import Rotation
    if motion is None or len(observed)<12:
        return None
    centered=target-target.mean(axis=0)
    if np.linalg.svd(centered,compute_uv=False)[1]/np.sqrt(len(centered))<.0045:
        return None
    weight=np.sqrt(precision/np.median(precision)).clip(.30,2.4)
    whiten=None
    if shape_modes is not None:
        from mslam.active.belief import Marginal
        whiten=Marginal(np.broadcast_to(.00150/weight[:,None], observed.shape),shape_modes)
    def transformed(x):
        R=Rotation.from_rotvec(x[:3]).as_matrix()@motion.rotation
        return observed@R+motion.center+x[3:],R
    def residual(x):
        p,_=transformed(x)
        e=(p-target)*weight[:,None]/.00150 if whiten is None else whiten(p-target)
        return np.r_[e.ravel(),x[:3]/.022,x[3:]/.012]
    fit=least_squares(residual,np.zeros(6),loss="huber",max_nfev=16,
                      bounds=([-0.10]*3+[-.045]*3,[.10]*3+[.045]*3))
    points,R=transformed(fit.x)
    error=np.linalg.norm(points-target,axis=1)
    valid=error<.003
    if valid.sum()<12 or valid.mean()<.6 or np.median(error)>.0024:
        return None
    return Pose(motion.center+fit.x[3:],R,mode,float(np.median(error)),int(valid.sum()))
