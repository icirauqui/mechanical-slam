"""Image-local material tracking and a measured rigid-reference pose factor."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from mslam.coupled.vision import ray_surface

SENSOR_COLORS = np.array([[45,220,255], [45,255,84], [235,40,255], [250,42,59],
                          [44,123,255], [100,255,43], [255,45,139], [48,255,213],
                          [40,188,255], [164,255,45], [255,45,210], [45,255,145]],
                         dtype=np.uint8)
UV_TO_MONO = cv2.COLOR_RGB2GRAY


@dataclass(frozen=True)
class View:
    center: np.ndarray
    rotation: np.ndarray

    def world(self, xyz):
        return np.asarray(xyz) @ self.rotation + self.center

    def local(self, xyz):
        return (np.asarray(xyz)-self.center) @ self.rotation.T


def look(angle, radius=.60, axial=0., target=(0.,0.,0.)):
    """Commanded orbital pose. Only the sensor environment knows the realized pose."""
    c = np.array([axial,np.sin(angle)*radius,-np.cos(angle)*radius])
    forward = np.asarray(target)-c
    forward /= np.linalg.norm(forward)
    down = np.cross(forward,[1.,0.,0.])
    down /= np.linalg.norm(down)
    right = np.cross(down,forward)
    return View(c,np.stack((right,down,forward)))


def pixels(xyz, intrinsics):
    return xyz[..., :2]/xyz[..., 2:]*intrinsics.diagonal()[:2]+intrinsics[:2,2]


def sample_depth(depth, uv):
    return map_coordinates(depth,[uv[:,1],uv[:,0]],order=1,mode="constant",cval=0.)


def lift(uv, z, intrinsics):
    return np.column_stack(((uv-intrinsics[:2,2])/intrinsics.diagonal()[:2],np.ones(len(uv))))*z[:,None]


def pose_from_rig(rgb, board, intrinsics):
    # Exact chromatic classes belong to the simulated calibration instrument.
    # Spatial centroid measurements come from the actual rendered fiducials.
    xy, xyz = [], []
    for i,col in enumerate(SENSOR_COLORS):
        py,px = np.where(np.max(np.abs(rgb.astype(np.int16)-col),axis=2)<=2)
        if len(px)>=9:
            xy.append((float(px.mean()),float(py.mean())))
            xyz.append(board[i])
    if len(xy)<6:
        return None
    xyz, xy = np.asarray(xyz), np.asarray(xy)
    ok, rv, tv = cv2.solvePnP(xyz,xy,intrinsics,None,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    matrix = Rotation.from_rotvec(rv.ravel()).as_matrix()
    residual = pixels(xyz@matrix.T+tv.ravel(),intrinsics)-xy
    if np.sqrt(np.mean(residual**2))>.7:
        return None
    return View(-tv.ravel()@matrix,matrix)


def flow(rest, loaded, mask, count=210):
    """Seed in the current unloaded view, then check same-patch identity both ways."""
    a,b = (cv2.cvtColor(x,UV_TO_MONO) for x in (rest,loaded))
    feat = cv2.goodFeaturesToTrack(a,count,.012,6.,mask=mask.astype(np.uint8))
    if feat is None:
        return np.empty((0,2)),np.empty((0,2)),np.empty(0)
    cv2.cornerSubPix(a,feat,(4,4),(-1,-1),(3,20,.02))
    settings = dict(winSize=(19,19),maxLevel=3,criteria=(3,25,.01))
    nxt,v,e=cv2.calcOpticalFlowPyrLK(a,b,feat,None,**settings)
    back,w,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**settings)
    err=np.linalg.norm((feat-back)[:,0],axis=1)
    good=v[:,0].astype(bool)&w[:,0].astype(bool)&(err<.65)&(e[:,0]<18.)
    return feat[good,0],nxt[good,0],err[good]+.028*e[good,0]


def assign(uv, depth, pose, intrinsics, rest, faces, tolerance=.008):
    z=sample_depth(depth,uv)
    obs=pose.world(lift(uv,z,intrinsics))
    rays=lift(uv,np.ones(len(uv)),intrinsics)@pose.rotation
    nodes,w,t=ray_surface(rest-pose.center,faces,rays)
    good=np.isfinite(t)&(np.abs(t-z)<tolerance)&(z>.35)&(z<.76)
    matrix=np.zeros((len(uv),len(rest)))
    matrix[np.arange(len(uv))[:,None],nodes]=np.where(good[:,None],w,0.)
    return obs,matrix,good


def local_depth(depth, uv, radius=2):
    """Evaluate a locally planar patch at its subpixel center, excluding depth edges."""
    offsets=np.stack(np.meshgrid(np.arange(-radius,radius+1),np.arange(-radius,radius+1)),axis=-1).reshape(-1,2)
    values=sample_depth(depth,(uv[:,None]+offsets).reshape(-1,2)).reshape(len(uv),-1)
    # A centered balanced design makes the plane's fitted intercept the mean.
    mean=values.mean(1)
    spans=np.ptp(values,axis=1)
    return mean,(spans<.010)&(values.min(axis=1)>.34)&(values.max(axis=1)<.78)
