"""Associate pair-local optical identities with persistent canonical surface support."""
from dataclasses import dataclass

import cv2
import numpy as np

from .belief import Observation, camera_modes
from .camera import assign, flow, lift, local_depth, pose_from_rig, sample_depth


@dataclass
class Atlas:
    """Fuse unloaded depth by barycentric association without inventing cross-view IDs."""
    reference: np.ndarray

    def __post_init__(self):
        self.weight = np.zeros(len(self.reference))
        self.target = np.zeros_like(self.reference)

    def accept(self, interpolation, points):
        weights = interpolation.T
        local_error = points-interpolation@self.reference
        clipped = np.clip(local_error,-.004,.004)
        self.target += weights@clipped
        self.weight += weights.sum(axis=1)

    @property
    def canonical(self):
        return self.reference+self.target/(3.+self.weight[:,None])


@dataclass(frozen=True)
class Detection:
    first: np.ndarray
    second: np.ndarray
    confidence: np.ndarray


def poses(pair,board,intrinsics):
    return (pose_from_rig(pair.rgb0,board,intrinsics),pose_from_rig(pair.rgb1,board,intrinsics))


def detect(pair):
    mask=cv2.erode(((pair.depth0>.40)&(pair.depth0<.77)).astype(np.uint8),
                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    return Detection(*flow(pair.rgb0,pair.rgb1,mask))


def build_packet(pair, detection, views, intrinsics, reference, faces, action, method="local"):
    a,b,confidence = detection.first,detection.second,detection.confidence
    v0,v1 = views
    if v0 is None or v1 is None or len(a)<10:
        return None,None
    _,op,g = assign(a,pair.depth0,v0,intrinsics,reference,faces)
    if method=="raw":
        z0,z1 = sample_depth(pair.depth0,a),sample_depth(pair.depth1,b)
        g &= (z1>.39)&(z1<.77)
    else:
        z0,g0 = local_depth(pair.depth0,a)
        z1,g1 = local_depth(pair.depth1,b)
        g &= g0&g1
    if g.sum()<10:
        return None,None
    p0,p1=(v.world(lift(u[g],z[g],intrinsics)) for v,u,z in ((v0,a,z0),(v1,b,z1)))
    op = op[g]
    # Avoid treating repeated measurements of a small barycentric cell as independent.
    cell = np.argmax(op,axis=1)
    density = np.sqrt(np.maximum(1.,np.bincount(cell,minlength=len(reference))[cell]/2.))
    base=.00033 if method=="raw" else .00017
    sd = (base+confidence[g]*.00035)*density
    packet = Observation(action,op,p1-p0,sd[:,None],pair.scale,camera_modes(p0,v0.rotation))
    arrays = dict(uv0=a[g],uv1=b[g],p0=p0,p1=p1,confidence=confidence[g],
                  centers=np.stack([v0.center,v1.center]),rotations=np.stack([v0.rotation,v1.rotation]))
    return packet,arrays
