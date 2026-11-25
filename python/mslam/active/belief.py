"""Mechanical belief with marginalized correlated visual and force errors."""
from dataclasses import dataclass

import numpy as np

from mslam.coupled.inverse import Inverse, Packet


@dataclass(frozen=True)
class Observation(Packet):
    # Columns are independent unit-normal nuisance coordinates in world metres.
    nuisance: np.ndarray | None = None


class Marginal:
    """Whiten a diagonal plus low-rank covariance via a thin decomposition."""

    def __init__(self, sd, modes):
        self.sd = np.asarray(sd).flatten()
        if np.any(~np.isfinite(self.sd)) or np.any(self.sd <= 0):
            raise ValueError("observation errors must be positive and finite")
        self.basis, singular, _ = np.linalg.svd(modes/self.sd[:, None], full_matrices=False)
        self.shrink = 1.-1./np.sqrt(1.+singular**2)
        self.logdet = float(np.log1p(singular**2).sum())

    def __call__(self, x):
        shape = x.shape
        y = x.reshape(len(self.sd),-1)/self.sd[:,None]
        result = y-self.basis@(self.shrink[:,None]*(self.basis.T@y))
        return result.reshape(shape)


def camera_modes(points, rotation, translation_sd=.00011, angular_sd=.00052, depth_sd=.00014):
    xyz = points-points.mean(axis=0)
    n = len(points)
    translation = np.broadcast_to(np.eye(3)*translation_sd,(n,3,3))
    angular = np.cross(np.eye(3)[None],xyz[:,None]).transpose(0,2,1)*angular_sd
    axis = rotation[2]
    gradient = np.c_[np.ones(n),(xyz@rotation[0])/.15,(xyz@rotation[1])/.05]
    depth = axis[None,:,None]*gradient[:,None,:]*np.array([1.,.35,.35])*depth_sd
    return np.concatenate((translation,angular,depth),axis=-1).reshape(3*n,-1)


class JointInverse(Inverse):
    """Eliminate each packet's shared latent 3D pose and depth terms by marginalization."""

    def measurements(self, reference, packet):
        model, action = self.model, packet.action
        op, scale = packet.interpolation, packet.force_scale
        base = (op@model.base[reference,action])*scale
        nuisance = getattr(packet,"nuisance",None)
        if nuisance is None:
            nuisance = np.tile(np.eye(3),(len(base),1))*self.rigid_sd
        modes = np.c_[base.ravel()*self.force_sd,nuisance]
        white = Marginal(np.broadcast_to(packet.sd_m,base.shape),modes)
        y = white(packet.displacement-base).ravel()
        j = white(np.einsum("kn,inc->kci",op,model.jac[reference,:,action])*scale).reshape(len(y),4)
        second = white(np.einsum("kn,ijnc->kcij",op,model.hess[reference,:,:,action])*scale)
        return y,j,second.reshape(len(y),4,4)*float(self.order==2),white.logdet


def update_designs(model, op, world, rotation, action, sigma, theta=None):
    """Expected regional and thickness information with the same sensing nuisance model."""
    theta = np.zeros(4) if theta is None else theta
    reference = 1
    base = op@model.field(reference,action,theta)
    dx = np.einsum("kn,inc->kci",op,model.derivatives(reference,action,theta))
    # Fifth coordinate moves by one surveyed 9% thickness step.
    dh = op@(model.field(2,action,theta)-model.field(0,action,theta))/2.
    j = np.concatenate((dx,dh[...,None]),axis=2).reshape(-1,5)
    modes = np.c_[base.ravel()*.035,camera_modes(world,rotation)]
    white = Marginal(np.full(j.shape[0],sigma),modes)
    j = white(j)
    return j.T@j


def predictive_modes(model, estimate, action, scale, op):
    """Linearized correlated shape errors in a previously unassimilated pose factor."""
    reference=int(estimate.reference.argmax())
    jac=np.einsum("kn,inc->kci",op,model.derivatives(
        reference,action,estimate.centers[reference]))*scale
    centered=estimate.centers-estimate.mean
    between=(centered.T*estimate.reference)@centered
    # The total mixture covariance already contains movement of material
    # means across thicknesses. Account for it once through the field means.
    value, axes=np.linalg.eigh(estimate.covariance-between)
    material=jac.reshape(-1,4)@(axes*np.sqrt(np.maximum(value,0.)))
    states=np.stack([(op@model.field(ref,action,theta)).ravel()*scale
                     for ref,theta in enumerate(estimate.centers)])
    average=estimate.reference@states
    thickness=((states-average)*np.sqrt(estimate.reference)[:,None]).T
    return np.c_[material,thickness,.035*average]
