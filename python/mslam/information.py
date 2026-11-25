"""Observation-space sufficient directions for prepared mechanical models."""

import numpy as np

from mslam.active.belief import Marginal, camera_modes


def packet_geometry(model, packet):
    """Whiten by the fixed visual covariance and return conditional means and modes."""
    base, jac, curvature = model.base,model.jac,model.hess
    op,i,scale = packet.interpolation,packet.action,packet.force_scale
    b = np.einsum("pn,rnc->rpc",op,base[:,i])*scale
    j = np.einsum("pn,rknc->rpck",op,jac[:,:,i])*scale
    h = np.einsum("pn,rjknc->rpcjk",op,curvature[:,:,:,i])*scale
    nuisance = getattr(packet,"nuisance",None)
    if nuisance is None:
        nuisance=np.tile(.00012*np.eye(3),(len(op),1))
    metric = Marginal(np.broadcast_to(packet.sd_m,b.shape[1:]),nuisance)
    return metric,b,j,h


def mechanical_basis(visual_metric, nominal, jacobian, curvature, *, force_sd=.035, order=2):
    """Span all mean variations and all reference-varying force covariance modes."""
    r,n,_=nominal.shape
    cols=[nominal.reshape(r,3*n).T,
          jacobian.reshape(r,3*n,-1).transpose(1,0,2).reshape(3*n,-1)]
    if order==2:
        cols.append(curvature.reshape(r,3*n,-1).transpose(1,0,2).reshape(3*n,-1))
    # Including the nominal means also includes every force direction, even if
    # visual covariance is identical across some reference components.
    directions=visual_metric(np.column_stack(cols))
    scale=np.maximum(np.linalg.norm(directions,axis=0),np.finfo(float).tiny)
    vectors,singular,_=np.linalg.svd(directions/scale,full_matrices=False)
    good=singular>singular[0]*max(directions.shape)*np.finfo(float).eps
    return vectors[:,good]


def preserve(model, packet, proposal, order=2):
    """Remove every change to a frozen mixture's relative mechanical likelihood.

    The mechanical model can ingest the corrected observation unchanged. Under
    the documented Gaussian and quadratic contract, the entire posterior is
    invariant even though displacement in the complementary subspace changes.
    """
    white,b,j,h = packet_geometry(model,packet)
    directions = mechanical_basis(white,b,j,h,order=order)
    delta=white(np.asarray(proposal)-packet.displacement).ravel()
    removed=directions@(directions.T@delta)
    axis=white.basis
    # Invert I-U diag(shrink) U^T and then undo diagonal whitening.
    raw=(removed+axis@((white.shrink/(1.-white.shrink))*(axis.T@removed)))*white.sd
    return np.asarray(proposal)-raw.reshape(packet.displacement.shape)


def local_features(model, packet, world, rotation):
    """A nominal linearization for training loss and error attribution."""
    i,scale=packet.action,packet.force_scale
    op=packet.interpolation
    base=(op@model.base[1,i])*scale
    j=np.einsum("pn,knc->pck",op,model.jac[1,:,i])*scale
    t=op@(model.base[2,i]-model.base[0,i])*scale/2.
    h=np.concatenate((j,t[...,None]),axis=2)
    nuisance=getattr(packet,"nuisance",None)
    if nuisance is None:
        nuisance=camera_modes(world,rotation)
    white=Marginal(np.broadcast_to(packet.sd_m,base.shape),np.c_[nuisance,.035*base.ravel()])
    a=white(h).reshape(-1,5)
    # Apply W on the left of J; this represents J^T W^T W as 5 by 3N.
    operator=white(a).T
    return base,a,operator
