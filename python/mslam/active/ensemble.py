"""Goal-directed acquisition using an ensemble of material/reference explanations."""
import numpy as np

from mslam.active.belief import Marginal, camera_modes


def posterior_ensemble(model, estimate, normal):
    if estimate is None:
        return np.tile(np.arange(3),len(normal)), np.repeat(normal*.72,3,axis=0), np.full(len(normal)*3,1./(len(normal)*3))
    shift = estimate.centers-estimate.mean
    within = estimate.covariance-(shift.T*estimate.reference)@shift
    v,q = np.linalg.eigh(within)
    points = normal @ (q*np.sqrt(np.maximum(v,0.))).T
    points = np.clip(estimate.centers[None]+points[:, None, :],-.85,.85)
    return np.tile(np.arange(3),len(normal)),points.reshape(-1,4),np.tile(estimate.reference,len(normal))/len(normal)


def predictions(model, actions, reference, parameters):
    fields = np.empty((len(reference),len(actions),len(model.rest),3))
    for ref in range(len(model.factors)):
        selected = reference==ref
        x = parameters[selected]
        j, h = model.jac[ref][:,actions], model.hess[ref][:,:,actions]
        fields[selected] = (model.base[ref,actions]
                            + np.einsum("si,ilnc->slnc", x, j)
                            + .5*np.einsum("si,sj,ijlnc->slnc",x,x,h))
    return fields


def forecast_gains(model, estimate, normal, sites, loads, targets, hidden, support):
    """Expected variance reduction from nonlinear, conditional RGB-D readouts.

    Uses a linear Bayes update in the ensemble of nonlinear fields. Per-site
    support is a predicted availability probability, not the realized mask.
    """
    refs,params,weights = posterior_ensemble(model,estimate,normal)
    actions = np.unique([*loads,*targets])
    values = predictions(model,actions,refs,params)
    idx = np.searchsorted(actions,targets)
    effect = values[:,idx][:,:,hidden]-model.base[refs[:,None],actions[idx]][:,:,hidden]
    effect = effect.reshape(len(weights),-1)
    z = (effect-weights@effect)*np.sqrt(weights[:,None])
    variance = z @ z.T
    prior = np.eye(len(weights))
    scores=[]
    for (op, xyz, rotation), action, visibility in zip(sites,loads,support,strict=True):
        y = np.einsum("mn,snc->smc",op,values[:,np.searchsorted(actions,action)])
        base = np.einsum("s,smc->mc",weights,y)
        modes = np.c_[camera_modes(xyz,rotation),.035*base.ravel()]
        sd = np.broadcast_to(.00034/np.sqrt(np.clip(visibility,.025,1.)),(3,len(op))).T
        v = y-base
        white = Marginal(sd,modes)
        design = white(v.reshape(len(v),-1).T)*np.sqrt(weights)[None]
        gram = design.T @ design
        scores.append(float(np.trace(np.linalg.solve(prior+gram,gram)@variance)))
    return np.asarray(scores),float(np.trace(variance))
