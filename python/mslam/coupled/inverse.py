"""Prepared multi-region elasticity, nuisance-aware updates and intervention design."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax


@dataclass(frozen=True)
class Response:
    rest: np.ndarray
    faces: np.ndarray
    base: np.ndarray
    jac: np.ndarray
    hess: np.ndarray
    factors: np.ndarray
    amplitude: np.ndarray
    preparation_s: float

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as stored:
            return cls(*(stored[key] for key in ("rest","faces","base","jac","hess","factors",
                                                 "amplitude","preparation_s")))

    def field(self, ref, actions, theta, order=2):
        base, a, b = self.base[ref], self.jac[ref], self.hess[ref]
        out = base[actions]+np.einsum("i,i...->...",theta,a[:,actions])
        if order == 2:
            out += .5*np.einsum("i,j,ij...->...",theta,theta,b[:,:,actions])
        return out

    def derivatives(self, ref, action, theta, order=2):
        return self.jac[ref,:,action]+(
            np.einsum("j,ij...->i...",theta,self.hess[ref,:,:,action]) if order==2 else 0.)


def transfer(uv):
    """Piecewise linear surface transfer on the actual periodic triangular mesh."""
    coords = np.c_[np.clip(uv[:,0],0,1)*8, (uv[:,1]%1)*16]
    i,j = np.minimum(coords.astype(int),[7,15]).T
    u,v = (coords-np.c_[i,j]).T
    n0,n1,n2,n3 = i*16+j,(i+1)*16+j,(i+1)*16+(j+1)%16,i*16+(j+1)%16
    first = u>=v
    weights = np.zeros((len(uv),144))
    ids = np.arange(len(uv))
    weights[ids,n0] = 1-np.maximum(u,v)
    weights[ids,n2] = np.minimum(u,v)
    weights[ids,np.where(first,n1,n3)] = abs(u-v)
    return weights


@dataclass(frozen=True)
class Packet:
    action: int
    interpolation: np.ndarray
    displacement: np.ndarray
    sd_m: np.ndarray
    force_scale: float = 1.


class Whiten:
    """Apply the inverse square root of I + U U^T without a dense covariance."""

    def __init__(self, sd, model, force_sd, rigid_sd):
        self.sd = np.broadcast_to(sd, model.shape).ravel()
        if (self.sd<=0).any() or not np.isfinite(self.sd).all():
            raise ValueError("displacement standard deviations must be finite and positive")
        modes = np.c_[model.ravel()*force_sd, np.tile(np.eye(3),(len(model),1))*rigid_sd]
        self.basis, s, _ = np.linalg.svd(modes/self.sd[:,None], full_matrices=False)
        self.shrink = 1-1/np.sqrt(1+s*s)
        self.logdet = np.log1p(s*s).sum()

    def __call__(self, values):
        x = values.reshape(len(self.sd),-1)/self.sd[:,None]
        return x - self.basis@(self.shrink[:,None]*(self.basis.T@x))


def prior(graph):
    identity = np.eye(4)/.72**2
    if graph:
        edges = np.array([[1,-1,0,0],[1,0,-1,0],[0,1,0,-1],[0,0,1,-1]])
        # Cyclic axial/angular material neighbourhood. No supervised weights.
        identity += .42*(edges.T@edges)
    return identity


@dataclass(frozen=True)
class Estimate:
    mean: np.ndarray
    covariance: np.ndarray
    centers: np.ndarray
    reference: np.ndarray
    residual: float
    ms: float
    jac_rank: int
    min_information: float

    def forecast(self, model, actions, order=2):
        states = np.stack([model.field(h,actions,x,order) for h,x in enumerate(self.centers)])
        return np.einsum("r,r...->...",self.reference,states)


class Inverse:
    def __init__(self, model, *, order=2, graph=False, material=True, fixed_reference=False,
                 force_sd=.025, rigid_sd=.00012):
        self.model = model
        self.order = order
        self.ridge = prior(graph)
        self.material = material
        self.reference = [1] if fixed_reference else list(range(len(model.factors)))
        self.force_sd, self.rigid_sd = force_sd, rigid_sd

    def measurements(self, reference, packet):
        model, i = self.model, packet.action
        b = packet.interpolation
        scale = packet.force_scale
        predicted = (b@model.base[reference,i])*scale
        obs = packet.displacement
        w = Whiten(packet.sd_m,predicted,self.force_sd,self.rigid_sd)
        y = w(obs-predicted).ravel()
        coeff = np.einsum("kn,inc->kci",b,model.jac[reference,:,i])*scale
        a = w(coeff)
        if self.order == 2:
            curvature = np.einsum("kn,ijnc->kcij",b,model.hess[reference,:,:,i])*scale
            b = w(curvature).reshape(len(y),4,4)
        else:
            b = np.zeros((len(y),4,4))
        return y,a,b,w.logdet

    def fit(self, packets):
        timer = time.perf_counter()
        model = self.model
        centers = np.zeros((len(model.factors),4))
        variances = np.zeros((len(model.factors),4,4))
        masses = np.full(len(model.factors),-np.inf)
        errors = np.full(len(masses),np.inf)
        ranks = np.zeros(len(masses),int)
        shortest = np.zeros(len(masses))
        root = np.linalg.cholesky(self.ridge).T
        prior_logdet = np.linalg.slogdet(self.ridge)[1]
        for ref in self.reference:
            if not packets:
                masses[ref] = 0.
                variances[ref] = np.linalg.inv(self.ridge) if self.material else 0
                errors[ref] = 0.
                continue
            terms = list(zip(*(self.measurements(ref,p) for p in packets),strict=True))
            y,a,b = (np.concatenate(terms[i]) for i in range(3))
            def calc_res(x):
                return a@x + .5*np.einsum("kij,i,j->k",b,x,x) - y
            def calc_jac(x):
                return a + np.einsum("kij,j->ki",b,x)
            if self.material:
                result = least_squares(lambda x:np.r_[calc_res(x),root@x],np.zeros(4),
                                       jac=lambda x:np.r_[calc_jac(x),root],
                                       bounds=(-.85,.85), max_nfev=28)
                centers[ref] = result.x
                dj = calc_jac(result.x)
                h = dj.T@dj+self.ridge
                variances[ref] = np.linalg.inv(h)
                masses[ref] = -.5*(result.fun@result.fun+np.linalg.slogdet(h)[1]-prior_logdet+sum(terms[3]))
                s = np.linalg.svd(dj,compute_uv=False)
                ranks[ref], shortest[ref] = np.count_nonzero(s>=1), s[-1]
            else:
                masses[ref] = -.5*(y@y+sum(terms[3]))
            errors[ref] = np.sqrt(np.mean(calc_res(centers[ref])**2))
        weights = softmax(masses)
        mean = weights@centers
        dc = centers-mean
        cov = np.einsum("r,rij->ij",weights,variances+dc[:,:,None]*dc[:,None,:])
        best = int(weights.argmax())
        return Estimate(mean,cov,centers,weights,float(errors[best]),
                        (time.perf_counter()-timer)*1000,int(ranks[best]),float(shortest[best]))

    def choose(self, planned, estimate, objective="contrast", query=None, hidden=None):
        """Greedy Gaussian variance reduction with projected force and translation modes."""
        ref = int(estimate.reference.argmax())
        covariance = estimate.covariance
        theta = estimate.centers[ref]
        if objective == "forecast":
            jac = self.model.jac[ref][:,query][:,:,hidden]
            goal = np.moveaxis(jac,0,-1).reshape(-1,4)
            weighting = goal.T@goal
        else:
            weighting = np.eye(4)
        best_score = -np.inf
        best = None
        for packet in planned:
            predicted = packet.interpolation@self.model.field(ref,packet.action,theta,self.order)
            w = Whiten(packet.sd_m,predicted,self.force_sd,self.rigid_sd)
            raw = self.model.derivatives(ref,packet.action,theta,self.order)
            a = w(np.einsum("kn,inc->kci",packet.interpolation,raw))
            after = np.linalg.inv(np.linalg.inv(covariance)+a.T@a)
            score = np.trace(weighting@(covariance-after))
            if score>best_score:
                best_score,best = float(score),packet.action
        return best
