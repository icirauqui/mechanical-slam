"""Sequential evidence and acquisition across explicit mechanical alternatives."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax, logsumexp


@dataclass(frozen=True)
class LinearObservation:
    """Whitened observation predictions for hypotheses and their latent variables."""
    mean: np.ndarray
    design: np.ndarray


class MechanicalBelief:
    """Small exact linear-Gaussian mixture with shared calibration coordinates."""

    def __init__(self, hypothesis_weights, dimension):
        weights=np.asarray(hypothesis_weights)
        self.log_weights=np.log(weights/weights.sum())
        self.mean=np.zeros((len(weights),dimension))
        self.covariance=np.broadcast_to(np.eye(dimension),(len(weights),dimension,dimension)).copy()
        self.residual=[]
        self.size=dimension

    @property
    def probability(self):
        return softmax(self.log_weights)

    def update(self, observation, actual):
        probability_before=self.log_weights.copy()
        means=[]
        covariance=[]
        weights=[]
        energies=[]
        for mu,h,p,x,c in zip(observation.mean,observation.design,
                               probability_before,self.mean,self.covariance,strict=True):
            err=actual-mu-h@x
            prior=np.linalg.inv(c)
            gram=prior+h.T@h
            cov=np.linalg.inv(gram)
            g=h.T@err
            fit=err@err-g@cov@g
            det=np.linalg.slogdet(gram)[1]-np.linalg.slogdet(prior)[1]
            weights.append(p-.5*(fit+det))
            means.append(x+cov@g)
            covariance.append(cov)
            energies.append(float(fit))
        self.log_weights=np.asarray(weights)-logsumexp(weights)
        self.mean=np.asarray(means)
        self.covariance=np.asarray(covariance)
        self.residual.append((len(actual),energies))

    def ensemble(self, observation):
        """Exact first and second moments for each linear conditional block."""
        d=self.size
        nodes=np.vstack((np.eye(d),-np.eye(d)))*np.sqrt(d)
        draw=self.mean[:,None,:]+nodes[None]@np.linalg.cholesky(self.covariance).transpose(0,2,1)
        values=np.einsum("hnd,hqd->hnq",draw,observation.design)+observation.mean[:,None,:]
        return values.reshape(-1,values.shape[-1]),self._ensemble_weights()

    def _ensemble_weights(self):
        return np.repeat(self.probability/(2*self.size),2*self.size)

    def predict(self, goal):
        each=np.einsum("hnd,hd->hn",goal.design,self.mean)+goal.mean
        return self.probability@each

    def compatible(self):
        # A diagnostic in Gaussian units. History dependence and model misspecification
        # require an empirical calibration before turning it into a decision rule.
        return float(min(min(v)/n for n,v in self.residual)) if self.residual else 0.


def _center(samples, weights):
    return (samples-weights@samples)*np.sqrt(weights)[:,None]


def acquisition_statistics(belief, observations, goals):
    """Compact joint moments of mechanics, model labels and proposed measurements."""
    weights=belief._ensemble_weights()
    scores=[]
    for observation in observations:
        v,_=belief.ensemble(observation)
        v=_center(v,weights)
        scores.append(v@v.T)
    target=np.concatenate([belief.ensemble(g)[0]*w for g,w in goals],axis=1)
    latent=_center(target,weights)
    z=latent@latent.T
    return np.asarray(scores),z


def linear_bayes_risk(grams, target):
    posterior=np.linalg.inv(np.eye(target.shape[0])+grams)
    return np.einsum("ij,...ji->...",target,posterior)


def fixed_exhaustive(grams, target, scenario_quality, routes):
    """Exact finite comparison under a common linear-Bayes planning objective."""
    bank=np.asarray(list(routes),dtype=int)
    if not len(bank):
        raise ValueError("no admissible fixed route")
    best=None
    loss=np.inf
    # Chunk by design count to bound repeated Gaussian workspace.
    for start in range(0,len(bank),16):
        group=bank[start:start+16]
        sets=np.empty((len(group),len(scenario_quality),len(target),len(target)))
        for index,x in enumerate(group):
            sets[index]=np.einsum("si,iab->sab",scenario_quality[:,x],grams[x])
        value=linear_bayes_risk(sets,target).mean(axis=1)
        position=int(np.argmin(value))
        if value[position]<loss:
            loss=float(value[position])
            best=group[position].copy()
    return best,loss
