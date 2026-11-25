"""Finite-hypothesis sensor selection with a loss for unresolved estimates."""

import numpy as np
from scipy.special import logsumexp, ndtr


class DecisionDesign:
    """Plan two calibrated scalar acquisitions.

    Observations are conditionally independent given the discrete state.
    Repeated acquisitions count separately and are allowed under that contract.
    """

    def __init__(self, means, sigma, labels, prior, abstain=.25, bins=100):
        self.means = np.asarray(means, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.prior = np.asarray(prior, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if (self.means.ndim != 2 or self.sigma.shape != (len(self.means),)
                or self.prior.shape != (self.means.shape[1],) or labels.shape != self.prior.shape
                or np.any(self.sigma <= 0) or np.any(self.prior <= 0) or bins < 8
                or not 0 < abstain < 1):
            raise ValueError("invalid action model, class prior or abstention loss")
        self.prior = self.prior / self.prior.sum()
        self.log_prior = np.log(self.prior)
        self.labels, inverse = np.unique(labels, return_inverse=True)
        self.classes = np.eye(len(self.labels))[inverse]
        self.abstain = abstain
        self.bins = []
        for mean, sd in zip(self.means, self.sigma):
            edges = np.linspace(mean.min()-6*sd, mean.max()+6*sd, bins+1)
            cdf = ndtr((edges[:,None]-mean[None,:])/sd)
            probabilities = np.diff(np.vstack((np.zeros_like(mean),cdf,np.ones_like(mean))),axis=0)
            self.bins.append(probabilities)

    def risk(self, weight):
        total = weight.sum(axis=-1)
        return np.minimum(total - (weight @ self.classes).max(axis=-1), self.abstain * total)

    def update(self, log_weight, action, value):
        score = log_weight - .5 * ((value-self.means[action]) / self.sigma[action])**2
        return score-logsumexp(score)

    def answer(self, log_weight):
        mass = np.exp(log_weight) @ self.classes
        selected = int(np.argmax(mass))
        return int(self.labels[selected]) if mass[selected] >= 1 - self.abstain else -1

    def one_step(self, weight):
        return np.stack([self.risk(probability * weight).sum(axis=-1)
                         if weight.ndim == 1 else
                         self.risk(probability * weight[:, None, :]).sum(axis=-1)
                         for probability in self.bins], axis=-1)

    def optimal(self):
        fixed, adaptive = [], []
        for probability in self.bins:
            after = probability * self.prior
            risks = self.one_step(after)
            fixed.append(risks.sum(axis=0))
            adaptive.append(risks.min(axis=1).sum())
        fixed = np.asarray(fixed)
        i,j = np.unravel_index(np.argmin(fixed), fixed.shape)
        return (int(i),int(j)), int(np.argmin(adaptive)), fixed, np.array(adaptive)

    def information_action(self, log_weight):
        weight = np.exp(log_weight)
        gains = []
        for likelihood in self.bins:
            joint = likelihood * weight
            mean = np.maximum(joint.sum(axis=-1),np.finfo(float).tiny)
            log_ratio = np.log(np.maximum(likelihood,np.finfo(float).tiny))-np.log(mean[:,None])
            gains.append(np.sum(joint*log_ratio))
        return int(np.argmax(gains))
