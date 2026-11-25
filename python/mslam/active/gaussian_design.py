"""Two-slot model-discrimination design with shared Gaussian nuisance variables."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import softmax


@dataclass(frozen=True)
class GaussianAction:
    """Means (class by row) and common nuisance design (row by coordinate).

    The input rows already have unit conditional noise. The prior nuisance
    coordinates are independent standard normals common to all classes.
    """

    mean: np.ndarray
    design: np.ndarray

    @classmethod
    def from_rows(cls, mean, design, value=None):
        """Project onto the joint contrast and nuisance span.

        The omitted orthogonal component is common to all classes and
        independent of the nuisance. A lack-of-fit check still needs it.
        """
        contrast = mean - mean[0]
        left, singular, _ = np.linalg.svd(
            np.column_stack((contrast.T, design)), full_matrices=False
        )
        tolerance = np.finfo(float).eps * max(left.shape) * singular.max(initial=0.)
        basis = left[:, singular > tolerance]
        action = cls(contrast @ basis, basis.T @ design)
        return action, None if value is None else basis.T @ (value - mean[0])

    def condition(self):
        """Return common nuisance covariance and gain after this action."""
        precision = np.eye(self.design.shape[1]) + self.design.T @ self.design
        covariance = np.linalg.solve(precision, np.eye(len(precision)))
        return covariance, covariance @ self.design.T


class TwoSlotDesign:
    """Enumerate fixed designs and evaluate contingent choices by quadrature."""

    def __init__(self, actions, prior, normal, abstain=.25):
        self.actions = tuple(actions)
        self.prior = np.asarray(prior, dtype=float)
        self.samples = np.asarray(normal, dtype=float)
        if (len(self.actions) < 2 or self.prior.ndim != 1 or len(self.prior) < 2
                or not np.isfinite(self.prior).all() or np.any(self.prior <= 0.)
                or self.samples.ndim != 2 or not len(self.samples)
                or not np.isfinite(self.samples).all() or not 0. < abstain < 1.):
            raise ValueError("invalid two-slot predictive design")
        dimension = self.actions[0].design.shape[1]
        for action in self.actions:
            rows = len(action.design)
            if (action.design.shape != (rows, dimension)
                    or action.mean.shape != (len(self.prior), rows)
                    or rows > self.samples.shape[1]
                    or not np.isfinite(action.mean).all() or not np.isfinite(action.design).all()):
                raise ValueError("action and quadrature coordinates differ")
        self.prior = self.prior / self.prior.sum()
        self.abstain = abstain
        self.unit = np.eye(dimension)

    def _likelihood_ratios(self, mean, design, covariance):
        rows = design.shape[0]
        root = np.linalg.cholesky(np.eye(rows) + (design @ covariance) @ design.T)
        centers = solve_triangular(root, mean.T, lower=True).T
        points = (centers[:, None, :] + self.samples[None, :, :rows]).reshape(
            len(centers) * len(self.samples), rows
        )
        squared = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        # Samples are stratified across classes from the uniform mixture.
        return len(centers) * softmax(-.5 * squared, axis=-1)

    def _risk(self, ratio, weights):
        mass = weights[..., None, :] * ratio
        total = mass.sum(axis=-1)
        return np.minimum(total - mass.max(axis=-1), self.abstain * total).mean(axis=-1)

    def _second_ratio(self, action, first, covariance, gain):
        # The posterior nuisance mean due to the realized reading translates
        # every class equally. Only the class-dependent offset affects risk.
        mean = action.mean - (first.mean @ gain.T) @ action.design.T
        return self._likelihood_ratios(mean, action.design, covariance)

    def unconditional(self, allowed):
        ratios = [self._likelihood_ratios(a.mean, a.design, self.unit) for a in self.actions]
        fixed = np.full((len(self.actions), len(self.actions)), np.inf)
        adaptive = np.full(len(self.actions), np.inf)
        greedy = np.full(len(self.actions), np.inf)
        for i, seconds in allowed.items():
            first = self.actions[i]
            covariance, gain = first.condition()
            weighted = self.prior * ratios[i]
            costs = np.stack([
                self._risk(self._second_ratio(self.actions[j], first, covariance, gain), weighted)
                for j in seconds
            ])
            fixed[i, seconds] = costs.mean(axis=1)
            adaptive[i] = costs.min(axis=0).mean()
            greedy[i] = self._risk(ratios[i], self.prior)
        return fixed, adaptive, greedy

    def conditional(self, first, weights, available):
        if first is None:
            return np.array([
                self._risk(self._likelihood_ratios(a.mean, a.design, self.unit), weights)
                for a in (self.actions[j] for j in available)
            ])
        covariance, gain = first.condition()
        return np.array([
            self._risk(self._second_ratio(self.actions[j], first, covariance, gain), weights)
            for j in available
        ])
