"""Linearized visual and mechanical updates with persistent shared uncertainty."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass(frozen=True)
class JointState:
    """Persistent variables followed by the current frame's pose perturbation."""

    mean: np.ndarray
    covariance: np.ndarray

    def advance(self, pose_process):
        pose_process = np.asarray(pose_process, dtype=float)
        dimension = len(pose_process)
        if pose_process.shape != (dimension, dimension) or not 0 < dimension <= len(self.mean):
            raise ValueError("pose increment covariance has the wrong shape")
        predicted = self.covariance.copy()
        predicted[-dimension:, -dimension:] += pose_process
        return JointState(self.mean.copy(), predicted)

    def observe(self, design, value, deviation):
        return self.condition(design, value, deviation)[0]

    def condition(self, design, value, deviation):
        """Consume an independent raw factor once.

        Put shared errors in state columns. The row deviations are conditional
        on those columns and must exclude their marginal uncertainty.
        """
        rows = np.asarray(design, dtype=float)
        value = np.asarray(value, dtype=float)
        deviation = np.broadcast_to(np.asarray(deviation, dtype=float), value.shape)
        if (rows.shape != (len(value), len(self.mean)) or value.ndim != 1
                or np.any(deviation <= 0.) or not np.isfinite(deviation).all()):
            raise ValueError("invalid observation contract")
        root = np.linalg.cholesky(self.covariance)
        measurement = (rows / deviation[:, None]) @ root
        residual = (value - rows @ self.mean) / deviation
        precision = np.eye(len(self.mean)) + measurement.T @ measurement
        factor = cho_factor(precision)
        delta = cho_solve(factor, measurement.T @ residual)
        update = root @ delta
        covariance = root @ cho_solve(factor, root.T)
        state = JointState(self.mean + update, (covariance + covariance.T) / 2)
        innovation = residual - measurement @ delta
        log_likelihood = -.5 * (innovation @ innovation + delta @ delta
            + 2 * np.log(deviation).sum() + 2 * np.log(np.diag(factor[0])).sum()
            + len(value) * np.log(2 * np.pi))
        return state, float(log_likelihood)
