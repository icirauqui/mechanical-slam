"""Observability-aware mechanical updates in a registered material frame."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from typing import Protocol, Self, Sequence

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import softmax

VISIBLE_NODES = np.array([i * 16 + j for i in (2, 4, 6) for j in (0, 2, 14)])
SURFACE_NODES = np.arange(144)


@dataclass(frozen=True)
class Fit:
    rotation: np.ndarray
    offset: np.ndarray
    rms_m: float

    def to_world(self, points):
        return points @ self.rotation.T + self.offset

    def to_material_vectors(self, vectors):
        return vectors @ self.rotation


def rigid_fit(source, target):
    """Proper metric alignment of surveyed rest material sites to observed sites."""
    if len(source) < 4 or source.shape != target.shape:
        raise ValueError("rest registration needs at least four corresponding positions")
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, singular, vh = np.linalg.svd((source - a).T @ (target - b))
    if singular[1] < 1e-7:
        raise ValueError("ill-conditioned rest registration")
    handedness = np.sign(np.linalg.det(vh.T @ u.T))
    rotation = vh.T @ np.diag([1., 1., handedness]) @ u.T
    offset = b - a @ rotation.T
    error = source @ rotation.T + offset - target
    return Fit(rotation, offset, float(np.sqrt(np.mean(np.sum(error ** 2, axis=-1)))))


@dataclass(frozen=True)
class Observation:
    event: int
    load_id: int
    newtons: float
    ids: np.ndarray
    displacement_m: np.ndarray


class MechanicalBackend(Protocol):
    @property
    def observations(self) -> Sequence[Observation]: ...

    @property
    def best_rms(self) -> float | None: ...

    def fork(self) -> Self: ...
    def update(self, observation: Observation) -> dict: ...
    def forecast(self, load_id: int, newtons: float) -> tuple[np.ndarray, np.ndarray]: ...
    def diagnostics(self) -> dict: ...


class Posterior:
    """Joint likelihood with a shared per-site rest error across load events."""

    def __init__(self, catalogue, event_sigma_m, rest_sigma_m, *, independent=False):
        self.catalogue = catalogue
        self.event_variance = np.asarray(event_sigma_m, dtype=float) ** 2
        self.rest_variance = np.asarray(rest_sigma_m, dtype=float) ** 2
        self.independent = independent
        self.observations = []
        self.predictions = []
        self.logits = np.tile(catalogue.logprior, (len(catalogue.factors), 1))
        self.best_rms = None
        self._visible = [catalogue.candidates(i, VISIBLE_NODES) for i in range(11)]

    def fork(self):
        """Share immutable response caches and isolate the pending transaction."""
        snapshot = copy(self)
        snapshot.observations = self.observations.copy()
        snapshot.predictions = self.predictions.copy()
        return snapshot

    def weights(self):
        return softmax(self.logits)

    def update(self, observation):
        ids = np.asarray(observation.ids, dtype=int)
        displacement = np.asarray(observation.displacement_m, dtype=float)
        if (observation.event in {o.event for o in self.observations}
                or not 0 <= observation.load_id < 7
                or not np.isfinite(observation.newtons) or observation.newtons <= 0
                or len(ids) < 4 or len(np.unique(ids)) != len(ids)
                or np.any((ids < 0) | (ids >= len(VISIBLE_NODES)))
                or displacement.shape != (len(ids), 3) or not np.isfinite(displacement).all()):
            raise ValueError("invalid or repeated calibrated load observation")
        self.observations.append(observation)
        self.predictions.append(self._visible[observation.load_id][:, :, ids] * observation.newtons)

        sum_squares = np.zeros_like(self.logits)
        count = 0
        # Different visible subsets are supported, without imputing hidden observations.
        by_id = defaultdict(list)
        for measured, expected in zip(self.observations, self.predictions, strict=True):
            for i, marker in enumerate(measured.ids):
                by_id[marker].append(expected[:, :, i] - measured.displacement_m[i])
        group = defaultdict(list)
        for residuals in by_id.values():
            group[len(residuals)].append(residuals)
        for length, residuals in group.items():
            stacked = np.moveaxis(np.asarray(residuals), (0, 1), (-2, -1))
            # axes = reference, candidate, component, marker, repeated observations
            for axis in range(3):
                covariance = np.eye(length) * self.event_variance[axis]
                if self.independent:
                    covariance += np.eye(length) * self.rest_variance[axis]
                else:
                    covariance += self.rest_variance[axis]
                L = cholesky(covariance, lower=True)
                flat = stacked[:, :, axis].reshape(-1, length)
                w = solve_triangular(L, flat.T, lower=True)
                sum_squares += np.sum(w.T.reshape(*self.logits.shape, -1) ** 2, axis=-1)
            count += 3 * length * len(residuals)
        self.best_rms = float(np.sqrt(np.min(sum_squares) / count))
        self.logits = self.catalogue.logprior - .5 * sum_squares
        return self.diagnostics()

    def diagnostics(self):
        cat = self.catalogue
        p = self.weights()
        pm = p.sum(axis=0)
        order = np.argsort(cat.ratios)
        q = cat.ratios[order][np.minimum(np.searchsorted(np.cumsum(pm[order]), [.025, .5, .975]),
                                        len(order) - 1)]
        patch = [float(pm[cat.sites == i].sum()) for i in range(-1, 8)]
        informative = bool(len(cat.ratios) > 1 and len(self.observations) >= 2
                           and self.best_rms <= 3 and q[2] / q[0] <= 1.5)
        return dict(updates=len(self.observations), best_rms_sigma=self.best_rms,
                    modulus_ratio=float(q[1]), ratio_interval=[float(q[0]), float(q[2])],
                    informative=informative, patch_probability=patch,
                    thickness_probability=p.sum(axis=1).tolist())

    def forecast(self, load_id, newtons):
        if not 0 <= load_id < 11 or not np.isfinite(newtons) or newtons < 0:
            raise ValueError("forecast needs a valid calibrated load")
        cat = self.catalogue
        weights = self.weights()
        # Propagate first and second moments through the prepared response basis.
        # Each hypothesis uses at most one patch coefficient.
        coeff = cat.coefficients
        hypothesis_mean = np.einsum("rs,rsi->ri", weights, coeff)
        hypothesis_second = np.einsum("rs,rsi->ri", weights, coeff ** 2)
        anchors = cat.anchor[..., load_id]
        basis = cat.basis[..., load_id]
        ref_mass = weights.sum(axis=1)[:, None, None]
        shift = np.einsum("ri,rinc->rnc", hypothesis_mean, basis)
        mean = np.sum(ref_mass * anchors + shift, axis=0)
        second = np.sum(ref_mass * anchors ** 2 + 2 * anchors * shift +
                        np.einsum("ri,rinc->rnc", hypothesis_second, basis ** 2), axis=0)
        return newtons * mean, newtons * np.sqrt(np.maximum(0., second - mean ** 2))


class GeometricMap:
    """Sparse measured points and harmonic extension on the same surface topology."""

    def __init__(self, faces):
        adjacency = np.zeros((len(SURFACE_NODES), len(SURFACE_NODES)))
        for face in faces:
            for a, b in zip(face, np.roll(face, -1), strict=True):
                adjacency[a, b] = adjacency[b, a] = 1.
        self.laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        self.support = np.r_[np.arange(16), np.arange(128, 144)]
        self.cache = {}

    def extend(self, ids, displacement):
        known = np.r_[self.support, VISIBLE_NODES[ids]]
        if not len(ids):
            return None
        key = tuple(ids)
        if key not in self.cache:
            unknown = np.setdiff1d(SURFACE_NODES, known)
            transform = np.linalg.solve(self.laplacian[np.ix_(unknown, unknown)],
                                        -self.laplacian[np.ix_(unknown, known)])
            self.cache[key] = unknown, transform[:, len(self.support):]
        unknown, transform = self.cache[key]
        field = np.zeros((len(SURFACE_NODES), 3))
        field[VISIBLE_NODES[ids]] = displacement
        field[unknown] = transform @ displacement
        return field
