"""Audit mechanical model comparisons after lossy observation retention.

Means and observations use the same fixed whitening, reference, and row order.
A caller that changes this contract must recover the original measurements.
"""

from dataclasses import dataclass
from math import fsum

import numpy as np


@dataclass(frozen=True)
class LogOddsInterval:
    center: float
    radius: float

    def decision(self, threshold: float = 0.) -> int:
        """Return the certified side of the threshold, or zero for unresolved."""
        if self.center - self.radius > threshold:
            return 1
        if self.center + self.radius < threshold:
            return -1
        return 0


@dataclass(frozen=True)
class RevisionEvidence:
    """Nominal coordinates plus residual norm measurements in fixed row blocks."""

    contract: str
    coordinates: np.ndarray
    radii: np.ndarray

    @property
    def bytes(self):
        return self.coordinates.nbytes + self.radii.nbytes


class RevisionGeometry:
    """Immutable geometry shared by measurement packets with a matching contract."""

    def __init__(self, contract, basis, blocks=1):
        q = np.array(basis, dtype=float, copy=True)
        if q.ndim != 2 or not len(q) or not 1 <= blocks <= len(q):
            raise ValueError("expected a non-empty row domain and valid block count")
        if not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12, rtol=0.):
            raise ValueError("revision basis must be orthonormal")
        if not isinstance(contract, str) or not contract:
            raise ValueError("whitening, reference and row-order contract is required")
        q.setflags(write=False)
        self.contract = contract
        self.basis = q
        self.starts = np.arange(blocks) * len(q) // blocks

    def _check(self, vector):
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (len(self.basis),) or not np.isfinite(vector).all():
            raise ValueError("expected one finite vector in the declared row domain")
        return vector

    def _split(self, vector):
        coords = self.basis.T @ vector
        return coords, vector - self.basis @ coords

    def _radii(self, residual):
        return np.sqrt(np.add.reduceat(residual**2, self.starts))

    def retain(self, data):
        """Keep enough to evaluate absolute scores within the nominal span."""
        coords, residual = self._split(self._check(data))
        radii = self._radii(residual)
        coords.setflags(write=False)
        radii.setflags(write=False)
        return RevisionEvidence(self.contract, coords, radii)

    def comparison(self, a, b):
        """Prepare a repeated log likelihood ratio query, a versus b."""
        a, b = self._check(a), self._check(b)
        diff = a - b
        coords, residual = self._split(diff)
        return RevisionQuery(self.contract, coords, self._radii(residual),
                             -0.5 * float(diff @ (a + b)), diff)


@dataclass(frozen=True)
class RevisionQuery:
    contract: str
    coordinates: np.ndarray
    radii: np.ndarray
    offset: float
    difference: np.ndarray

    def interval(self, evidence):
        if evidence.contract != self.contract or self.radii.shape != evidence.radii.shape:
            raise ValueError("observations and model proposal use different contracts")
        return LogOddsInterval(float(self.coordinates @ evidence.coordinates) + self.offset,
                               float(self.radii @ evidence.radii))

    def full(self, data):
        data = np.asarray(data, dtype=float)
        if data.shape != self.difference.shape or not np.isfinite(data).all():
            raise ValueError("invalid archived observation")
        return float(self.difference @ data) + self.offset


def revise(queries, evidence, *, prior_log_odds=0., threshold=0., budget=0, load=None, order=None):
    """Read raw packets only when a decision is unresolved.

    The loader receives a packet index and may return None if its original
    data is unavailable. Every attempted read counts against the budget.
    For independent fixed-covariance packets, largest radius first minimizes
    the worst-case remaining width for every equal-cost read budget.
    """
    if len(queries) != len(evidence) or budget < 0 or (budget and load is None):
        raise ValueError("invalid packet counts, read budget or archive loader")
    intervals = [query.interval(packet) for query, packet in zip(queries, evidence)]
    combined = LogOddsInterval(prior_log_odds + fsum(x.center for x in intervals),
                               fsum(x.radius for x in intervals))
    attempts = []
    if order is None:
        order = sorted(range(len(intervals)), key=lambda i: intervals[i].radius, reverse=True)
    elif sorted(order) != list(range(len(intervals))):
        raise ValueError("archive order must enumerate each packet exactly once")
    for i in order[:budget]:
        if combined.decision(threshold) or combined.radius == 0.:
            break
        data = load(i)
        attempts.append((i, data is not None))
        if data is not None:
            intervals[i] = LogOddsInterval(queries[i].full(data), 0.)
            combined = LogOddsInterval(prior_log_odds + fsum(x.center for x in intervals),
                                       fsum(x.radius for x in intervals))
    return combined, attempts


class RevisionReplay:
    """Causal diagnostic of specified mean alternatives against a nominal response."""

    def __init__(self, alternatives, *, reads=0, archive=None):
        if alternatives < 1 or reads < 0 or (reads and archive is None):
            raise ValueError("an archive is needed for enabled rereads")
        self.queries = [[] for _ in range(alternatives)]
        self.evidence = []
        self.reads = reads
        self.archive = archive
        self.events = []
        if self.archive is not None:
            self.archive.mkdir()

    def admit(self, event, geometry, nominal, differences):
        """Use fixed visual whitening. The alternatives share its covariance."""
        if differences.shape != (len(geometry.raw), len(self.queries)):
            raise ValueError("model alternatives do not match the packet row domain")
        if self.events and event <= self.events[-1]:
            raise ValueError("revision evidence must arrive in strictly increasing order")
        layout = RevisionGeometry(f"visual-whitening/packet-{event}", geometry.nominal,
                                  blocks=min(8, len(geometry.raw)))
        coordinates = layout.retain(geometry.raw)
        comparisons = [layout.comparison(nominal + delta, nominal) for delta in differences.T]
        if self.archive is not None:
            np.save(self.archive / f"{event}.npy", geometry.raw, allow_pickle=False)
        for goal, comparison in zip(self.queries, comparisons):
            goal.append(comparison)
        self.events.append(event)
        self.evidence.append(coordinates)

    def diagnostic(self):
        def load(index):
            path = self.archive / f"{self.events[index]}.npy"
            return np.load(path, allow_pickle=False) if path.exists() else None

        alternatives = []
        for queries in self.queries:
            result, attempts = revise(queries, self.evidence, budget=self.reads,
                                      load=load if self.reads else None)
            alternatives.append(dict(lower=result.center-result.radius,
                                     upper=result.center+result.radius,
                                     decision=result.decision(),
                                     rereads=sum(ok for _,ok in attempts),
                                     attempted_rereads=len(attempts)))
        return dict(compact_bytes=sum(p.bytes for p in self.evidence),
                    packets=len(self.events), alternatives=alternatives)
