"""Audit mechanical model comparisons after lossy observation retention.

Means and observations use the same fixed whitening, reference, and row order.
A caller that changes this contract must recover the original measurements.
"""

from dataclasses import dataclass
from hashlib import sha256
from math import fsum, log1p

import numpy as np
from scipy.special import log_ndtr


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
    layout_id: str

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
        self.starts.setflags(write=False)
        signature = sha256(np.asarray(q.shape, dtype="<i8").tobytes())
        signature.update(np.asarray(q, dtype="<f8").tobytes())
        signature.update(np.asarray(self.starts, dtype="<i8").tobytes())
        self.layout_id = signature.hexdigest()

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
        """Keep coordinates and complement energy within the nominal span."""
        coords, residual = self._split(self._check(data))
        radii = self._radii(residual)
        coords.setflags(write=False)
        radii.setflags(write=False)
        return RevisionEvidence(self.contract, coords, radii, self.layout_id)

    def comparison(self, a, b):
        """Prepare a repeated log likelihood ratio query, a versus b."""
        a, b = self._check(a), self._check(b)
        diff = a - b
        coords, residual = self._split(diff)
        # With finite orthogonality error, the sum of the two split inner
        # products needs a Gram correction: c.T @ (2I - Q.T @ Q) @ p.
        corrected = coords - (self.basis.T @ (self.basis @ coords) - coords)
        return RevisionQuery(self.contract, corrected, self._radii(residual),
                             -0.5 * float(diff @ (a + b)), diff, self.layout_id)


@dataclass(frozen=True)
class RevisionQuery:
    contract: str
    coordinates: np.ndarray
    radii: np.ndarray
    offset: float
    difference: np.ndarray
    layout_id: str

    def interval(self, evidence):
        if evidence.contract != self.contract or evidence.layout_id != self.layout_id:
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
    return _selective(queries, evidence, lambda x: x, prior_log_odds, threshold, budget, load, order)


def revise_amplitude(queries, evidence, *, mean, sd, nonnegative=False, prior_log_odds=0.,
                     threshold=0., budget=0, load=None, order=None):
    """Integrate one Gaussian rival amplitude shared across all packets.

    Each query compares the baseline plus the unit-amplitude response with
    the baseline. Packet noise is independent conditional on the amplitude.
    The resulting alternative has a rank-one predictive covariance change
    coupling all packets. With nonnegative=True, truncate the prior at zero
    to exclude sign-reversed responses.
    """
    if not np.isfinite(mean) or not np.isfinite(sd) or sd < 0. or (nonnegative and sd == 0. and mean < 0.):
        raise ValueError("invalid Gaussian amplitude prior")
    information = fsum(float(query.difference @ query.difference) for query in queries)
    variance = sd**2
    scale = 1. + variance * information
    normalize = log_ndtr(mean/sd) if nonnegative and sd > 0. else 0.

    def marginal(fixed):
        # The fixed-amplitude unit query includes a -information/2 term.
        statistic = fixed.center + .5 * information
        low, high = statistic - fixed.radius, statistic + fixed.radius

        def evaluate(t):
            log_ratio = (mean*t - .5*mean**2*information - .5*log1p(variance*information)
                         + .5*(variance/scale)*(t-mean*information)**2)
            if nonnegative and sd > 0.:
                log_ratio += log_ndtr((mean+variance*t)/(sd*np.sqrt(scale)))-normalize
            return log_ratio

        minimum, maximum = sorted((evaluate(low), evaluate(high)))
        if variance and not nonnegative:
            vertex = -mean/variance
            if low < vertex < high:
                minimum = evaluate(vertex)
        return LogOddsInterval((minimum+maximum)/2., (maximum-minimum)/2.)

    return _selective(queries, evidence, marginal, prior_log_odds, threshold, budget, load, order)


def _selective(queries, evidence, transform, prior_log_odds, threshold, budget, load, order):
    if (len(queries) != len(evidence) or budget < 0 or (budget and load is None)
            or not np.isfinite(prior_log_odds) or not np.isfinite(threshold)):
        raise ValueError("invalid packet counts, read budget or archive loader")
    intervals = [query.interval(packet) for query, packet in zip(queries, evidence)]

    def combine():
        result = transform(LogOddsInterval(fsum(x.center for x in intervals),
                                           fsum(x.radius for x in intervals)))
        return LogOddsInterval(prior_log_odds + result.center, result.radius)

    combined = combine()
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
            combined = combine()
    return combined, attempts


class RevisionReplay:
    """Causal diagnostic of specified mean alternatives against a nominal response."""

    def __init__(self, alternatives, *, reads=0, archive=None, amplitude_sd=None,
                 amplitude_nonnegative=False):
        if alternatives < 1 or reads < 0 or (reads and archive is None):
            raise ValueError("an archive is needed for enabled rereads")
        if amplitude_sd is not None and (not np.isfinite(amplitude_sd) or amplitude_sd < 0.):
            raise ValueError("invalid rival amplitude deviation")
        self.queries = [[] for _ in range(alternatives)]
        self.evidence = []
        self.reads = reads
        self.archive = archive
        self.amplitude_sd = amplitude_sd
        self.amplitude_nonnegative = amplitude_nonnegative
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
            options = dict(budget=self.reads, load=load if self.reads else None)
            if self.amplitude_sd is None:
                result, attempts = revise(queries, self.evidence, **options)
            else:
                result, attempts = revise_amplitude(queries, self.evidence, mean=1.,
                                                    sd=self.amplitude_sd,
                                                    nonnegative=self.amplitude_nonnegative, **options)
            alternatives.append(dict(lower=result.center-result.radius,
                                     upper=result.center+result.radius,
                                     decision=result.decision(),
                                     rereads=sum(ok for _,ok in attempts),
                                     attempted_rereads=len(attempts)))
        return dict(compact_bytes=sum(p.bytes for p in self.evidence),
                    packets=len(self.events), alternatives=alternatives,
                    shared_rival_amplitude_sd=self.amplitude_sd,
                    rival_amplitude_nonnegative=self.amplitude_nonnegative)
