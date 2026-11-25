"""Mechanical observation compression with diagnostics from the raw complement."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.stats import chi2

from mslam.active.belief import JointInverse, Marginal
from mslam.information import packet_geometry


def range_basis(columns):
    """Use unit-column scaling for rank, independent of physical coefficient units."""
    columns = np.asarray(columns, dtype=float)
    lengths = np.linalg.norm(columns, axis=0)
    normal = columns[:, lengths > 0]/lengths[lengths > 0]
    u, s, _ = np.linalg.svd(normal, full_matrices=False)
    if not len(s):
        return u, s
    rank = np.count_nonzero(s > s[0]*max(normal.shape)*np.finfo(float).eps)
    return u[:, :rank], s


def unwhiten(metric, vector):
    weight = metric.shrink/(1.-metric.shrink)
    return metric.sd*(vector+metric.basis@(weight*(metric.basis.T@vector)))


def model_columns(b, jacobian, hessian, order):
    count = b.shape[0]
    nominal = b.reshape(count, -1).T
    slopes = jacobian.reshape(count, -1, 4).transpose(1, 0, 2).reshape(len(nominal), -1)
    if order == 1:
        return np.column_stack((nominal, slopes))
    i, j = np.triu_indices(4)
    curves = hessian[...,i,j].reshape(count,-1,len(i)).transpose(1,0,2)
    return np.column_stack((nominal, slopes, curves.reshape(len(nominal), -1)))


def alternative_basis(q, columns):
    """Residual directions of a declared competitor after nominal prediction."""
    u, s, _ = np.linalg.svd(columns-q@(q.T@columns),full_matrices=False)
    good=s>max(np.linalg.norm(columns),1e-20)*max(columns.shape)*np.finfo(float).eps
    return u[:, good]


@dataclass(frozen=True)
class Reduction:
    """One packet's sufficient statistic and ancillary raw lack-of-fit energy."""
    basis: np.ndarray
    singular: np.ndarray
    scores: np.ndarray
    complement_sq: float
    ambient: int
    base: np.ndarray
    jacobian: np.ndarray
    hessian: np.ndarray
    visual_logdet: float

    def terms(self, reference, force_sd):
        nominal = self.base[reference]
        if not len(nominal):
            return (self.scores,self.jacobian[reference],self.hessian[reference],
                    self.visual_logdet+self.complement_sq)
        force = force_sd*nominal
        covariance = Marginal(np.ones(len(force)),force[:, None])
        y = covariance(self.scores-nominal)
        jac = covariance(self.jacobian[reference])
        hess = covariance(self.hessian[reference])
        # The outer fitter sums squared residuals plus the constant logdet term.
        # Put back the ancillary squared norm, without expanding any solver rows.
        return y, jac, hess, self.visual_logdet+covariance.logdet+self.complement_sq

    def residual(self, reference, theta, force_sd):
        y,j,h,_ = self.terms(reference,force_sd)
        r = j@theta+.5*np.einsum("kij,i,j->k",h,theta,theta)-y
        return float(r@r)+self.complement_sq


class ObservationGeometry:
    """Split raw evidence, geometry proposals and declared discrepancy signatures."""

    def __init__(self, model, packet, *, order=2, rival=None):
        self.metric,b,j,h=packet_geometry(model,packet)
        self.shape=packet.displacement.shape
        self.references=len(b)
        self.raw=self.metric(packet.displacement).ravel()
        self.base=self.metric(np.moveaxis(b,0,-1).reshape(len(self.raw),-1))
        self.jacobian=self.metric(np.moveaxis(j,0,-1).reshape(len(self.raw),-1))
        self.hessian=self.metric(np.moveaxis(h,0,-1).reshape(len(self.raw),-1))
        if order==1:
            self.hessian=np.zeros_like(self.hessian)
        self.nominal,self.singular = range_basis(self.metric(model_columns(b,j,h,order)))
        self.complement=self.raw-self.nominal@(self.nominal.T@self.raw)
        self.rival=(np.empty((len(self.raw),0)) if rival is None else
                    alternative_basis(self.nominal,self.metric(np.asarray(rival).reshape(len(self.raw),-1))))

    def reduction(self, measurement=None, *, q=None):
        data=self.raw if measurement is None else self.metric(measurement).ravel()
        q=self.nominal if q is None else q
        coordinates=q.T@data
        residual=data-q@coordinates
        return Reduction(q,self.singular,coordinates,float(residual@residual),len(data),
                         (q.T@self.base).T,(q.T@self.jacobian).reshape(q.shape[1],4,self.references).transpose(2,0,1),
                         (q.T@self.hessian).reshape(q.shape[1],4,4,self.references).transpose(3,0,1,2),
                         self.metric.logdet)

    def projected(self):
        return unwhiten(self.metric,self.nominal@(self.nominal.T@self.raw)).reshape(self.shape)

    def protected(self, proposal, *, include_rivals=False):
        delta=self.metric(np.asarray(proposal)).ravel()-self.raw
        q=self.nominal
        delta=delta-q@(q.T@delta)
        if include_rivals:
            delta=delta-self.rival@(self.rival.T@delta)
        return unwhiten(self.metric,self.raw+delta).reshape(self.shape)

    def diagnostic(self, measurement=None):
        data=self.raw if measurement is None else self.metric(measurement).ravel()
        residual=data-self.nominal@(self.nominal.T@data)
        energy=float(residual@residual)
        signature=self.rival.T@residual
        return dict(residual_sq=energy, residual_df=len(data)-self.nominal.shape[1],
                    rival_sq=float(signature@signature), rival_df=len(signature),
                    signed_rival=signature.tolist())


class CompressedInverse(JointInverse):
    """Use the same nonlinear fit and thickness prior with precomputed packet statistics."""

    def measurements(self, reference, packet):
        return packet.terms(reference,self.force_sd)

    def fit(self, packets):
        start=perf_counter()
        result=super().fit(packets)
        if not packets:
            return result
        chosen=int(np.argmax(result.reference))
        discrepancy=sum(p.residual(chosen,result.centers[chosen],self.force_sd) for p in packets)
        return replace(result,residual=np.sqrt(discrepancy/sum(p.ambient for p in packets)),
                       ms=(perf_counter()-start)*1000.)


def lack_of_fit(residual_sq, residual_df):
    """Model-conditional Gaussian reference, before any empirical calibration."""
    if residual_df<=0:
        return None
    return float(chi2.sf(residual_sq,residual_df))


def likelihood_ratio_bound(metric, correction, alternatives):
    """Bound distortion for mean alternatives with fixed Gaussian covariance.

    The maximal change in their pairwise log likelihoods is the range of
    their inner products with an applied correction, both whitened. This
    is exact for the finite supplied bank and makes no out-of-family claim.
    """
    means=metric(np.asarray(alternatives).reshape(len(metric.sd),-1))
    e=metric(np.asarray(correction)).ravel()
    return float(np.ptp(means.T@e))
