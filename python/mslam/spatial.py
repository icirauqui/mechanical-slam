"""Map metric visual packets into the pinned SpatialInference contract."""

import numpy as np

from mslam.active.belief import Marginal

PAPER4_REVISION = "9d0f3cc73dff000fdc0efbf485818316ca45c9a3"


class QuadraticChart:
    """Load-specific orthonormal readouts of the three surveyed response families."""

    def __init__(self, response, discrepancy=None):
        self.response = response
        self.prior = np.diag([.72]*4+[1.])
        base = np.moveaxis(response.base, 1, 0).reshape(response.base.shape[1], 3, -1)
        jac = np.moveaxis(response.jac, 2, 0).reshape(len(base), 3, 4, -1)
        hess = np.moveaxis(response.hess, 3, 0).reshape(len(base), 3, 4, 4, -1)
        i, j = np.triu_indices(4)
        terms = np.concatenate((base[:, :, None, :], jac, hess[:, :, i, j]), axis=2)
        nload, _, _, nrows = terms.shape
        modes = (np.empty((nload, nrows, 0)) if discrepancy is None
                 else np.asarray(discrepancy).reshape(nload, nrows, -1))
        all_columns = np.concatenate((terms.reshape(nload, -1, nrows).transpose(0, 2, 1), modes), axis=2)
        width = min(all_columns.shape[1:])
        scale = np.maximum(np.linalg.norm(all_columns, axis=1, keepdims=True), np.finfo(float).tiny)
        self.basis = np.linalg.svd(all_columns/scale, full_matrices=False)[0]
        self.coefficients = (nload, width)
        self.readout = np.eye(width)
        self.base = np.einsum("lrc,lrq->lcq", base.transpose(0, 2, 1), self.basis).transpose(1, 0, 2)
        self.jac = np.einsum("lrin,lnq->rliq", jac, self.basis)
        self.hess = np.einsum("lrijn,lnq->rlijq", hess, self.basis)
        self.discrepancy = np.einsum("lrq,lrb->lqb", self.basis, modes)

    def evaluate(self, parameters, derivative=False):
        inputs = np.asarray(parameters, dtype=float)
        x = np.atleast_2d(inputs) @ self.prior
        modulus = x[:, :4]
        # A smooth survey-scale interpolation that reaches the two tabulated
        # neighboring sections at t=±1 and saturates outside the wider envelope.
        limit = 1.5
        slope = np.arctanh(1./limit)
        raw = np.tanh(slope*x[:, 4])
        t = limit*raw
        weight = np.column_stack(((t*t-t)/2., 1.-t*t, (t*t+t)/2.))
        expected = (self.base[None] + np.einsum("mi,rliq->mrlq", modulus, self.jac)
                    + .5*np.einsum("mi,mj,rlijq->mrlq", modulus, modulus, self.hess))
        value = np.einsum("mr,mrlq->mlq", weight, expected)
        if not derivative:
            return value[0] if inputs.ndim == 1 else value
        edge = np.column_stack((t-.5, -2.*t, t+.5))*(limit*slope*(1.-raw*raw))[:, None]
        dthickness = np.einsum("mr,mrlq->mlq", edge, expected)
        grad = self.jac[None]+np.einsum("mj,rlijq->mrliq", modulus, self.hess)
        dx = np.einsum("mr,mrliq->mlqi",weight,grad)
        jacobian = np.concatenate((dx, dthickness[..., None]),axis=-1) @ self.prior
        return (value[0], jacobian[0]) if inputs.ndim == 1 else (value, jacobian)

    def linearize(self, parameters):
        value, jacobian = self.evaluate(parameters, derivative=True)
        return value, lambda cotangent: np.einsum("...lqi,...lq->...i",jacobian,cotangent)

    def rows(self, load, interpolation):
        readout = self.basis[load].reshape(len(self.response.rest), 3, -1)
        return np.einsum("pn,ncq->pcq", interpolation, readout).reshape(3*len(interpolation), -1)

    def goal(self, load, interpolation):
        rows = self.rows(load, interpolation)
        goal = np.zeros((len(rows), *self.coefficients))
        goal[:, load, :] = rows
        return goal.reshape(len(rows), -1), rows @ self.discrepancy[load]


class SpatialBackend:
    """Optional Paper 4 engine for visual observations in a calibrated world frame."""

    def __init__(self, response, discrepancy=None, *, metric_calibrated, force_sd=.035):
        from sequential_mechanics.fields.api import SpatialInference

        self.chart = QuadraticChart(response, discrepancy)
        self.engine = SpatialInference(self.chart, discrepancy=self.chart.discrepancy)
        self.metric_calibrated = bool(metric_calibrated)
        self.force_sd = force_sd

    def update(self, packet):
        load, scale = packet.action, packet.force_scale
        op, y = packet.interpolation, packet.displacement
        base = op @ self.chart.response.base[1, load]
        shared = getattr(packet, "nuisance", None)
        if shared is None:
            shared = np.tile(np.eye(3), (len(op), 1))*.00012
        visual = Marginal(np.broadcast_to(packet.sd_m, y.shape),
                          np.c_[shared, base.ravel()*(self.force_sd*scale)])
        rows = visual(self.chart.rows(load, op))
        self.engine.update(load, rows, visual(y).ravel(), 1., scale)

    def assess(self, load, interpolation, candidates, *, variance, tolerance, power=7):
        goal, nuisance = self.chart.goal(load, interpolation)
        actions = [(action, self.chart.rows(action, op)) for action, op in candidates]
        return self.engine.assess(goal, actions, variance=variance,tolerance=tolerance,
                                  metric_calibrated=self.metric_calibrated,
                                  target_nuisance=nuisance, power=power)
