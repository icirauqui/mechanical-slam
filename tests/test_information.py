from dataclasses import replace

import numpy as np
import pytest

from mslam.active.belief import JointInverse, Observation
from mslam.coupled.inverse import Response
from mslam.information import preserve
from mslam.spatial import QuadraticChart, SpatialBackend


def example():
    rng = np.random.default_rng(8934)
    n = 28
    base = rng.normal(0, .002, (3, 2, n, 3))
    jac = rng.normal(0, .001, (3, 4, 2, n, 3))
    hess = rng.normal(0, .0004, (3, 4, 4, 2, n, 3))
    hess = (hess+hess.swapaxes(1, 2))/2
    response = Response(rng.normal(size=(n, 3)), None, base, jac, hess,
                        [.91, 1., 1.09], None, 0.)
    packet = Observation(1, np.eye(n), base[1, 1]+rng.normal(0, .001, (n, 3)),
                         rng.uniform(.0002, .0005, (n, 3)), 1.15,
                         rng.normal(0, .00012, (3*n, 5)))
    return rng, response, packet


def test_visual_projection_preserves_full_relative_likelihood():
    rng, model, packet = example()
    proposal = packet.displacement+rng.normal(0, .0002, packet.displacement.shape)
    changed = replace(packet, displacement=preserve(model, packet, proposal))
    assert np.linalg.norm(changed.displacement-packet.displacement)>1e-5
    fitter = JointInverse(model,force_sd=.035)
    deltas=[]
    for ref in range(3):
        before,j,h,_ = fitter.measurements(ref,packet)
        after,*_ = fitter.measurements(ref,changed)
        for theta in rng.uniform(-.8,.8,(6,4)):
            update = j@theta+.5*np.einsum("ijk,j,k->i",h,theta,theta)
            deltas.append(np.linalg.norm(after-update)**2-np.linalg.norm(before-update)**2)
    np.testing.assert_allclose(deltas,deltas[0],atol=8e-12,rtol=0.)


def test_paper4_chart_preserves_fields_anchors_and_covariance_rows():
    rng, model, packet = example()
    discrepancy = rng.normal(0, .0003, (*model.base.shape[1:], 2))
    chart = QuadraticChart(model,discrepancy)
    for ref in range(3):
        x=np.r_[rng.normal(0,.3,4),ref-1.]
        y,jac=chart.evaluate(x,True)
        rows=chart.rows(packet.action,packet.interpolation)
        np.testing.assert_allclose(rows@y[packet.action],
                                   model.field(ref,packet.action,x[:4]*.72).ravel(),atol=1e-16)
        directions=np.eye(len(x))*1e-5
        finite=(chart.evaluate(x+directions)-chart.evaluate(x-directions))/(2e-5)
        np.testing.assert_allclose(jac,np.moveaxis(finite,0,-1),atol=5e-11)
    goal, nuisance = chart.goal(1,np.eye(len(model.rest)))
    np.testing.assert_allclose(goal@chart.evaluate(x).ravel(),rows@y[1],atol=1e-16)
    np.testing.assert_allclose(nuisance, discrepancy[1].reshape(len(rows),2),atol=1e-16)


def test_paper4_adapter_recommendation_respects_metric_calibration():
    pytest.importorskip("sequential_mechanics")
    _,model,packet=example()
    backend=SpatialBackend(model,metric_calibrated=False)
    backend.update(packet)
    estimate,status=backend.assess(0,packet.interpolation[:3],[(1,packet.interpolation[:3])],
                                   variance=1.e-7,tolerance=.0002)
    assert status.recommendation=="calibration_required"
    assert status.action_gains.shape==(1,)
    assert np.isfinite(estimate.mean).all()


def test_ensemble_values_task_relevant_excitation_and_rejects_zero_sensitivity():
    from mslam.active.ensemble import forecast_gains

    rng, model, _ = example()
    basis = rng.normal(0,.002,(3,4,len(model.rest),3))
    model.jac[:,:,0] = basis
    model.jac[:,:,1] = 0.
    model.hess[:]=0.
    model.base[:]=0.
    probe=(np.eye(len(model.rest)),model.rest,np.eye(3))
    q=forecast_gains(model,None,rng.standard_normal((8,4)),[probe,probe],[0,1],
                     [0],np.ones(len(model.rest),dtype=bool),[np.ones(len(model.rest))]*2)
    assert 0.<q[0][0]<q[1]
    assert q[0][1]==0.


def test_exact_route_reaches_two_adjacent_stations_for_complementary_loads():
    from mslam.active.design import Candidate
    from mslam.active.route_design import fixed_one_transition

    first=np.diag([1.,0.,0.,0.,0.])
    second=np.diag([0.,1.,0.,0.,0.])
    neutral=np.zeros((5,5))
    candidates=[Candidate(i,j,matrix,np.ones(4)) for i,row in enumerate(
        [[first,neutral],[second,neutral],[neutral,neutral]]) for j,matrix in enumerate(row)]
    assert set(fixed_one_transition(candidates,np.diag([1.,1.,0.,0.,0.]),2))=={0,2}
