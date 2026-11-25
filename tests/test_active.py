from threading import Event

import numpy as np
import pytest

from mslam.active.belief import Marginal
from mslam.active.events import Updates
from mslam.active.routes import angular_distance, route_plan


def test_busy_mechanical_worker_preserves_all_accepted_packets():
    release = Event()
    fitted = []

    def fit(observations):
        if len(observations)==1:
            assert release.wait(3)
        fitted.append(observations)
        return sum(observations)

    with Updates(fit) as worker:
        worker.admit(3,4)
        worker.admit(5,8)
        assert worker.latest.observation == -1
        with pytest.raises(ValueError):
            worker.admit(5,99)
        release.set()
        last=worker.drain()
        assert last.observation == 5
        assert last.estimate == 12
    assert fitted == [(),(4,),(4,8)]


def test_marginal_whitening_matches_dense_pose_and_depth_covariance():
    random = np.random.default_rng(113)
    sigma = random.uniform(.1,.3,36)
    modes = random.normal(0,.2,(36,7))
    x = random.normal(size=(36,4))
    w = Marginal(sigma,modes)
    covariance = np.diag(sigma**2)+modes@modes.T
    result = w(x)
    np.testing.assert_allclose(result.T@result,x.T@np.linalg.solve(covariance,x),rtol=2e-13)
    np.testing.assert_allclose(w.logdet,np.linalg.slogdet(covariance)[1]-2*np.log(sigma).sum())


def test_route_keeps_requested_endpoint_count_with_cost_budget():
    views = np.repeat(np.arange(6),3)
    scales = np.linspace(1,2,len(views))
    design = scales[:,None,None]*np.eye(5)[None]
    route = route_plan(views,design,np.eye(5),np.eye(5),4,[17],None,120,
                       travel_price=.0001)
    assert len(route) == len(set(route)) == 4
    assert 17 not in route
    assert sum(angular_distance(views[a],views[b]) for a,b in zip(route,route[1:])) <= 120


def test_depth_aggregation_is_centered_and_rejects_occluding_edges():
    pytest.importorskip("cv2")
    from mslam.active.camera import local_depth

    y,x = np.mgrid[:30,:30]
    depth = .55+.0002*x-.00012*y
    uv = np.array([[10.13,12.56],[19.1,5.1]])
    value,ok = local_depth(depth,uv)
    np.testing.assert_allclose(value,.55+.0002*uv[:,0]-.00012*uv[:,1])
    assert ok.all()
    depth[:,:10] -= .1
    _,ok = local_depth(depth,uv)
    assert ok.tolist()==[False,True]


def test_predictive_modes_count_between_reference_variation_once():
    from types import SimpleNamespace
    from mslam.active.belief import predictive_modes

    class Model:
        def derivatives(self, ref, action, center):
            return np.eye(4)[:, None, :3]

        def field(self, ref, action, center):
            return center[None,:3]+np.array([[0.,0.,ref]])

    centers=np.array([[-.2,0.,0.,0.],[.2,0.,0.,0.]])
    weight=np.array([.5,.5])
    total=(centers.T*weight)@centers
    estimate=SimpleNamespace(reference=weight,centers=centers,mean=weight@centers,covariance=total)
    modes=predictive_modes(Model(),estimate,0,1.,np.ones((1,1)))
    np.testing.assert_allclose(modes[:,:4],0.)
    expected=np.array([.2,0.,.5])
    np.testing.assert_allclose(modes[:,4:6]@modes[:,4:6].T,np.outer(expected,expected))
