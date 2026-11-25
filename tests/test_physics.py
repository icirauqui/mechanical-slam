import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import softmax

from mslam.paper3 import Catalogue
from mslam.physics import Observation, Posterior, VISIBLE_NODES, rigid_fit
from mslam.stream import Session
from concurrent.futures import ThreadPoolExecutor


@pytest.fixture
def catalogue():
    rng = np.random.default_rng(85)
    vertices = rng.uniform(size=(144, 3)) * .2
    edges = np.array([[i, (i + 1) % 144, (i + 2) % 144] for i in range(144)])
    anchor = rng.normal(scale=.0003, size=(2, 144, 3, 11))
    basis = rng.normal(scale=.00010, size=(2, 8, 144, 3, 11))
    coef = np.zeros((2, 3, 8))
    coef[:, 1, 0], coef[:, 2, 1] = -.6, .8
    return Catalogue(vertices, edges, anchor, basis, coef, np.array([1., .55, 1.7]),
                     np.array([-1, 0, 1]), np.log([1/3] * 3), np.array([1., .88]), 0.)


def test_metric_rest_registration():
    a = np.random.default_rng(12).uniform(size=(9, 3))
    rotation = Rotation.from_rotvec([.14, -.30, .08]).as_matrix()
    offset = np.array([.22, -.15, .35])
    b = a @ rotation.T + offset
    fit = rigid_fit(a, b)
    np.testing.assert_allclose(fit.rotation, rotation, atol=1e-12)
    np.testing.assert_allclose(fit.offset, offset, atol=1e-12)
    np.testing.assert_allclose(fit.to_material_vectors(b - offset), a, atol=1e-12)
    assert fit.rms_m < 1e-12
    with pytest.raises(ValueError, match="ill-conditioned"):
        rigid_fit(np.ones((9, 3)), b)


def test_joint_likelihood_and_moments(catalogue):
    event = np.array([.0003, .0004, .0005])
    rest = np.array([.0002, .00013, .00031])
    p = Posterior(catalogue, event, rest)
    raw = np.zeros((2, 3))
    for trial, load, ids in ((1, 0, np.array([0, 1, 2, 3, 4])),
                             (2, 2, np.array([3, 4, 5, 6, 7]))):
        force = 2. + trial
        y = catalogue.candidates(load, VISIBLE_NODES[ids])[1, 2] * force
        p.update(Observation(trial, load, force, ids, y))
    for m in range(9):
        ys = []
        for obs in p.observations:
            if m in obs.ids:
                v = int(np.where(obs.ids == m)[0][0])
                expect = catalogue.candidates(obs.load_id, [VISIBLE_NODES[m]])[:, :, 0]
                ys.append(obs.newtons * expect - obs.displacement_m[v])
        if ys:
            d = np.stack(ys, axis=-1)
            for axis in range(3):
                covariance = np.eye(len(ys)) * event[axis] ** 2 + rest[axis] ** 2
                raw += np.einsum("...i,ij,...j->...", d[:, :, axis],
                                 np.linalg.inv(covariance), d[:, :, axis])
    weights = softmax(catalogue.logprior - .5 * raw)
    np.testing.assert_allclose(p.weights(), weights, atol=1e-13)
    field = 3. * catalogue.candidates(8, np.arange(144))
    mean = np.einsum("rs,rsnc->nc", weights, field)
    sd = np.sqrt(np.einsum("rs,rsnc->nc", weights, (field - mean) ** 2))
    pred, spread = p.forecast(8, 3.)
    np.testing.assert_allclose(pred, mean, atol=1e-13)
    np.testing.assert_allclose(spread, sd, atol=1e-13)
    with pytest.raises(ValueError, match="invalid or repeated"):
        p.update(p.observations[0])


def test_future_frame_cannot_update_sealed_prediction(catalogue):
    rest = catalogue.coordinates[VISIBLE_NODES]

    def frame(points):
        return dict(valid=1, markers=[dict(id=i, xyz=p) for i, p in enumerate(points)])

    def load(index, phase, newtons, **extra):
        return dict(frame=index, phase=phase, load_id=8 if phase == "query" else 0,
                    newtons=newtons, end=False, admit=False) | extra

    with ThreadPoolExecutor(max_workers=1) as pool:
        sessions = [Session(catalogue, "mixture", pool) for _ in range(2)]
        for s in sessions:
            for i in range(5):
                s.step(frame(rest), load(i, "rest", 0., end=i == 4))
            field = catalogue.candidates(0, VISIBLE_NODES)[0, 1]
            for i in range(5, 9):
                s.step(frame(rest + field), load(i, "excitation", 1., admit=True, end=i == 8))
            s.future.result()
        sessions[0].step(frame(rest), load(9, "query", 2.))
        sessions[1].step(frame(rest + .1), load(9, "query", 2.))
        a, b = [s.query for s in sessions]
        assert a["status"] == b["status"] == "conditional_forecast"
        np.testing.assert_array_equal(a["displacement"], b["displacement"])

    with ThreadPoolExecutor(max_workers=1) as pool:
        s = Session(catalogue, "mixture", pool)
        for i in range(5):
            s.step(frame(rest), load(i, "rest", 0., end=i == 4))
        s.step(frame(rest), load(5, "query", None))
        assert s.query["status"] == "uncalibrated_load"
        assert s.query["displacement"] is None


def test_replaceable_backend_commits_without_mutating_prior(catalogue):
    class Backend:
        def __init__(self, observations=()):
            self.observations = observations
            self.best_rms = None if not observations else 0.25

        def fork(self):
            return Backend(self.observations)

        def update(self, observation):
            self.observations += (observation,)
            self.best_rms = 0.25
            return self.diagnostics()

        def forecast(self, load, newtons):
            return np.full((144, 3), newtons / 1000), np.zeros((144, 3))

        def diagnostics(self):
            return {"updates": len(self.observations), "best_rms_sigma": self.best_rms}

    initiated = Backend()
    rest = catalogue.coordinates[VISIBLE_NODES]
    frame = dict(valid=1, markers=[dict(id=i, xyz=p) for i, p in enumerate(rest)])
    with ThreadPoolExecutor(max_workers=1) as pool:
        session = Session(catalogue, "mixture", pool, backend=initiated)
        for i in range(4):
            session.step(frame, dict(frame=i, phase="rest", load_id=0, newtons=0.,
                                     end=i == 3, admit=False))
        for i in range(4, 7):
            session.step(frame, dict(frame=i, phase="excitation", load_id=0, newtons=1.,
                                     end=i == 6, admit=True))
        session.future.result()
        session.step(frame, dict(frame=7, phase="query", load_id=7, newtons=2.,
                                 end=False, admit=False))
        assert not initiated.observations
        assert session.query["model_updates"] == 1
        np.testing.assert_allclose(session.query["displacement"], .002)
