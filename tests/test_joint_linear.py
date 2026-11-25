import numpy as np

from mslam.coupled.linear import JointState


def test_filter_matches_batch_elimination_with_shared_reference():
    # Static material/reference, followed by a pose random walk.
    rng = np.random.default_rng(603)
    initial = JointState(np.zeros(3), np.diag([1., 2., 1.]))
    online = initial
    precision = np.zeros((5, 5))
    information = np.zeros(5)
    precision[:3, :3] += np.diag([1., .5, 1.])
    for frame in range(3):
        state_indices = [0, 1, frame + 2]
        if frame:
            online = online.advance([[.21]])
            transition = np.eye(5)[frame + 2] - np.eye(5)[frame + 1]
            precision += np.outer(transition, transition) / .21
        rows = rng.normal(size=(5, 3))
        values = rng.normal(size=5)
        noise = rng.uniform(.1, .5, size=5)
        online = online.observe(rows, values, noise)
        w = rows / noise[:, None]
        precision[np.ix_(state_indices, state_indices)] += w.T @ w
        information[state_indices] += w.T @ (values / noise)
    exact = np.linalg.inv(precision)
    assert np.allclose(online.mean, (exact @ information)[state_indices])
    assert np.allclose(online.covariance, exact[np.ix_(state_indices, state_indices)])


def test_innovation_evidence_matches_dense_reference():
    from scipy.stats import multivariate_normal

    state=JointState(np.array([.5,1.]),np.array([[.8,.12],[.12,.1]]))
    factor=np.array([[1.,2.],[0.,1.],[3.,0.]])
    measurement=np.array([2.,1.,2.])
    sigma=np.array([.7,.2,.6])
    _, score=state.condition(factor,measurement,sigma)
    exact=multivariate_normal.logpdf(measurement,mean=factor @ state.mean,
        cov=np.diag(sigma**2) + factor @ state.covariance @ factor.T)
    assert np.isclose(score,exact)
