import numpy as np
from scipy.stats import multivariate_normal, norm, qmc

from mslam.active.gaussian_design import GaussianAction, TwoSlotDesign
from mslam.active.epistemic import LinearObservation, MechanicalBelief


def test_shared_nuisance_and_exact_compact_update():
    mean = np.array([[0., 0., 1.], [1., 2., 1.]])
    design = np.array([[.5], [1.], [0.]])
    measurement = np.array([1.2, .3, 8.])
    compact, reading = GaussianAction.from_rows(mean, design, measurement)
    assert compact.mean.shape == (2, 1)
    prob = np.array([.7, .3])
    update = MechanicalBelief(prob, 1)
    update.update(LinearObservation(compact.mean, np.broadcast_to(compact.design, (2, 1, 1))),
                  reading)
    exact = prob * np.array([
        multivariate_normal.pdf(measurement, m, np.eye(3) + design @ design.T) for m in mean
    ])
    np.testing.assert_allclose(update.probability, exact / exact.sum())


def test_planning_risk_recovers_no_information_and_linear_confounding():
    actions = [
        GaussianAction(np.array([[0.], [2.]]), np.array([[2.]])),
        GaussianAction(np.array([[0.], [2.]]), np.array([[-2.]])),
        GaussianAction(np.zeros((2, 1)), np.zeros((1, 1))),
    ]
    samples = norm.ppf(qmc.Sobol(1, scramble=True, seed=123).random_base2(10))
    design = TwoSlotDesign(actions, [.5, .5], samples)
    fixed, adaptive, greedy = design.unconditional({0: [1, 2], 1: [0, 2], 2: [0, 1]})
    assert greedy[2] == .25
    assert fixed[0, 1] < fixed[0, 2]
    assert np.isclose(fixed[0, 1], fixed[1, 0], atol=2e-3)
    assert adaptive.min() <= fixed.min()
