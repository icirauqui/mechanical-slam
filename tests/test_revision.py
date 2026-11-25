import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, truncnorm

from mslam.revision import RevisionGeometry, revise, revise_amplitude


def test_certificate_tight_and_exact_nominal():
    geometry = RevisionGeometry("metric-v1", [[1.], [0.], [0.]])
    query = geometry.comparison([2., 4., 3.], [1., 0., 0.])
    raw = np.array([2., 4., 3.])
    e = geometry.retain(raw)
    result = query.interval(e)
    assert query.full(raw) == result.center + result.radius
    raw[1:] *= -1
    assert query.full(raw) == result.center - result.radius
    nominal = geometry.comparison([3., 0., 0.], [1., 0., 0.])
    assert nominal.interval(e).radius == 0
    assert nominal.interval(e).center == nominal.full(raw)


def test_block_bounds_and_archive_failures():
    rng = np.random.default_rng(12)
    q, _ = np.linalg.qr(rng.normal(size=(64, 3)))
    raw, a, b = rng.normal(size=(3, 64))
    one = RevisionGeometry("packet", q)
    block = RevisionGeometry("packet", q, blocks=8)
    query = block.comparison(a, b)
    e = block.retain(raw)
    interval = query.interval(e)
    exact = query.full(raw)
    assert abs(exact - interval.center) <= interval.radius
    assert interval.radius <= one.comparison(a, b).interval(one.retain(raw)).radius
    result, log = revise([query], [e], threshold=interval.center, budget=1, load=lambda _:None)
    assert log == [(0, False)]
    assert result.decision(interval.center) == 0
    result, log = revise([query], [e], threshold=interval.center, budget=1, load=lambda _:raw)
    assert log == [(0, True)]
    assert result.center == exact and result.radius == 0
    with pytest.raises(ValueError, match="different contracts"):
        query.interval(RevisionGeometry("other", q, blocks=8).retain(raw))
    with pytest.raises(ValueError, match="different contracts"):
        query.interval(RevisionGeometry("packet", -q, blocks=8).retain(raw))


def test_shared_amplitude_matches_dense_predictive_gaussian():
    rng = np.random.default_rng(32888)
    queries, evidence, samples, base, diff = [], [], [], [], []
    for i in range(3):
        geometry = RevisionGeometry(str(i), [[1.], [0.]])
        observed, nominal, effect = rng.normal(size=(3, 2))
        queries.append(geometry.comparison(nominal + effect, nominal))
        evidence.append(geometry.retain(observed))
        samples.append(observed)
        base.extend(nominal)
        diff.extend(effect)
    flat = np.concatenate(samples)
    base, diff = map(np.asarray, (base, diff))
    sd = .8
    exact = (multivariate_normal.logpdf(flat, base+diff, np.eye(6)+sd**2*np.outer(diff, diff))
             - multivariate_normal.logpdf(flat, base, np.eye(6)))
    result, _ = revise_amplitude(queries, evidence, mean=1., sd=sd)
    assert abs(exact-result.center) <= result.radius
    read, attempts = revise_amplitude(queries, evidence, mean=1., sd=sd, threshold=exact,
                                     budget=3, load=samples.__getitem__)
    assert len(attempts) == 3
    assert np.isclose(read.center, exact) and read.radius == 0.
    zero, _ = revise_amplitude(queries, evidence, mean=1., sd=0.)
    fixed, _ = revise(queries, evidence)
    np.testing.assert_allclose([zero.center, zero.radius], [fixed.center, fixed.radius])
    density = truncnorm(-1./sd, np.inf, loc=1., scale=sd)
    score = float(diff @ (flat-base))
    information = float(diff @ diff)
    integral, _ = quad(lambda x: density.pdf(x)*np.exp(x*score-.5*x*x*information), 0., np.inf)
    bounded, _ = revise_amplitude(queries, evidence, mean=1., sd=sd, nonnegative=True)
    target = np.log(integral)
    assert abs(bounded.center-target) <= bounded.radius
    final, _ = revise_amplitude(queries, evidence, mean=1., sd=sd, nonnegative=True,
                               threshold=target, budget=3, load=samples.__getitem__)
    assert np.isclose(final.center, target)
