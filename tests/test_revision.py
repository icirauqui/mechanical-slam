import numpy as np
import pytest

from mslam.revision import RevisionGeometry, revise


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
