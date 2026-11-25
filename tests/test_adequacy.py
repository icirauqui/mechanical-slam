from dataclasses import replace

import numpy as np

from mslam.active.belief import JointInverse
from mslam.adequacy import CompressedInverse, ObservationGeometry, likelihood_ratio_bound
from test_information import example


def test_exact_compact_likelihood_keeps_absolute_raw_fit():
    rng,model,packet=example()
    geometry=ObservationGeometry(model,packet)
    c=geometry.reduction()
    m=JointInverse(model,force_sd=.035)
    for ref in range(3):
        y,j,h,ld=m.measurements(ref,packet)
        for x in rng.uniform(-.7,.7,(7,4)):
            z=j@x+.5*np.einsum("kij,i,j->k",h,x,x)-y
            np.testing.assert_allclose(c.residual(ref,x,.035),z@z,rtol=2e-12)
            np.testing.assert_allclose(c.terms(ref,.035)[-1],ld+c.complement_sq,rtol=2e-12)
    a=m.fit([packet])
    b=CompressedInverse(model,force_sd=.035).fit([c])
    np.testing.assert_allclose(b.mean,a.mean,atol=7e-6)
    np.testing.assert_allclose(b.residual,a.residual,atol=4e-6)


def test_direct_projection_and_augmented_geometry_have_different_diagnostic_behavior():
    rng,model,packet=example()
    rivals=rng.normal(0,.001,(packet.displacement.size,2))
    g=ObservationGeometry(model,packet,rival=rivals)
    altered=packet.displacement+rng.normal(0,.001,packet.displacement.shape)
    direct=g.diagnostic(g.projected())
    assert direct["residual_sq"]<1e-24
    z=g.reduction()
    protected=g.protected(altered,include_rivals=True)
    relative=g.reduction(protected)
    np.testing.assert_allclose(relative.scores,z.scores,atol=1e-12)
    probe=g.diagnostic(protected)
    np.testing.assert_allclose(probe["signed_rival"],g.diagnostic()["signed_rival"],atol=1e-11)
    drift=likelihood_ratio_bound(g.metric,protected-packet.displacement,rivals)
    assert drift<1e-10


def test_zero_readout_preserves_ancillary_residual_without_parameter_rows():
    _,model,packet=example()
    packet=replace(packet,interpolation=np.zeros_like(packet.interpolation))
    g=ObservationGeometry(model,packet).reduction()
    assert len(g.scores)==0
    assert g.ambient==packet.displacement.size
    assert g.residual(0,np.ones(4),.035)==g.complement_sq


def test_shared_signed_evidence_matches_dense_gaussian():
    from mslam.discrepancy import evidence,posterior_variation_bound

    rng=np.random.default_rng(12)
    residual=rng.normal(size=34)
    nuisance=rng.normal(size=(34,5))
    rivals=rng.normal(size=(34,2))
    cov=np.eye(len(residual))+nuisance@nuisance.T
    denser=cov+rivals@rivals.T
    def density(m):
        return -.5*(np.linalg.slogdet(m)[1]+residual@np.linalg.solve(m,residual))
    actual=evidence(residual,nuisance,rivals)
    np.testing.assert_allclose(actual["log_bf"],density(denser)-density(cov),rtol=1e-11)
    assert 0.<posterior_variation_bound(.68)<.17


def test_epistemic_stream_matches_dense_stacked_measurements():
    from mslam.active.epistemic import LinearObservation,MechanicalBelief
    from scipy.special import softmax

    rng=np.random.default_rng(134)
    mean=rng.normal(size=(3,10))
    j=rng.normal(size=(3,10,4))
    a=rng.normal(size=10)
    prior=np.array([.30,.45,.25])
    state=MechanicalBelief(prior,4)
    for rows in (slice(0,7),slice(7,10)):
        state.update(LinearObservation(mean[:,rows],j[:,rows]),a[rows])
    logs=[]
    for h in range(3):
        c=np.eye(len(a))+j[h]@j[h].T
        error=a-mean[h]
        fit=np.linalg.solve(c,error)
        logs.append(np.log(prior[h])-.5*(np.linalg.slogdet(c)[1]+error@fit))
        np.testing.assert_allclose(state.mean[h],j[h].T@fit,atol=2e-13)
    np.testing.assert_allclose(state.probability,softmax(logs),atol=2e-13)
