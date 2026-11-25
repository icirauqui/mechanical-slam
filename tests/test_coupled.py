import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from mslam.coupled.inverse import transfer, Whiten
from mslam.coupled.rig import calibrate, sync
from mslam.coupled.vision import recover_pose


def test_periodic_triangle_transfer():
    p=np.array([[0.,0.],[1.,0.],[.46,.998],[.46,-.002]])
    M=transfer(p)
    assert_allclose(M.sum(axis=1),1)
    assert_allclose(M[2],M[3])
    assert M[0,0]==M[1,128]==1


def test_rank_four_whitening_is_dense_covariance():
    r=np.random.default_rng(144)
    model=r.normal(size=(20,3))*.002
    sd=.00018
    w=Whiten(np.full((len(model),1),sd),model,.04,.0003)
    U=np.c_[model.ravel()*.04,np.tile(np.eye(3),(20,1))*.0003]
    cov=np.eye(60)*sd**2+U@U.T
    x=r.normal(size=(20,3))
    z=w(x).ravel()
    assert_allclose(z@z,x.ravel()@np.linalg.solve(cov,x.ravel()),rtol=1e-9)


def test_mechanics_pose_update_recovers_metric_camera():
    rng=np.random.default_rng(5)
    points=rng.uniform(-.2,.2,size=(60,3))
    points[:,2]*=.2
    R=Rotation.from_euler("xyz",[.07,.1,-.08]).as_matrix()
    t=np.array([.023,-.031,.00035])
    seen=(points-t)@R.T
    fit=recover_pose(seen,points,np.ones(len(points)))
    assert fit is not None
    assert_allclose(fit.rotation,R,atol=1e-12)
    assert_allclose(fit.center,t,atol=1e-12)


def test_vector_calibration_and_missing_clock():
    r=np.random.default_rng(35)
    raw=r.normal(size=(20,3))
    C=np.array([[3.,0.,0.],[1.,-.5,0.],[0.,0.,1.2]])
    v=raw@C+[.02,.03,1.]
    q=calibrate(raw,v)
    assert_allclose(q["coefficients"][:3],C,atol=1e-12)
    x,valid=sync([.001,.019,.08],[0.,.02],v[:2],.004)
    assert_allclose(x[:2],v[:2])
    assert valid.tolist()==[True,True,False]
    assert np.isnan(x[-1]).all()
