import numpy as np

from mslam.active.loss_design import DecisionDesign


def test_uninformative_and_decisive_experiments():
    design = DecisionDesign([[0.,0.],[-1.,1.]], [.1,.1], [0,1], [.5,.5])
    costs = design.one_step(design.prior)
    assert np.isclose(costs[0],.25)
    assert costs[1]<1e-10
    fixed,_,risk,adaptive=design.optimal()
    assert 1 in fixed
    assert adaptive.min()<=risk.min()+1e-10
    log_w=design.update(design.log_prior,1,-1.)
    assert design.answer(log_w)==0
    assert design.answer(design.log_prior)==-1
