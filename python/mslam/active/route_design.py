"""Exhaustive fixed designs for one adjacent camera transition."""
from itertools import combinations

import numpy as np

from mslam.active.design import Planner


def fixed_one_transition(candidates, goal, steps, *, stress=.24):
    """Enumerate all fixed designs with at most one adjacent-view transition."""
    views = np.array([c.view for c in candidates])
    slots = np.unique(views)
    stress_weights = np.r_[np.ones((1,len(views))),np.where(slots[:, None]==views,stress,1.)]
    tensor = np.asarray([c.information for c in candidates])
    deltas = stress_weights.T[:, :, None, None]*tensor[:, None]
    prior = np.diag([2.]*4+[1.])
    risk = np.inf
    chosen = None
    for a,b in zip(slots,np.roll(slots,-1),strict=True):
        possible=np.flatnonzero((views==a)|(views==b))
        sets=np.array(list(combinations(possible,steps)))
        if not len(sets):
            continue
        histories=prior+deltas[sets].sum(axis=1)
        objectives=np.einsum("ij,nsji->ns",goal,np.linalg.inv(histories)).mean(axis=1)
        j=int(np.argmin(objectives))
        if objectives[j]<risk:
            risk=objectives[j]
            chosen=sets[j]
    if chosen is None:
        raise ValueError("no fixed plan fits the one-transition design")
    # Order the chosen set without creating unnecessary travel. At each
    # prefix take the scene with best robust risk among admissible choices.
    routes=[]
    for first in np.unique(views[chosen]):
        indices=list(chosen[views[chosen]==first])+list(chosen[views[chosen]!=first])
        p=prior+np.zeros(deltas.shape[1:])
        history=[]
        path=[]
        while indices:
            allowed=[i for i in indices if views[i]==views[indices[0]]]
            options=p+deltas[allowed]
            cost=np.einsum("ij,nsji->ns",goal,np.linalg.inv(options)).mean(axis=1)
            j=int(np.argmin(cost))
            step=allowed[j]
            p=options[j]
            history.append(cost[j])
            path.append(step)
            indices.remove(step)
        routes.append((sum(history),path))
    return min(routes,key=lambda entry:entry[0])[1]


class FixedOneTransition(Planner):
    """Fixed nominal robust plan with a hard 60 degree acquisition bound."""

    def __init__(self,candidates,goal,policy,steps,seed,budget):
        if budget!=60:
            raise ValueError("one transition requires a 60 degree six-view rig")
        super().__init__(candidates,goal,policy,steps,seed)
        self.schedule=fixed_one_transition(candidates,goal,steps)
