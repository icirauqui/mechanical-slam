"""Belief-space view/load selection using predicted visibility and sensing quality."""
from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class Candidate:
    view: int
    load: int
    information: np.ndarray
    support: np.ndarray


def objective(cov, goal):
    return np.trace(goal@cov)


def _advance_log(p, candidates, effectiveness):
    return p[None]+candidates*effectiveness[:,None,None]


def beam_schedule(candidates, goal, steps, weights=None, beam=16):
    """Open-loop goal design with no access to outcomes (informed nominal baseline)."""
    designs = np.asarray([c.information for c in candidates])
    weights = np.ones((1,len(designs))) if weights is None else weights
    increments = weights[:,:,None,None]*designs[None]
    precision = np.broadcast_to(np.diag([2.]*4+[1.]),(len(weights),5,5))
    layer = [((),precision)]
    for _ in range(steps):
        next_layer = {}
        for current,p in layer:
            matrices = p[:,None]+increments
            risk = np.einsum("ij,snji->sn",goal,np.linalg.inv(matrices)).mean(axis=0)
            for i in np.argsort(risk,kind="stable"):
                if i in current:
                    continue
                key = tuple(sorted((*current,int(i))))
                if key not in next_layer:
                    next_layer[key] = (float(risk[i]),(*current,int(i)),matrices[:,i])
        top=sorted(next_layer.values(),key=lambda v:v[0])[:beam]
        layer=[(seq,p) for _,seq,p in top]
    return layer[0][0]


class Planner:
    def __init__(self,candidates,goal,policy,steps,seed):
        self.candidates = candidates
        self.goal = goal
        self.policy = policy
        self.designs = np.asarray([c.information for c in candidates])
        self.views = np.array([c.view for c in candidates])
        self.precision_models = {}
        self.precision = np.diag([2.]*4+[1.])
        self.reliability = {}
        self.coverage = np.zeros(candidates[0].support.shape)
        self.selected = []
        self.history = []
        if policy=="fixed_goal":
            self.schedule = beam_schedule(candidates,goal,steps)
        elif policy=="fixed_robust":
            unique_views = np.unique(self.views)
            scenario_weights = np.minimum(1.,np.asarray([.24+(self.views!=v) for v in unique_views]))
            self.schedule = beam_schedule(candidates,goal,steps,np.r_[np.ones((1,len(candidates)),
                                                                             dtype=float),scenario_weights])
        elif policy=="fixed_directed":
            self.schedule = tuple(next(i for i,c in enumerate(candidates)
                                      if c.load==load and c.view==view)
                                  for view,load in ((0,11),(1,12),(2,13),(3,14),(4,3),(5,5)))[:steps]
        elif policy=="random":
            self.schedule = np.random.default_rng(seed).permutation(len(candidates))[:steps].tolist()
        else:
            self.schedule = None

    def choose(self):
        start=time.perf_counter()
        eff = np.array([self.reliability.get(v,1.) for v in self.views])
        designs = self.designs.copy()
        if self.policy in {"adaptive","lookahead"}:
            for v,observed in self.precision_models.items():
                at=self.views==v
                designs[at]=.28*designs[at]+.72*observed
                eff[at]=1.
        after = _advance_log(self.precision,designs,eff)
        current = objective(np.linalg.inv(self.precision),self.goal)
        score=current-np.einsum("ij,nji->n",self.goal,np.linalg.inv(after))
        reason="marginalized mechanical forecast variance"
        if self.policy=="geometry":
            visibility=np.array([np.dot(c.support,1./(1.+self.coverage)) for c in self.candidates])
            score=visibility*eff
            reason="expected new surface support"
        elif self.policy=="lookahead":
            for i in range(len(score)):
                if i in self.selected:
                    continue
                posterior=_advance_log(after[i],designs,eff)
                risk=np.einsum("ij,nji->n",self.goal,np.linalg.inv(posterior))
                risk[self.selected+[i]]=np.inf
                score[i] = .34*score[i]+.66*(current-np.min(risk))
            reason="two-step marginalized forecast variance"
        score[self.selected]=-np.inf
        index=self.schedule[len(self.selected)] if self.schedule is not None else int(np.argmax(score))
        if self.schedule is not None:
            reason=self.policy
        self.selected.append(index)
        return index,dict(reason=reason,utilities=np.where(np.isfinite(score),score,-1.).tolist(),
                          predicted_risk=float(current),planning_ms=(time.perf_counter()-start)*1000.)

    def observe(self,index,support,quality,information,view_information=None):
        candidate=self.candidates[index]
        v=candidate.view
        if self.policy in {"adaptive","adaptive_scalar","lookahead","geometry"}:
            # Keep a conservative nonzero probability for recovery on the next visit.
            quality=float(np.clip(quality,.04,1.6))
            self.reliability[v] = .25*self.reliability.get(v,1.)+.75*quality
        if view_information is not None and self.policy in {"adaptive","lookahead"}:
            self.precision_models[v] = view_information
        self.coverage += support
        self.precision += information
        self.history.append(float(objective(np.linalg.inv(self.precision),self.goal)))
