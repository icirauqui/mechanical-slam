"""Travel-constrained fixed and receding-horizon mechanical experimental designs."""
import time
import numpy as np

from .design import Planner

ROUTE_POLICIES = ("fixed_route", "adaptive_route")


def angular_distance(a,b):
    difference=np.abs(np.asarray(a)-np.asarray(b))
    return np.minimum(difference,6-difference)*60


def route_plan(views, matrices, precision, goal, steps, excluded, last, travel_left,
               *, travel_price, beam=18):
    """Return a feasible plan with a common opening prior and travel penalty."""
    if precision.ndim==2:
        precision=precision[None]
    if matrices.ndim==3:
        matrices=matrices[None]
    layer=[(0.,(),precision,0,last)]
    for _ in range(steps):
        next_layer={}
        for _,sequence,p,travel,location in layer:
            leg=np.zeros(len(views)) if location is None else angular_distance(views,location)
            new_travel=leg+travel
            valid=(new_travel<=travel_left)
            valid[list(sequence)+list(excluded)]=False
            indices=np.flatnonzero(valid)
            if not len(indices):
                continue
            future=p[:,None]+matrices[:,indices]
            risk=np.einsum("ij,snji->sn",goal,np.linalg.inv(future)).mean(axis=0)
            score=risk+travel_price*new_travel[indices]
            for ind in np.argsort(score,kind="stable")[:beam]:
                i=int(indices[ind])
                proposed=(*sequence,i)
                key=(tuple(sorted(proposed)),int(views[i]))
                value=(float(score[ind]),proposed,future[:,ind],int(new_travel[i]),int(views[i]))
                if key not in next_layer or value[3]<next_layer[key][3]:
                    next_layer[key]=value
        layer=sorted(next_layer.values(),key=lambda x:(x[0],x[3],x[1]))[:beam]
        if not layer:
            return None
    return layer[0][1]


class RoutePlanner(Planner):
    def __init__(self,candidates,goal,policy,steps,seed,budget=300):
        fixed=policy=="fixed_route"
        super().__init__(candidates,goal,"adaptive",steps,seed)
        self.limit,self.spent,self.last=budget,0,None
        self.steps=steps
        self.fixed=fixed
        self.price=.03*float(np.trace(goal@np.linalg.inv(self.precision)))/budget
        if fixed:
            masks=np.minimum(1.,.24+np.asarray([self.views!=v for v in np.unique(self.views)]))
            masks=np.vstack([np.ones(len(self.views)),masks])
            self.schedule=route_plan(self.views,masks[:,:,None,None]*self.designs[None],
                                    np.broadcast_to(self.precision,(len(masks),5,5)),goal,
                                    steps,(),None,budget,travel_price=self.price)
            if self.schedule is None:
                raise RuntimeError("no feasible fixed acquisition schedule")

    def choose(self):
        began=time.perf_counter()
        if self.fixed:
            index=self.schedule[len(self.selected)]
            reason="fixed forecast design with travel budget"
        else:
            models=self.designs.copy()
            for v,observed in self.precision_models.items():
                where=self.views==v
                models[where]=.28*models[where]+.72*observed
            plan=route_plan(self.views,models,self.precision,self.goal,
                            self.steps-len(self.selected),self.selected,self.last,
                            self.limit-self.spent,travel_price=self.price)
            if not plan:
                raise RuntimeError("view budget exhausted before the requested acquisition")
            index=plan[0]
            reason="updated forecast design with remaining travel budget"
        view=self.views[index]
        if self.last is not None:
            self.spent+=int(angular_distance(view,self.last))
        self.last=view
        risk=float(np.trace(self.goal@np.linalg.inv(self.precision)))
        self.selected.append(index)
        return index,dict(reason=reason,utilities=[],predicted_risk=risk,
                          remaining_travel_deg=self.limit-self.spent,
                          planning_ms=(time.perf_counter()-began)*1000.)
