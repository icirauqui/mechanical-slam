"""Causal textured RGB-D replay with optional reciprocal camera support."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from mslam.active.belief import predictive_modes
from mslam.active.events import Updates
from .inverse import Inverse, Packet, Response
from .vision import (Pose, associate, extrapolate, laplacian, recover_pose,
                     regularized_pose, surface_update)

MODES=("visual","tagged","fixed","thickness","decoupled","coupled","coupled_fixed",
       "coupled_frozen_ref","visual_motion","motion","coupled_motion","fixed_motion",
       "coupled_covariance","fixed_covariance")
EVENT_MODES=("legacy","ordered","queued")
TAG_NODES=np.array([i*16+j for i in (2,4,6) for j in (0,2,14)])
HIDDEN=np.tile(np.isin(np.arange(16),np.arange(5,12)),9)
REGION_CENTERS=np.array([[.375,.125],[.625,.875],[.375,.625],[.625,.375]])


def surface_regions():
    grid=np.array([(s/8,t/16) for s in range(9) for t in range(16)])
    delta=grid[:,None]-REGION_CENTERS
    delta[:,:,1]=(delta[:,:,1]+.5)%1-.5
    close=np.all(abs(delta)<=.125,axis=2)
    return np.where(close.any(axis=1),close.argmax(axis=1),-1).tolist()


def _read(path):
    return json.loads(path.read_text())


def _extract(frame,pose,is_tagged):
    if is_tagged:
        if pose is None: return []
        return [{"id":x["id"],"uv":x["uv"],"camera":(np.asarray(x["xyz"])-pose.center)@pose.rotation.T,
                 "sd_px":.28} for x in frame["markers"]]
    return frame.get("natural",[])


def _init(output,model,place,camera):
    shape=(model.rest+place).tolist()
    return dict(rest_m=shape, faces=model.faces.tolist(), visible_nodes=TAG_NODES.tolist(),
                registration_rms_m=None, forecast=None, frames=camera, surface_region=surface_regions())


def _mechanical_state(est):
    sd=np.sqrt(np.diag(est.covariance))
    return dict(updates=None, region_log_modulus=est.mean.tolist(),region_log_sd=sd.tolist(),
        reference_probability=est.reference.tolist(), best_rms_sigma=est.residual,
        likelihood_rank=est.jac_rank, min_information=est.min_information)


def _forecast(model, inverse, estimate, action, scale, frame):
    field=estimate.forecast(model,int(action),inverse.order)*scale
    base=np.einsum("r,rnc->nc",estimate.reference,model.base[:,int(action)])*scale
    return dict(frame=frame,load_id=action,displacement=field.tolist(),
                material_perturbation_m=(field-base).tolist(),std_m=None,status="conditional_forecast")


def process(rows,loads,model,camera,arm,out,archive=True,*,backend_factory=Inverse,
            event_mode="legacy"):
    """Replay frames with a backend exposing fit(packets) -> Estimate and order."""
    tagged=arm=="tagged"
    visual_only=arm in ("visual","visual_motion","motion")
    covariance=arm.endswith("_covariance")
    material=not visual_only and arm not in ("fixed","thickness","fixed_motion","fixed_covariance")
    fixed=arm in ("fixed","coupled_fixed","fixed_motion","fixed_covariance")
    use_motion=covariance or arm.endswith("_motion") or arm=="motion"
    coupling=arm in ("visual","coupled","coupled_fixed","coupled_frozen_ref",
                     "visual_motion","coupled_motion","fixed_motion","coupled_covariance","fixed_covariance")
    inverse=backend_factory(model,material=material,fixed_reference=fixed,
                            graph=arm.startswith("coupled"),force_sd=.035,rigid_sd=.00030)
    estimate=inverse.fit([])
    camera_floor=float(camera.get("measured_depth_sd_m",.00042))
    fixture=np.array(camera["fixture_translation_m"])
    canonical=model.rest+fixture
    reg=laplacian(model.faces,len(model.rest))
    rest_samples={}
    rest,B={},{}
    history,waiting={},None
    previous=None
    static_history=[]
    forecast=None
    measurements=[]
    updates=[]
    rejected_busy=0
    committed_event=-1
    traces=[]
    last_vis=np.zeros_like(model.rest)
    out.mkdir()
    ordered_queue=Updates(inverse.fit) if event_mode!="legacy" else nullcontext()
    with ThreadPoolExecutor(max_workers=1) as executor, ordered_queue as queue, (out/"frames.jsonl").open("x") as log:
        for frame,command in zip(rows,loads,strict=True):
            start=time.perf_counter()
            index=frame["frame"]
            if command["frame"]!=index:
                raise ValueError("command/frame ordering mismatch")
            action, scale=command["action"],command["force_scale"]
            known_force=scale is not None and np.isfinite(scale) and scale>=0.
            if queue is not None:
                snapshot=queue.poll()
                if snapshot.observation>committed_event:
                    estimate=snapshot.estimate
                    updates.append(estimate.ms)
                    committed_event=snapshot.observation
            if waiting is not None and waiting.done():
                estimate=waiting.result()
                updates.append(estimate.ms)
                waiting=None
            native=(Pose(np.array(frame["center"]),np.array(frame["rotation"]).reshape(3,3),
                         "static",0.,frame["inliers"]) if frame["valid"] else None)
            raw=_extract(frame,native,tagged)
            if command["rest"] and native is not None:
                for row in raw:
                    rest_samples.setdefault(row["id"],[]).append(native.world(np.asarray(row["camera"])))
            elif rest_samples and not rest:
                ids=[i for i,p in sorted(rest_samples.items()) if len(p)>=4]
                measured=np.asarray([np.median(rest_samples[i],axis=0) for i in ids])
                if tagged:
                    linear=np.eye(144)[TAG_NODES[ids]]
                    valid=np.ones(len(ids),bool)
                else:
                    if len(ids)<12:
                        raise RuntimeError("too few unloaded observations for association")
                    linear,valid,fixture=associate(measured,model,fixture,arm!="coupled_frozen_ref")
                rest={i:x for i,x,k in zip(ids,measured,valid,strict=True) if k}
                B={i:x for i,x,k in zip(ids,linear,valid,strict=True) if k}
                canonical=model.rest+fixture
                if not tagged and arm!="coupled_frozen_ref" and valid.any():
                    op=linear[valid]
                    canonical+=surface_update(op,measured[valid]-op@canonical,
                                              np.zeros_like(canonical),reg,9.)
            points=[p for p in raw if p["id"] in rest]
            pred=(estimate.forecast(model,int(action),inverse.order)*scale
                  if not visual_only and known_force else last_vis)
            if command["query"] and forecast is None:
                # The first held-out load is requested at its plateau amplitude.
                if visual_only:
                    forecast=dict(frame=index,load_id=action,displacement=last_vis.tolist(),
                                  std_m=None,status="visual_persistence")
                elif known_force:
                    forecast=_forecast(model,inverse,estimate,action,1.,index)
                else:
                    forecast=dict(frame=index,load_id=action,displacement=None,
                                  std_m=None,status="force unavailable")
            if native is not None:
                static_history.append((index,native))
                static_history=static_history[-4:]
            motion_pose=extrapolate(static_history,index) if use_motion and native is None else None
            pose=native if native is not None else motion_pose if arm=="motion" else None
            if native is None and coupling and (known_force or visual_only):
                pose_rows=[p for p in points if p["id"]%3==0]
                if len(pose_rows)>=12:
                    x=np.asarray([p["camera"] for p in pose_rows])
                    y=np.asarray([rest[p["id"]]+B[p["id"]]@pred for p in pose_rows])
                    q=1./(.12+np.asarray([p["sd_px"] for p in pose_rows]))**2
                    mode="geometry" if visual_only else "mechanical"
                    shape=predictive_modes(model,estimate,action,scale,
                                np.stack([B[p["id"]] for p in pose_rows])) if covariance else None
                    pose=(regularized_pose(x,y,q,motion_pose,mode=mode,shape_modes=shape) if use_motion else
                          recover_pose(x,y,q,previous,mode=mode))
            observed=[]
            if pose is not None:
                previous=pose
                for row in points:
                    i=row["id"]
                    # Split identities in all natural arms, so a recovered camera
                    # and mechanical update never use the same point residual.
                    if not tagged and i%3==0: continue
                    y=pose.world(np.asarray(row["camera"]))-rest[i]
                    observed.append((i,y,row["sd_px"]))
            if command["admit"] and pose is not None:
                for i,u,sd in observed:
                    history.setdefault(i,[]).append((u,sd))
            if command["end"]:
                ids=[i for i,values in sorted(history.items()) if len(values)>=4]
                if len(ids)>=6 and not visual_only and known_force and scale>0.:
                    sd=np.asarray([np.median([h[1] for h in history[i]]) for i in ids])
                    trajectories=[np.stack([h[0] for h in history[i]]) for i in ids]
                    median=np.stack([np.median(u,axis=0) for u in trajectories])
                    spread=np.stack([np.median(abs(u-v),axis=0) for u,v in zip(trajectories,median,strict=True)])
                    floor=np.array([.00017,.00017,.00022])+camera_floor*.74 if not tagged else np.array([.00062]*3)
                    sigmas=floor[None,:]+np.minimum(sd,1.8)[:,None]*.00048+1.4826*spread
                    if not tagged:
                        # Nearby optical tracks share image and pose errors.
                        sigmas *= np.sqrt(max(1.,len(ids)/32.))
                    sample=Packet(action,np.stack([B[i] for i in ids]),median,sigmas,force_scale=scale)
                    if queue is not None:
                        measurements.append(sample)
                        queue.admit(index,sample)
                        if event_mode=="ordered":
                            queue.drain()
                    elif waiting is None:
                        measurements.append(sample)
                        waiting=executor.submit(inverse.fit,tuple(measurements))
                    else:
                        rejected_busy+=1
                history={}
            if observed:
                ids,y,_=zip(*observed)
                op=np.stack([B[i] for i in ids])
                y=np.stack(y)
                field=surface_update(op,y,np.zeros_like(pred) if visual_only else pred,reg,
                                     1.0 if visual_only else 3.5)
                if native is not None:
                    if visual_only and command["query"] is False:
                        last_vis=field
            else:
                field=pred
            result=dict(frame= index, valid=int(pose is not None), center=None if pose is None else pose.center.tolist(),
                 rotation=None if pose is None else pose.rotation.ravel().tolist(),
                 localization=None if pose is None else pose.mode, inliers=frame["inliers"],
                 matches=frame["matches"],landmarks=frame["landmarks"],added=frame["added"],
                 markers=[dict(id=int(p["id"]),uv=p["uv"],xyz=pose.world(np.asarray(p["camera"])).tolist())
                          for p in points] if pose is not None else [],
                 natural=raw if archive and not tagged else [],
                 load=dict(t_s=command["t_s"],phase="held-out load" if command["query"] else
                           "rest" if command["rest"] else "loaded",newtons=command["newtons"],
                           load_id=action),state=dict(estimated_displacement=field.tolist(),
                           status="mechanical feedback" if pose and pose.mode=="mechanical" else
                           "measured support" if pose else "pose abstained",
                           material=_mechanical_state(estimate),
                           observed_ids=[i for i,_,_ in observed]))
            result["state"]["material"]["updates"]=len(updates)
            if queue is not None:
                result["state"]["material"]["posterior_frame"]=committed_event
            native_ms=sum(frame.get(k,0.) for k in ("decode_ms","tracking_ms","optimization_ms","mapping_ms","natural_ms"))
            result["geom_ms"]=(time.perf_counter()-start)*1000
            result["service_ms"]=native_ms+result["geom_ms"]
            log.write(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
            # Service timings are retained separately from serialized scientific frames.
            traces.append([index,native_ms,result["geom_ms"],(time.perf_counter()-frame["_replay_start_s"])*1000
                           if "_replay_start_s" in frame else native_ms+(time.perf_counter()-start)*1000])
        if waiting is not None:
            estimate=waiting.result()
            updates.append(estimate.ms)
        if queue is not None:
            snapshot=queue.drain()
            if snapshot.observation>committed_event:
                estimate=snapshot.estimate
                updates.append(estimate.ms)
                committed_event=snapshot.observation
    if forecast is None:
        raise ValueError("missing held-out query")
    session=_init(out,model,fixture,len(loads))
    session.update(rest_m=canonical.tolist(),forecast=forecast,arm=arm,chosen_fixture_m=fixture.tolist(),
                   associated=len(B),mechanics_ms=updates,observations=len(measurements),
                   busy_event_abstentions=rejected_busy,material=_mechanical_state(estimate))
    if event_mode!="legacy":
        session.update(event_mode=event_mode,posterior_frame=committed_event)
    (out/"session.json").write_text(json.dumps(session,allow_nan=False)+"\n")
    np.savetxt(out/"timing.csv",traces,delimiter=",",header="frame,native_ms,fusion_and_export_setup_ms,service_ms",comments="")


def native_frames(binary,sequence,natural,anchored=True,gated=False):
    args=[str(binary.resolve()),str(sequence)]
    if natural:
        args.append("--natural" if anchored else "--natural-flow")
    if gated:
        args.append("--gated")
    with subprocess.Popen(args,stdin=subprocess.PIPE if gated else None,
                           stdout=subprocess.PIPE,text=True) as p:
        try:
            if gated:
                count=len((sequence/"images.txt").read_text().splitlines())
                for _ in range(count):
                    start=time.perf_counter()
                    p.stdin.write("frame\n")
                    p.stdin.flush()
                    row=p.stdout.readline()
                    if not row:
                        raise RuntimeError("gated replay returned an incomplete frame stream")
                    yield json.loads(row)|{"_replay_start_s":start}
                p.stdin.close()
            else:
                for row in p.stdout:
                    yield json.loads(row)
            if p.wait()!=0:
                raise RuntimeError("native tracker raised an error")
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("sequence",type=Path)
    p.add_argument("bank",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--arm",choices=MODES,default="coupled")
    p.add_argument("--gated",action="store_true")
    p.add_argument("--events",choices=EVENT_MODES,default="legacy")
    a=p.parse_args()
    model=Response.read(a.bank)
    with closing(native_frames(a.native,a.sequence,a.arm!="tagged",gated=a.gated)) as frames:
        process(frames,_read(a.sequence/"loads_advanced.json"),model,
                _read(a.sequence/"camera.json"),a.arm,a.output,event_mode=a.events)

if __name__=="__main__":
    main()
