"""Offline force calibration and synchronization for recorded lab RGB-D streams."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def calibrate(raw, known):
    """Fit instrument axes and tare from balanced signed vector loads in newtons."""
    raw, known = np.asarray(raw,dtype=float),np.asarray(known,dtype=float)
    if raw.shape!=known.shape or raw.ndim!=2 or raw.shape[1]!=3 or len(raw)<12:
        raise ValueError("supply at least 12 paired three-axis recordings")
    if not np.isfinite(raw).all() or not np.isfinite(known).all():
        raise ValueError("nonfinite calibration readings")
    center=raw.mean(axis=0)
    X=np.c_[raw-center,np.ones(len(raw))]
    coef,_,rank,s=np.linalg.lstsq(X,known,rcond=None)
    if rank<4 or s[-1]<1e-6*s[0]:
        raise ValueError("calibration loads do not span three axes")
    fitted=X@coef
    return dict(raw_center=center.tolist(),coefficients=coef.tolist(),
                axis_rmse_n=np.sqrt(np.mean((fitted-known)**2,axis=0)).tolist(),
                readings=len(raw))


def sync(frame_times,timestamps,samples,max_offset):
    frame_times,timestamps,samples=map(np.asarray,(frame_times,timestamps,samples))
    if (not np.isfinite(frame_times).all() or not np.isfinite(timestamps).all() or
        not np.isfinite(samples).all() or not np.isfinite(max_offset) or max_offset<=0 or
        len(timestamps)<2 or np.any(np.diff(timestamps)<=0.) or np.any(np.diff(frame_times)<=0.)):
        raise ValueError("finite and strictly increasing clocks and measured samples are required")
    b=np.searchsorted(timestamps,frame_times,side="left")
    a=np.clip(b-1,0,len(timestamps)-1)
    b=np.clip(b,0,len(timestamps)-1)
    left,right=abs(timestamps[a]-frame_times),abs(timestamps[b]-frame_times)
    choice=np.where(left<=right,a,b)
    result=samples[choice].astype(float)
    got=np.minimum(left,right)<=max_offset
    result[~got]=np.nan
    return result,got


def _csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _vec(rows, keys):
    return np.asarray([[float(row[k]) for k in keys] for row in rows])


def _write(path,payload):
    with path.open("x") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
        f.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("calibrate")
    c.add_argument("readings",type=Path)
    c.add_argument("output",type=Path)
    s=sub.add_parser("sync")
    for field in ("frames","force","calibration","actions","output"):
        s.add_argument(field,type=Path)
    s.add_argument("--max-offset-ms",type=float,default=8.)
    a=p.parse_args()
    if a.mode=="calibrate":
        rows=_csv(a.readings)
        _write(a.output,calibrate(_vec(rows,("raw_x","raw_y","raw_z")),
                                  _vec(rows,("n_x","n_y","n_z"))))
        return
    rows,force=_csv(a.frames),_csv(a.force)
    cal=json.loads(a.calibration.read_text())
    actions=json.loads(a.actions.read_text())
    vectors=_vec(force,("raw_x","raw_y","raw_z"))
    measured=np.c_[vectors-np.asarray(cal["raw_center"]),np.ones(len(vectors))]@np.asarray(cal["coefficients"])
    times=np.asarray([float(r["timestamp_s"]) for r in rows])
    aligned,valid=sync(times,[float(r["timestamp_s"]) for r in force],measured,a.max_offset_ms/1000)
    records=[]
    for i,(r,value,good) in enumerate(zip(rows,aligned,valid,strict=True)):
        action=int(r["action"])
        site=actions[str(action)]
        axis=np.asarray(site["direction"])
        amplitude=float(site["reference_force_n"])
        if axis.shape!=(3,) or not np.isclose(np.linalg.norm(axis),1.,atol=1e-6) or not amplitude>0.:
            raise ValueError("actions need a unit force direction and positive reference force")
        nominal=float(value@axis) if good else None
        if nominal is not None and (nominal<0. or np.linalg.norm(value-nominal*axis)>max(.06,.15*nominal)):
            nominal=None
        records.append(dict(frame=i,t_s=float(times[i]-times[0]),action=action,
                      event=int(r["event"]),admit=r["admit"]=="1",end=r["end"]=="1",
                      rest=r["rest"]=="1",query=r["query"]=="1",newtons=nominal,
                      force_scale=None if nominal is None else nominal/amplitude))
    _write(a.output, records)

if __name__=="__main__":
    main()
