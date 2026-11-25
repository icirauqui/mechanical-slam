"""Process acquired unloaded/loaded RGB-D pairs into a causal query forecast."""
from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from mslam.coupled.inverse import Response
from .belief import JointInverse
from .events import Updates
from .observations import Atlas, build_packet, detect, poses
from .camera import SENSOR_COLORS


@dataclass(frozen=True)
class Pair:
    rgb0: np.ndarray
    rgb1: np.ndarray
    depth0: np.ndarray
    depth1: np.ndarray
    scale: float


def _read_pair(root, event, depth_unit):
    images=[]
    for role in ("rest_rgb","loaded_rgb","rest_depth","loaded_depth"):
        mode=cv2.IMREAD_UNCHANGED if role.endswith("depth") else cv2.IMREAD_COLOR
        image=cv2.imread(str(root/event[role]),mode)
        if image is None:
            raise ValueError(f"unable to read {role} for event {event['id']}")
        if role.endswith("rgb"):
            image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        elif image.dtype==np.uint16 and image.ndim==2:
            image=image*depth_unit
        else:
            raise ValueError(f"{role} must store registered axial uint16 depth")
        images.append(image)
    h,w=images[0].shape[:2]
    if any(im.shape[:2]!=(h,w) for im in images):
        raise ValueError("pair images must share one registered camera grid")
    return Pair(*images,float(event["force_scale"]))


def replay(manifest, camera, model, rows, query, out):
    intrinsic=np.array([[camera["fx"],0.,camera["cx"]],[0.,camera["fy"],camera["cy"]],[0.,0.,1.]])
    atlas=Atlas(model.rest)
    inverse=JointInverse(model,force_sd=.035)
    out.mkdir()
    previous=-1
    with Updates(inverse.fit) as worker, (out/"events.jsonl").open("x") as log:
        for row in rows:
            identifier=int(row["id"])
            act=int(row["action"])
            if identifier<=previous or not 0<=act<len(model.amplitude):
                raise ValueError("events require strictly increasing IDs and supported action indices")
            previous=identifier
            board=np.asarray(camera["boards"][str(row["view"])],dtype=float)
            if board.shape!=(len(SENSOR_COLORS),3) or not np.isfinite(board).all():
                raise ValueError("board entries must match the surveyed color order")
            accepted=False
            state=worker.latest
            reason="unqualified force"
            if row["force_scale"] is not None and np.isfinite(row["force_scale"]) and row["force_scale"]>0.:
                pair=_read_pair(manifest.parent,row,float(camera["depth_unit_m"]))
                tracks=detect(pair)
                pose=poses(pair,board,intrinsic)
                packet,measure=build_packet(pair,tracks,pose,intrinsic,atlas.reference,model.faces,act)
                reason="insufficient registered support"
                if packet is not None:
                    atlas.accept(packet.interpolation,measure["p0"])
                    worker.admit(identifier,packet)
                    state=worker.drain()
                    accepted=True
                    reason="accepted"
            event=dict(id=identifier,action=act,state_event=state.observation,accepted=accepted,
                       reason=reason,coeff=state.estimate.mean.tolist())
            log.write(json.dumps(event,allow_nan=False)+"\n")
        state=worker.drain()

    action=int(query["action"])
    scale=float(query["force_scale"])
    if not 0<=action<len(model.amplitude) or not np.isfinite(scale) or scale<=0.:
        raise ValueError("query requires a characterized action and positive force scale")
    selected=state.estimate
    field=selected.forecast(model,action)*scale
    np.savez_compressed(out/"conditional.npz",field_m=field,canonical_m=atlas.canonical,
                        regional_mean=selected.mean,regional_cov=selected.covariance)
    (out/"forecast.json").write_text(json.dumps(dict(action=action,force_scale=scale,
                            estimate_event=state.observation,conditional=True,no_loaded_query_images=True))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","response","output"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    spec=json.loads(a.manifest.read_text())
    replay(a.manifest,spec["camera"],Response.read(a.response),spec["events"],spec["query"],a.output)


if __name__=="__main__":
    main()
