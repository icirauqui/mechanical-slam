"""Process acquired unloaded/loaded RGB-D pairs into a causal query forecast."""
from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from mslam.coupled.inverse import Response
from mslam.adequacy import CompressedInverse, ObservationGeometry, lack_of_fit
from mslam.revision import RevisionReplay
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


def replay(manifest, camera, model, rows, query, out, *, backend="dense", rival_response=None,
           revision_reads=None, revision_amplitude_sd=None, revision_amplitude_nonnegative=False):
    intrinsic=np.array([[camera["fx"],0.,camera["cx"]],[0.,camera["fy"],camera["cy"]],[0.,0.,1.]])
    atlas=Atlas(model.rest)
    if backend not in ("dense","compressed"):
        raise ValueError("unknown paired mechanical backend")
    if rival_response is not None:
        count=len(model.amplitude)
        if (rival_response.ndim!=4 or rival_response.shape[:3]!=(count,len(model.rest),3)
                or not rival_response.shape[-1] or not np.isfinite(rival_response).all()):
            raise ValueError("rivals must be finite load-by-vertex-by-component field columns")
    compact=backend=="compressed"
    inverse=(CompressedInverse if compact else JointInverse)(model,force_sd=.035)
    if revision_reads is not None and (rival_response is None or revision_reads < 0):
        raise ValueError("revision needs declared rivals and a nonnegative reread budget")
    if revision_amplitude_sd is not None and revision_reads is None:
        raise ValueError("rival amplitude uncertainty requires revision to be enabled")
    if revision_amplitude_nonnegative and revision_amplitude_sd is None:
        raise ValueError("a nonnegative rival amplitude requires an amplitude deviation")
    out.mkdir()
    revision = None if revision_reads is None else RevisionReplay(
        rival_response.shape[-1], reads=revision_reads,
        archive=out/"revision-archive" if revision_reads else None,
        amplitude_sd=revision_amplitude_sd, amplitude_nonnegative=revision_amplitude_nonnegative)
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
            adequacy=None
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
                    update=packet
                    if compact or rival_response is not None:
                        rivals=(None if rival_response is None else np.einsum(
                            "pn,ncj->pcj",packet.interpolation,rival_response[act])*packet.force_scale)
                        geometry=ObservationGeometry(model,packet,rival=rivals)
                        adequacy=geometry.diagnostic()
                        adequacy.update(ambient=int(packet.displacement.size),
                                        retained=geometry.nominal.shape[1],
                                        gaussian_tail=lack_of_fit(adequacy["residual_sq"],adequacy["residual_df"]),
                                        empirically_calibrated=False)
                        if revision is not None:
                            central = len(model.factors) // 2
                            revision.admit(identifier, geometry, geometry.base[:,central],
                                           geometry.metric(rivals.reshape(geometry.raw.size,-1)))
                            adequacy["revision"] = revision.diagnostic()
                        if compact:
                            update=geometry.reduction()
                    worker.admit(identifier,update)
                    state=worker.drain()
                    accepted=True
                    reason="accepted"
            event=dict(id=identifier,action=act,state_event=state.observation,accepted=accepted,
                       reason=reason,coeff=state.estimate.mean.tolist())
            if adequacy is not None:
                event["adequacy"]=adequacy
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
                            estimate_event=state.observation,conditional=True,no_loaded_query_images=True,
                            backend=backend))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","response","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--backend",choices=("dense","compressed"),default="dense")
    parser.add_argument("--rivals",type=Path,help="NPZ with surveyed rival field columns named fields_m")
    parser.add_argument("--revision-reads", type=int,
                        help="enable bounded comparison of declared rivals, with this reread budget")
    parser.add_argument("--revision-amplitude-sd", type=float,
                        help="marginalize a common N(1, sd²) amplitude for each rival")
    parser.add_argument("--revision-amplitude-nonnegative", action="store_true",
                        help="truncate the rival amplitude prior at zero")
    a=parser.parse_args()
    spec=json.loads(a.manifest.read_text())
    rivals=None
    if a.rivals is not None:
        with np.load(a.rivals,allow_pickle=False) as data:
            rivals=data["fields_m"]
    replay(a.manifest,spec["camera"],Response.read(a.response),spec["events"],spec["query"],a.output,
           backend=a.backend,rival_response=rivals, revision_reads=a.revision_reads,
           revision_amplitude_sd=a.revision_amplitude_sd,
           revision_amplitude_nonnegative=a.revision_amplitude_nonnegative)


if __name__=="__main__":
    main()
