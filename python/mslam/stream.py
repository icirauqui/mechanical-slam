"""Causal RGB-D playback and a replaceable asynchronous mechanics worker."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .physics import GeometricMap, MechanicalBackend, Observation, Posterior, VISIBLE_NODES, rigid_fit

# Assumed standard deviations per material axis in metres after event aggregation.
EVENT_SIGMA = np.array([.00065, .00065, .0010])
REST_SIGMA = np.array([.00045, .00045, .00075])
OBS_SIGMA = np.array([.00085, .00085, .00125])
MODEL_FLOOR = .00085


def _positions(samples, minimum):
    ids = np.array([i for i, values in sorted(samples.items()) if len(values) >= minimum], dtype=int)
    points = np.array([np.median(samples[i], axis=0) for i in ids]).reshape(-1, 3)
    return ids, points


def _push(samples, ids, points):
    for index, point in zip(ids, points, strict=True):
        samples.setdefault(index, []).append(point)


def _updated(model, reading):
    start = time.perf_counter()
    updated = model.fork()
    updated.update(reading)
    return updated, (time.perf_counter() - start) * 1000


def _world_field(fit, displacement, deviation=None):
    if displacement is None:
        return None, None
    world = displacement @ fit.rotation.T
    if deviation is None:
        return world.tolist(), None
    # GUI uses the rotation-invariant RMS component dispersion.
    return world.tolist(), np.sqrt(np.mean(deviation ** 2, axis=1)).tolist()


class Session:
    """State keyed by material marker ID, acquisition event and current pose gauge."""

    def __init__(self, catalogue, arm, executor, *, event_sigma=EVENT_SIGMA,
                 backend: MechanicalBackend | None = None):
        self.catalogue = catalogue
        self.arm = arm
        self.executor = executor
        self.model = backend
        if backend is None and arm not in ("rigid", "geometry"):
            self.model = Posterior(catalogue, event_sigma, REST_SIGMA,
                                   independent=arm == "independent")
        self.future = None
        self.fit = None
        self.map = GeometricMap(catalogue.faces)
        self.rest_samples = {}
        self.rest = np.full((9, 3), np.nan)
        self.event_samples = {}
        self.event_count = 0
        self.last_geometry = None
        self.runtime_updates = []
        self.query = None
        self.last_event_status = "awaiting_rest"

    def _consume(self):
        if self.future is not None and self.future.done():
            self.model, elapsed = self.future.result()
            self.runtime_updates.append(elapsed)
            self.future = None
            self.last_event_status = ("model_mismatch" if self.model.best_rms > 3
                                      else "conditional_update")

    def _ready(self):
        return self.model is not None and (self.model.best_rms is None or self.model.best_rms <= 3)

    def _register(self):
        ids, rest = _positions(self.rest_samples, 4)
        self.rest[ids] = rest
        self.last_event_status = "insufficient_rest"
        if len(ids) >= 5:
            try:
                fit = rigid_fit(self.catalogue.coordinates[VISIBLE_NODES[ids]], rest)
            except ValueError:
                return
            if fit.rms_m <= .003:
                self.fit = fit
                self.last_event_status = "registered"

    def _forecast_query(self, load):
        result = dict(frame=load["frame"], load_id=load["load_id"], newtons=load["newtons"],
                      status="insufficient_rest", model_updates=0, displacement=None,
                      std_m=None, material=None)
        if self.fit is None:
            return result
        force = load["newtons"]
        field, deviation = None, None
        if self.arm == "rigid":
            field = np.zeros((144, 3))
            result["status"] = "zero_deformation"
        elif self.arm == "geometry":
            field = self.last_geometry
            result["status"] = "persistence" if field is not None else "no_prior_visual_state"
        elif force is None:
            result["status"] = "uncalibrated_load"
        elif force == 0.:
            field = np.zeros((144, 3))
            result["status"] = "zero_load"
        elif self.arm != "fixed" and len(self.model.observations) == 0:
            result["status"] = "no_admitted_mechanical_event"
        elif self._ready():
            field, deviation = self.model.forecast(load["load_id"], force)
            result.update(status="conditional_forecast", model_updates=len(self.model.observations),
                          material=self.model.diagnostics())
        else:
            result["status"] = "model_mismatch"
        result["displacement"], result["std_m"] = _world_field(self.fit, field, deviation)
        return result

    def step(self, frame, load):
        self._consume()
        # Seal the future-load forecast before the query frame's measurements are admitted.
        if load["phase"] == "query" and self.query is None:
            self.query = self._forecast_query(load)

        points = {t["id"]: t["xyz"] for t in frame["markers"]}
        ids = np.array(sorted(points), dtype=int)
        xyz = np.array(list(points[i] for i in ids)).reshape(-1, 3)
        phase = load["phase"]
        if phase == "rest":
            _push(self.rest_samples, ids, xyz)
            if load["end"]:
                self._register()
        fit = self.fit
        result = dict(registration_rms_m=None, observed_ids=[], observed_displacement=None,
                      measured_surface=None, estimated_displacement=None, std_m=None,
                      material=None, status=self.last_event_status)
        if fit is None:
            return result

        existing = np.isfinite(self.rest[ids, 0])
        ids, xyz = ids[existing], xyz[existing]
        observed = fit.to_material_vectors(xyz - self.rest[ids])
        geometry_field = self.map.extend(ids, observed)
        if phase != "query" and geometry_field is not None:
            self.last_geometry = geometry_field

        if phase == "excitation":
            if load["admit"]:
                _push(self.event_samples, ids, observed)
            if load["end"]:
                self.event_count += 1
                sample_ids, displacement = _positions(self.event_samples, 3)
                self.event_samples.clear()
                if self.model is not None and self.arm != "fixed":
                    if load["newtons"] is None:
                        self.last_event_status = "uncalibrated_load"
                    elif load["newtons"] == 0.:
                        self.last_event_status = "zero_load"
                    elif self.arm == "one_event" and self.event_count > 1:
                        self.last_event_status = "one_event_control"
                    elif len(sample_ids) < 4:
                        self.last_event_status = "insufficient_correspondences"
                    elif self.future is not None:
                        self.last_event_status = "worker_busy"
                    else:
                        reading = Observation(self.event_count, load["load_id"], load["newtons"],
                                              sample_ids, displacement)
                        self.future = self.executor.submit(_updated, self.model, reading)
                        self.last_event_status = "mechanics_pending"

        field = geometry_field
        deviation = None
        if self.arm == "rigid":
            field = np.zeros((144, 3))
        elif frame["valid"] and self._ready() and load["newtons"] is not None:
            predicted, deviation = self.model.forecast(load["load_id"], load["newtons"])
            field = predicted.copy()
            # Use current RGB-D for direct sites. Fuse with a prediction trained only on
            # completed events. Once the same event enters the posterior, avoid data reuse.
            assimilated = phase == "excitation" and any(
                o.load_id == load["load_id"] for o in self.model.observations
            )
            if assimilated or self.arm == "unfused":
                field[VISIBLE_NODES[ids]] = observed
            else:
                variance = deviation[VISIBLE_NODES[ids]] ** 2 + MODEL_FLOOR ** 2
                weight = variance / (variance + OBS_SIGMA ** 2)
                field[VISIBLE_NODES[ids]] += weight * (observed - field[VISIBLE_NODES[ids]])
        world, std = _world_field(fit, field, deviation)
        observed_world, _ = _world_field(fit, observed)
        result.update(registration_rms_m=fit.rms_m, observed_ids=ids.tolist(),
                      observed_displacement=observed_world, measured_surface=xyz.tolist(),
                      estimated_displacement=world, std_m=std, status=self.last_event_status)
        if self.model is not None and self.arm != "fixed":
            result["material"] = self.model.diagnostics()
        return result

    def export(self):
        self._consume()
        if self.fit is None:
            return None
        return dict(rest_m=self.fit.to_world(self.catalogue.coordinates).tolist(),
                    faces=self.catalogue.faces.tolist(), visible_nodes=VISIBLE_NODES.tolist(),
                    registration_rms_m=self.fit.rms_m, forecast=self.query,
                    mechanics_updates_ms=self.runtime_updates)


def track(native, sequence, count, deadlines=None):
    """Yield native output in acquisition order with bounded one-frame input."""
    process = subprocess.Popen([str(Path(native).resolve()), str(sequence), "--gated"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        for i in range(count):
            if deadlines is not None:
                deadline = deadlines[i]
                wait = deadline - time.perf_counter()
                if wait > .004:
                    time.sleep(wait - .004)
                # A short spin prevents coarse scheduler wakeups from delaying the
                # simulated acquisition clock. Native and viewer work is still timed.
                while time.perf_counter() < deadline:
                    pass
            arrival = time.perf_counter()
            process.stdin.write("frame\n")
            process.stdin.flush()
            raw = process.stdout.readline()
            if not raw:
                raise RuntimeError(f"native tracker ended at frame {i}")
            data = json.loads(raw)
            if data["frame"] != i:
                raise RuntimeError("RGB-D frame ordering violation")
            yield data, arrival
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("native tracker failed")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


def play(native, sequence, destination, catalogue=None, arm="rigid", paced=False,
         viewer_feed=False, *, backend_factory=None):
    loads = json.loads((sequence / "loads.json").read_text())
    image_rows = (sequence / "images.txt").read_text().splitlines()
    if not loads or len(loads) != len(image_rows):
        raise ValueError("image and load manifests must have the same nonzero length")
    timestamps = np.asarray([r["t_s"] for r in loads])
    if not np.isfinite(timestamps).all() or timestamps[0] != 0 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must begin at zero and increase")
    if [r["frame"] for r in loads] != list(range(len(loads))):
        raise ValueError("load messages must be synchronized in declared frame order")
    destination.mkdir()
    with ThreadPoolExecutor(max_workers=1) as pool, (destination / "frames.jsonl").open("x") as log:
        backend = backend_factory(catalogue) if backend_factory is not None else None
        session = Session(catalogue, arm, pool, backend=backend) if catalogue is not None else None
        start = time.perf_counter() + (.25 if paced else 0.)
        deadlines = [start + entry["t_s"] for entry in loads] if paced else None
        write_delays = []
        clock_offset = time.time_ns() / 1e6 - time.perf_counter() * 1000
        published = (False, False)
        for data, arrival in track(native, sequence, len(loads), deadlines):
            index = data["frame"]
            prepared = time.perf_counter()
            data["load"] = loads[index]
            if session is not None:
                data["state"] = session.step(data, loads[index])
                present = (session.fit is not None, session.query is not None)
                if viewer_feed and present != published:
                    path = destination / "preview.tmp"
                    path.write_text(json.dumps(session.export(), separators=(",", ":"),
                                               allow_nan=False))
                    path.replace(destination / "preview.json")
                    published = present
            if viewer_feed:
                scheduled = arrival if deadlines is None else deadlines[index]
                data["scheduled_epoch_ms"] = scheduled * 1000 + clock_offset
            data["transport_ms"] = max(0., (prepared - arrival) * 1000 -
                                       sum(data[k] for k in ("decode_ms", "tracking_ms", "optimization_ms", "mapping_ms")))
            data["fusion_ms"] = (time.perf_counter() - prepared) * 1000
            data["lateness_ms"] = 0. if deadlines is None else (arrival - deadlines[index]) * 1000
            data["service_ms"] = (time.perf_counter() - arrival) * 1000
            data["deadline_ms"] = data["service_ms"] + data["lateness_ms"]
            log.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
            log.flush()
            write_delays.append((time.perf_counter() - arrival) * 1000 - data["service_ms"])
        pool.shutdown(wait=True)
        wall_s = time.perf_counter() - start
        summary = session.export() if session is not None else {}
        summary = dict(summary or {}, arm=arm, paced=paced, wall_s=wall_s,
                       frames=len(loads), write_ms=write_delays,
                       preparation_s=catalogue.preparation_s if catalogue else None)
        final = destination / "session.tmp"
        final.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        final.replace(destination / "session.json")
