# Input and output interfaces

## Registered RGB-D sequence

A sequence directory contains the following files.

- `camera.json` gives pinhole `fx, fy, cx, cy`, `depth_unit_m`, `rigid_min_m`, `rigid_max_m` and optional marker bounds in metres and a `palette_bgr`. Depth is axial and registered to rectified color. Palette positions define material marker IDs.
- `images.txt` lists one relative RGB path and one uint16 depth PNG path per frame, separated by whitespace. Paths in this file contain no spaces.
- `loads.json` contains one ordered object per frame. `frame` is zero-based and `t_s` starts at 0 and increases. A dynamic session uses `phase` (`rest`, `excitation` or `query`), `load_id`, `newtons`, `admit` and `end`. Load IDs 0–6 are calibration forces and 7–10 are held-out query forces. `newtons: null` means uncalibrated force. `end` commits the prefix or plateau and `admit` marks plateau images.
- `rest_survey.npz` gives `centerline`, `frame_right`, `frame_up`, `base_radius`, `thickness`, `E`, `nu` in SI conventions defined by Paper 3. Sample nine rings with 16 angles. Palette IDs select rings 2, 4 and 6, then angles 0, 2 and 14, in that order.

## Native and session outputs

`mslam-track` returns one line of JSON per input with a validity flag, diagnostics, world-to-camera rotation, camera position, visible tag IDs and positions and any new static landmarks. The world frame is the initial admitted camera. Failed tracking has no pose or frame-tag positions. `mslam play` adds the known loads and mechanical state to `frames.jsonl`, with timing in ms. `session.json` holds the registered surveyed grid, its faces, the query forecast and final receipts. The optional `preview.json` updates atomically at registration and the first query for a following viewer.

Mechanical fields are SI displacements, ordered by ring then angle, from the surveyed rest surface. Observed displacement has its own tag identities and subtracts per-tag measured rest. A fused field includes estimates on the unmeasured lattice. `std_m` is the RMS component model SD, not a metrology error bar. `ratio_interval` is a conditional central interval and `informative` is a gate with an explicit precision criterion. A null field or invalid pose is an abstention. The scientific replay archives all requests, including failed tracking.

## Replacing the mechanical backend

The backend receives `Observation(event, load_id, newtons, ids, displacement_m)` in a tracked material frame. It implements `MechanicalBackend`, which declares `update`, `forecast`,
`diagnostics`, `fork`, the committed observations and the best fit RMS.
Supply `backend_factory` to `play` to construct a backend for the session's
catalogue. The calibrated stage and output formats remain available to future
backends. An update can be computed off the frame thread with a copy-on-commit snapshot. A replacement should preserve event ordering, reject duplicates, expose modeled nuisance variables and record whether estimates are data-supported or conditional. The current worker is bounded to one submitted update and records busy-event abstention. Cached responses are scoped to a specific survey, material law, force catalogue and clamps. A new configuration requires a new cache; a deformation of the existing surface changes current state without silently changing the reference.

## Natural texture and reciprocal pose feedback

`mslam-track SENSOR --natural` keeps the registered RGB-D input format and returns a `natural` array of initial material IDs, image coordinates, local camera-space points and photometric standard deviations in pixels. The sequential-flow control uses `--natural-flow`. Both use the object depth band configured by `marker_min_m` and `marker_max_m` in `camera.json`. Natural tracks are separate from static landmarks. Material observations do not determine the metric gauge.

The regional replay entry point is `python -m mslam.coupled.online TRACKER SENSOR RESPONSE OUTPUT`. Its additional sensor files and keys are:

- `camera.json` also contains `fixture_translation_m` (three components in the first camera frame) and optional `measured_depth_sd_m`.
- `loads_advanced.json` contains `frame`, `t_s`, `action`, `event`, `admit`, `end`, `rest`, `query`, `newtons` and `force_scale`. The scale is referenced to the response bank's positive plateau amplitude, which is known for the requested action. Null force abstains. The physical adapter reads calibrated vector samples and rejects excessive offset or orthogonal force.
- `response.npz` stores `rest` (144 surface samples by 3), `faces` (triangles), `base` (thickness by action by 144 by 3), `jac` and `hess` (first and second derivatives with respect to four log-modulus ratios), `factors`, `amplitude` and `preparation_s`. Displacement components are in meters. Changing support, material law, load basis or mesh requires a new bank.

`--arm coupled_motion` enables a camera prior during mechanical shape feedback. `frames.jsonl` records localization source and observed track IDs. `session.json` records counts of admitted packets and busy-event abstentions, the refined canonical map, region labels, and the frozen held-out query. A backend is replaceable by passing a `backend_factory` keyword to `online.process`; it receives the response, control switches and nuisance scales. It exposes the response `order` and implements `fit(packets) -> Estimate`. Inputs are chronological, material-coordinate `Packet` objects. A result snapshot supplies regional mean/covariance, thickness weights, diagnostics and `forecast(response, actions, order)`. No offline truth is part of the contract. Conditional query uncertainties and quantities unavailable to the estimator are represented explicitly as null.

## Paired fixture acquisition and event queues

Run `python -m mslam.active.pairs MANIFEST RESPONSE OUTPUT` for captured pairs from a calibrated fixture. It accepts two rectified RGB frames and two registered axial uint16 depth frames per accepted candidate. JSON camera keys are `fx`, `fy`, `cx`, `cy`, `depth_unit_m`, and `boards`. The latter maps string-valued view IDs to ordered 12-by-3 surveyed world coordinates, matching `mslam.active.camera.SENSOR_COLORS`. The optical tracker expects frame depths in the chamber object band of 0.40–0.77 m. Each event independently estimates reference and loaded pose from the rigid fixture.

`events` is an ordered list containing `id`, `view`, `action`, `force_scale`, `rest_rgb`, `rest_depth`, `loaded_rgb` and `loaded_depth`. The image paths are relative to the manifest. Use `null` force scale to archive an unavailable synchronized force without committing an event. `query` contains the requested characterized `action` and `force_scale` and requires no query image. Output includes event logging, the immutable forecast's last accepted event ID, current canonical coordinates and the conditional predicted displacement. The modulus stays conditional on the measured force, reference and fixture model.

In continuous replay with `ordered` mode a frame following a mechanical plateau sees the same accepted prefix regardless of worker scheduling. In `queued` mode the worker can skip fitting an intermediate prefix but includes all its observations in the next latest prefix. Provenance reports the latest frame committed to mechanical inference rather than assigning every pose update the latest image timestamp. The legacy mode remains the baseline.
