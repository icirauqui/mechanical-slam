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
