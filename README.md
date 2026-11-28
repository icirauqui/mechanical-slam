# Mechanical SLAM

Mechanical SLAM is a calibrated RGB-D research application for moving-camera mapping of a deformable tube. It maintains a rigid localization map and a material-coordinate surface state. Calibrated force events update a prepared mechanical model asynchronously. During short losses of static support, a predicted surface can constrain the camera pose. A held-out load request yields a conditional field on the surveyed surface, including its occluded sector. Both natural texture and the original tagged acquisition are supported.

## Quick Start

The release includes the source and two downloadable RGB-D replay cases.
A desktop session with OpenGL is required. Use a C++17 compiler, CMake
3.22 or later, OpenCV 4 or 5, Qt 6 Widgets and OpenGLWidgets, and VTK 9.2
or later built with Qt and OpenGL support. The commands below use macOS
arm64 and Homebrew. On other platforms, use equivalent development
packages and give CMake their prefixes if discovery needs help.

    brew install cmake opencv qt vtk python@3.12
    git clone --branch v0.1.0 --single-branch https://github.com/icirauqui/mechanical-slam.git
    cd mechanical-slam
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMSLAM_GUI=ON \
      -DCMAKE_PREFIX_PATH="$(brew --prefix qt);$(brew --prefix vtk);$(brew --prefix opencv)"
    cmake --build build --parallel 4
    ctest --test-dir build --output-on-failure

Download and verify the synthetic cases from the tagged release.

    mkdir demo
    (
      cd demo
      base=https://github.com/icirauqui/mechanical-slam/releases/download/v0.1.0
      asset=mechanical-slam-paper5-examples-v1.tar.gz
      curl -fsSLO "$base/$asset"
      curl -fsSLO "$base/$asset.sha256"
      shasum -a 256 -c "$asset.sha256"
      tar -xzf "$asset"
      shasum -a 256 -c CONTENTS.sha256
    )

Open either case. Close the first window before starting the second.

    build/mslam-viewer demo/examples/con-000 demo/examples/con-000
    build/mslam-viewer demo/examples/con-016 demo/examples/con-016

Advance to the last pair with the frame slider. Case `con-000` declares
the homogeneous model. Case `con-016` defers after the predictive score
of 7.52 exceeds the 1.50 cutoff. Toggle **Points**, **Rig reference**,
**Estimate**, and **No direct support** to inspect the layers.
The viewer displays the retained estimates and decision for each pair.
Use the following commands to exercise navigation, layers and camera
reset and export four screenshots per case.

    build/mslam-viewer demo/examples/con-000 demo/examples/con-000 --inspect inspect-con-000
    build/mslam-viewer demo/examples/con-016 demo/examples/con-016 --inspect inspect-con-016

See `demo/FORMATS.md` for replay formats and units. Each case includes
its provenance, and the archive includes a per-file checksum manifest. For the Python tests:

    python3.12 -m venv .venv
    .venv/bin/python -m pip install '.[active,experiment,test]'
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q

## Software, data, and citation

The RGB-D evaluation in *Revisiting Mechanical Hypotheses with Deformable
RGB-D Maps* used Mechanical SLAM commit
[`7e70517cc67b`](https://github.com/icirauqui/mechanical-slam/commit/7e70517cc67b0b69e8ebcf54eacf03ecb79364e6).
The native replay viewer used commit
[`e05b0121fca2`](https://github.com/icirauqui/mechanical-slam/commit/e05b0121fca22c0cc17adaa7089bcaa9c8738429),
which adds viewer features to the evaluated source. The tagged
[v0.1.0 release](https://github.com/icirauqui/mechanical-slam/releases/tag/v0.1.0)
packages that viewer and the tested inference source, with public
documentation, licensing, and a verified replay download.

- **Software and viewer examples** are hosted on the tagged GitHub release.
  Cite the software using [CITATION.cff](CITATION.cff).
- **The Hugging Face v1.0.0 companion** provides the original studies,
  source snapshots and numerical witness. [DOI](https://doi.org/10.57967/hf/11873)
- **The article attachments** supply the 288-episode validation records,
  frozen protocol, replay cases, and figure scripts.

Original software is [MIT](LICENSE). The replay data are CC BY 4.0.
See the [third-party notices](THIRD_PARTY_NOTICES.md).

## Build and test

Dependencies are a C++17 compiler, CMake 3.22+, OpenCV 4 or 5, and Python 3.12. The native desktop build also requires Qt 6 and a VTK build with Qt and OpenGL support. OpenCV 4.14 and 5.0 were exercised in the campaign and local replay respectively.

From this repository:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMSLAM_GUI=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[experiment,test]'
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

Use `-DMSLAM_GUI=OFF` for headless work. A real display session is needed for the native viewer. The Dockerfile supplies the headless dependencies and tests. Run `docker build -t mechanical-slam:local .` here and mount the research workspace at `/workspace` when preparing catalogues. The image frontend is `/opt/mechanical-slam/build/mslam-track`.

## Run a natural-texture sequence

From the parent research workspace with the second campaign assets restored:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=experiments/artifacts/paper5_c2_remote
sensor=$root/visual-data/v01/natural
model=$root/visual-mechanics/v01/sensor/response.npz
work=$(mktemp -d /tmp/mechanical-slam.XXXXXX)
mechanical-slam/.venv/bin/python -m mslam.coupled.online \
  mechanical-slam/build/mslam-track "$sensor" "$model" "$work/run" --arm coupled_motion
mechanical-slam/build/mslam-viewer "$work/run" "$sensor"
```

The optional `--gated` argument measures serial image-to-headless-estimate service. The viewer shows conditional regional modulus and uncertainty as well as the camera path, material support and archived query. The original tagged mode remains available for controlled comparisons.

## Run a tagged sequence

From the parent research workspace:

```sh
export OPENBLAS_NUM_THREADS=1
scene=experiments/artifacts/paper5_confirmation_20261125/data/scene_21
mechanical-slam/.venv/bin/mslam play \
  mechanical-slam/build/mslam-track "$scene/sensor" /tmp/mslam-demo-run \
  --workspace . --catalogue "$scene/catalogues/mixture.npz" \
  --arm mixture --paced
mechanical-slam/build/mslam-viewer /tmp/mslam-demo-run "$scene/sensor"
```

Choose a new output directory. To watch the estimator as frames arrive, also pass `--viewer-feed` to `play` and use **Follow run** from a visible desktop. The scripted alternative is `mslam-viewer --follow OUTPUT SENSOR NEW_TIMING.csv`. Pass `--capture NEW_DIRECTORY` after the completed replay and sequence paths to export a sequence of native screenshots. Headless inference never requires a viewer.

Prepare the catalogue for a new surveyed tube with `mslam prepare WORKSPACE REST_SURVEY.npz NEW_BANK_DIR`. Preparation imports the original Paper 3 solver, graph checkpoint and contrast parameterization from the workspace. The C++ tracker can consume an RGB-D sequence without a catalogue for static localization. The protocol and formats are documented in [interfaces.md](interfaces.md). The workspace's Paper 5 reproduction directory contains the pinned campaign and a verification route.

## Code layout

| Module | Responsibility |
| --- | --- |
| `src/frontend.cpp` | RGB-D backprojection, rigid ORB landmarks, PnP, recoverable tracking loss and optical material tags |
| `src/main.cpp` | Recorded acquisition and bounded native frame transport |
| `src/natural.cpp` | Bidirectional optical flow and affine reference patch tracking |
| `python/mslam/paper3.py` | Frozen Paper 3 adapter, FEM and graph preparation, compact response basis |
| `python/mslam/physics.py` | Metric rest registration, geometric extension, replaceable mechanical backend and conditional moments |
| `python/mslam/stream.py` | Ordered session, support masks, synchronized events, asynchronous commit and export |
| `python/mslam/coupled/` | Natural acquisition replay, mechanical pose feedback, regional inference, intervention scores and physical force adapter |
| `app/main.cpp` | Native Qt/VTK camera, trajectory, deformation, uncertainty and playback |
| Workspace `experiments/paper5_rgbd_20261125/` | Simulator, fair replay, blind evaluator, external control, timing and figures |

The rig needs initial static visual support, an approximate surveyed reference, metric depth and characterized loading and supports. Mechanical predictions on unsampled nodes are conditional. This release tests local pose recovery and surveyed geometry refinement. It retains prepared topology and does not implement hardware-specific camera drivers. The interchangeable backend interface allows later estimators to receive the same measured events.

## Mechanically informed acquisition

The active research front end uses paired unloaded and loaded RGB-D, rigid fixture registration, and a barycentric surface atlas. The mechanical backend marginalizes shared pose, depth, and calibrated-force modes. Policies select a view and characterized load before its images are rendered. A native replay displays the completed choices and their estimated forecast variance.

Install the optional `active` dependencies with the existing environment. The workspace guide in `docs/paper_5/reproduction/CAMPAIGN3.md` contains the acquisition, scoring, and viewer commands and the scope of the validated rig. The closed-loop driver needs the workspace's prepared operators and synthetic instrument. The application still accepts the first and second campaign replay formats.

The continuous coupled replay also accepts `--events ordered` for deterministic offline inference or `--events queued` for an interactive fit that retains every admitted event. With either mode, `posterior_frame` records the input prefix underlying the committed state. The `coupled_covariance` and `fixed_covariance` arms propagate predictive shape covariance into local pose recovery.

## Mechanical information in RGB-D observations

The active module can rank candidate view and load measurements by the
variance reduction of the material-induced hidden response. The exhaustive
fixed one-transition planner provides a deterministic baseline for a six-view
rig with a 60 degree angular budget. A frozen observation projector in
mslam.information preserves the relative likelihood of the calibrated
mechanical model even when a visual denoiser changes its proposed surface
displacements. The protected output is conditional on the input
correspondences, the declared observation covariance and the prepared elastic
family. Preserve the original observation for compatibility monitoring.

The optional mslam.spatial adapter uses the Paper 4 SpatialInference API at
revision 9d0f3cc73dff000fdc0efbf485818316ca45c9a3. Its input is the same metric
paired displacement and barycentric readout used by the existing backend.
Install or expose the pinned sequential_mechanics API separately. The
classical default stays selectable. When present in the replay schema, the
native viewer displays an incremental surface and a measured sensitivity
layer. That layer is local, normalized per event and distinct from the
regional modulus and uncertainty layers.

## Compact mechanical replay and diagnostics

Run mslam.active.pairs with --backend compressed to keep exact mechanical
coordinates and a raw complement energy for each registered event. Events
also expose the ambient dimension and the optional signed survey-rival
readout. Supply --rivals FILE.npz with fields_m shaped as load, vertex,
component, alternative. The diagnostic Gaussian tail is conditional and
explicitly marked as uncalibrated by the replay command. Use independently
calibrated thresholds for operational model assessment. Retain original
observations whenever revising correspondence, geometry, or model families.

The classical dense backend is available for paired comparisons.
mslam.active.epistemic contains the sequential Gaussian mixture and bounded
view/load/gauge planners used in the research harness. The native viewer
shows the number of preserved mechanical coordinates, raw complement
magnitude and acquisition reason when the replay supplies them.

### Model revision during replay

The paired RGB-D loader can report interval bounds on the log likelihood ratio
of declared rival mean fields under the same fixed visual whitening. Supply
`--rivals RIVALS.npz --revision-reads 2` to `python -m mslam.active.pairs`.
The rival file contains `fields_m` ordered by load, vertex, component and rival.
The integer is the maximum number of raw archive reads per rival and
diagnostic. With zero, only compact evidence is stored. With a positive budget
the replay writes a separate raw-whitened archive, and `events.jsonl` records
intervals, certified signs or unresolved decisions, and read counts. The Qt/VTK
viewer displays these values when supplied in a replay frame's adequacy record.

The linearized joint estimator in `mslam.coupled.linear` couples mechanics,
reference and camera perturbations with explicitly independent observation
factors. `mslam.active.loss_design` compares a two-observation finite belief
policy against exhaustive fixed design. Their qualification is
a controlled beam experiment. The existing native camera pipeline and
replaceable nonlinear mechanics retain their existing interfaces.

### Revision with uncertain response strength

Add --revision-amplitude-sd 0.35 to marginalize one Gaussian multiplier
shared across all packets for each declared rival field. The prior
location is one. Add --revision-amplitude-nonnegative if the sign of the
response is physically specified. The interval then bounds a Bayes factor
against the declared baseline. Unit-amplitude likelihood ratios remain the
default. Raw reads are counted per emitted comparison and rival. Repeated
diagnostics can reread the same packet, so these counts are distinct from
distinct whole-session I/O. Fixed whitening, the same measurement support
and the declared baseline are part of the calculation.

mslam.active.gaussian_design implements a two-slot class-decision planner
with shared Gaussian nuisance coordinates and an explicit cost for an
unresolved model. It compares contingent choices with an exhaustive list
of feasible fixed sequences. Run the complete simulated RGB-D loop from
the parent workspace using the independent Paper 5 reproduction guide.
The real camera and the virtual fixture use different acquisition sources.
