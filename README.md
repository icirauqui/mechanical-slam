# Mechanical SLAM

Mechanical SLAM is a calibrated RGB-D research application for moving-camera mapping of a tagged deformable tube. It maintains a rigid localization map and a separate material-coordinate surface state. Calibrated force events update a prepared mechanical model asynchronously. A holdout load request yields a conditional field on the surveyed surface, including its occluded sector.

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

## Run a retained sequence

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
| `python/mslam/paper3.py` | Frozen Paper 3 adapter, FEM and graph preparation, compact response basis |
| `python/mslam/physics.py` | Metric rest registration, geometric extension, replaceable mechanical backend and conditional moments |
| `python/mslam/stream.py` | Ordered session, support masks, synchronized events, asynchronous commit and export |
| `app/main.cpp` | Native Qt/VTK camera, trajectory, deformation, uncertainty and playback |
| Workspace `experiments/paper5_rgbd_20261125/` | Simulator, fair replay, blind evaluator, external control, timing and figures |

The rig needs static visual support, a surveyed reference, optical tag identity, metric depth and known loading and support. Mechanical predictions on unsampled nodes are conditional. Calibrated camera drivers, general unmarked tracking, changing mechanical topology and joint mechanical pose optimization need additional development and validation. The interchangeable backend interface allows later estimators to receive the same measured events.
