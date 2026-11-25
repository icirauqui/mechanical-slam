FROM python:3.12.14-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake g++ libopencv-dev ninja-build \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    numpy==2.2.6 scipy==1.16.1 pillow==13.0.0 pytest==9.2.0

COPY . /opt/mechanical-slam/src
ENV PYTHONPATH=/opt/mechanical-slam/src/python \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN cmake -S /opt/mechanical-slam/src -B /opt/mechanical-slam/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DMSLAM_GUI=OFF \
    && cmake --build /opt/mechanical-slam/build \
    && ctest --test-dir /opt/mechanical-slam/build --output-on-failure \
    && python -m pytest -q /opt/mechanical-slam/src/tests

WORKDIR /workspace
CMD ["python", "-m", "mslam.cli", "--help"]
