"""Preparation and inference adapters for the pinned Paper 3 research executable."""

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np

ARMS = ("fixed", "fine", "anchored", "graph", "mixture")


def use_workspace(workspace: Path):
    for path in (
        workspace / "third_party/continuum-fem/src",
        workspace / "experiments/paper3_hidden_wall_20261123",
    ):
        if not path.is_dir():
            raise FileNotFoundError(path)
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def prepare(workspace, geometry, destination, arms=ARMS):
    use_workspace(workspace)
    from d_fem import make_mesh, solve, states
    from surrogate import WEIGHTS, model

    if any(arm not in ARMS for arm in arms):
        raise ValueError("unknown preparation arm")
    destination.mkdir()
    with np.load(geometry, allow_pickle=False) as src:
        g = dict(src)
    thickness = float(g["thickness"])
    candidates = np.asarray(states())
    nodes, _, _, _, faces, _ = make_mesh(g, 8, thickness)

    def store(arm, variants, scales, elapsed, checks):
        with (destination / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(stream, coordinates=nodes[1::2], faces=faces, fields=variants,
                                thickness_factors=scales, preparation_s=elapsed,
                                max_equilibrium_residual=max(checks))

    start = time.perf_counter()
    anchor, _, quality = solve(g, 16, thickness, candidates[:1])
    anchor_s = time.perf_counter() - start
    anchor_q = quality["max_residual"]
    if "fixed" in arms:
        store("fixed", anchor[None], [1.], anchor_s, [anchor_q])
    if "fine" in arms:
        start = time.perf_counter()
        fields, _, quality = solve(g, 16, thickness, candidates)
        store("fine", fields[None], [1.], time.perf_counter() - start,
              [quality["max_residual"]])

    if set(arms).intersection(("anchored", "graph", "mixture")):
        start = time.perf_counter()
        coarse, _, quality = solve(g, 8, thickness, candidates)
        coarse_s = time.perf_counter() - start
        coarse_q = quality["max_residual"]
        start = time.perf_counter()
        anchored = model(g, coarse, candidates, anchor[0], "anchored", WEIGHTS)
        anchored_s = time.perf_counter() - start
        if "anchored" in arms:
            store("anchored", anchored[None], [1.], anchor_s + coarse_s + anchored_s,
                  [anchor_q, coarse_q])
        if "graph" in arms:
            start = time.perf_counter()
            graph = model(g, coarse, candidates, anchor[0], "graph", WEIGHTS)
            store("graph", graph[None], [1.], anchor_s + coarse_s + time.perf_counter() - start,
                  [anchor_q, coarse_q])
        if "mixture" in arms:
            start = time.perf_counter()
            variants = [anchored]
            checks = [anchor_q, coarse_q]
            for factor in (.88, 1.12):
                t = thickness * factor
                low, _, coarse_q = solve(g, 8, t, candidates)
                ref, _, fine_q = solve(g, 16, t, candidates[:1])
                variants.append(model(g, low, candidates, ref[0], "anchored", WEIGHTS))
                checks.extend((coarse_q["max_residual"], fine_q["max_residual"]))
            store("mixture", variants, [1., .88, 1.12],
                  anchor_s + coarse_s + anchored_s + time.perf_counter() - start, checks)


@dataclass(frozen=True)
class Catalogue:
    coordinates: np.ndarray
    faces: np.ndarray
    anchor: np.ndarray     # references, nodes, xyz, load
    basis: np.ndarray      # references, patch sites, nodes, xyz, load
    coefficients: np.ndarray
    ratios: np.ndarray
    sites: np.ndarray
    logprior: np.ndarray
    factors: np.ndarray
    preparation_s: float

    @classmethod
    def read(cls, path):
        from contrast import continuous

        visible = np.array([i * 16 + j for i in (2, 4, 6) for j in (0, 2, 14)])
        with np.load(path, allow_pickle=False) as file:
            coordinates, faces, fields = (file[key] for key in ("coordinates", "faces", "fields"))
            factors, seconds = file["thickness_factors"], float(file["preparation_s"])
        if fields.shape[1:] not in ((17, 144, 3, 11), (1, 144, 3, 11)):
            raise ValueError("invalid Paper 3 catalogue shape")
        if coordinates.shape != (144, 3) or not np.isfinite(fields).all():
            raise ValueError("invalid Paper 3 coordinates or response")
        if fields.shape[1] == 1:
            return cls(coordinates, faces, fields[:, 0], np.zeros((len(fields), 8, 144, 3, 11)),
                       np.zeros((len(fields), 1, 8)), np.ones(1), -np.ones(1, int),
                       np.zeros(1), factors, seconds)
        entries = [continuous(f, visible) for f in fields]
        _, _, ratios, sites, logprior, _ = entries[0]
        return cls(coordinates, faces, fields[:, 0], np.stack([e[5] for e in entries]),
                   np.stack([e[1] for e in entries]), ratios, sites, logprior, factors, seconds)

    def candidates(self, load_id, nodes):
        anchors = self.anchor[..., load_id][:, nodes, :]
        basis = self.basis[..., load_id][:, :, nodes, :]
        return anchors[:, None] + np.einsum("rsi,rijk->rsjk", self.coefficients, basis)
