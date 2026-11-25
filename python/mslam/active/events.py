"""Versioned mechanical updates with deterministic and interactive service modes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic
from typing import Any


@dataclass(frozen=True)
class Snapshot:
    observation: int
    estimate: Any
    completed_s: float


class Updates:
    """Keep accepted observations in order and expose their last completed snapshot.

    Interactive mode can coalesce computations because each solve receives the
    complete accepted prefix. At a scientific event barrier, drain() solves and
    returns exactly the prefix accepted before that barrier.
    """

    def __init__(self, fit):
        self.fit = fit
        self.packets = []
        self.latest = Snapshot(-1, fit(()), monotonic())
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.inflight = None
        self.submitted = -1
        self.closed = False

    def admit(self, event, packet):
        if self.closed:
            raise RuntimeError("mechanical updates are closed")
        if self.packets and event <= self.packets[-1][0]:
            raise ValueError("mechanical events must have strictly increasing IDs")
        self.packets.append((event, packet))
        self.poll()

    def poll(self):
        if self.inflight is not None and self.inflight.done():
            self.latest = self.inflight.result()
            self.inflight = None
        if self.inflight is None and self.packets and self.packets[-1][0] > self.submitted:
            self.submitted = self.packets[-1][0]
            prefix = tuple(p for _, p in self.packets)

            def solve(event, observations):
                estimate = self.fit(observations)
                return Snapshot(event, estimate, monotonic())

            self.inflight = self.worker.submit(solve, self.submitted, prefix)
        return self.latest

    def drain(self):
        snapshot = self.poll()
        while self.inflight is not None:
            self.inflight.result()
            snapshot = self.poll()
        return snapshot

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _, __):
        try:
            if exc_type is None:
                self.drain()
        finally:
            self.closed = True
            self.worker.shutdown(cancel_futures=exc_type is not None)
