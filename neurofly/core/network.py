"""The simulation container and clock."""
from __future__ import annotations

import time
import zlib
from typing import Iterable, Optional

import numpy as np

from .monitors import Monitor
from .populations import Population
from .projections import Projection

__all__ = ["Network"]


class Network:
    """Clock-driven simulator for batched spiking circuits.

    Parameters
    ----------
    dt : time step in ms (default 0.1 ms, Brian2's default).
    batch : number of independent replicates simulated in parallel.
    seed : master seed.  Every population derives its own random stream from
        ``(seed, crc32(name))`` so adding monitors or unrelated populations does
        not perturb existing random streams.
    dtype : floating point type of state variables.

    One step executes, in order (Brian2 default schedule):
    integrate -> threshold -> transmit (delayed spikes / graded release are
    delivered) -> reset -> neuromodulators -> plasticity rules -> monitors.
    """

    def __init__(self, dt: float = 0.1, batch: int = 1, seed: int = 0, dtype=np.float64, name: str = "network"):
        if dt <= 0:
            raise ValueError("dt must be positive")
        if batch < 1:
            raise ValueError("batch must be >= 1")
        self.dt = float(dt)
        self.batch = int(batch)
        self.seed = int(seed)
        self.dtype = np.dtype(dtype)
        self.name = name
        self.populations: dict[str, Population] = {}
        self.projections: list[Projection] = []
        self.modulators: list = []
        self.rules: list = []
        self.monitors: list[Monitor] = []
        self.step_count = 0
        self._built = False
        self.learning_log: list[dict] = []
        self.wallclock = 0.0

    # ------------------------------------------------------------------ RNG
    def rng_for(self, key: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, zlib.crc32(key.encode("utf8"))])

    # ------------------------------------------------------------ building
    def add(self, obj):
        """Add a population, projection, modulator, plasticity rule or monitor."""
        from ..plasticity.modulators import Neuromodulator
        from ..plasticity.rules import PlasticityRule

        if isinstance(obj, Population):
            if obj.name in self.populations:
                raise ValueError(f"duplicate population name {obj.name!r}")
            self.populations[obj.name] = obj
        elif isinstance(obj, Projection):
            for p in (obj.pre, obj.post):
                if self.populations.get(p.name) is not p:
                    raise ValueError(f"population {p.name!r} must be added before its projections")
            self.projections.append(obj)
        elif isinstance(obj, Neuromodulator):
            self.modulators.append(obj)
        elif isinstance(obj, PlasticityRule):
            if obj.projection not in self.projections:
                raise ValueError("add the projection before its plasticity rule")
            obj.projection.rules.append(obj)
            self.rules.append(obj)
        elif isinstance(obj, Monitor):
            self.monitors.append(obj)
        else:
            raise TypeError(f"cannot add object of type {type(obj).__name__}")
        if self._built:
            self._bind(obj)
        return obj

    def connect(self, pre, post, pre_idx, post_idx, weights, **kw) -> Projection:
        return self.add(Projection(pre, post, pre_idx, post_idx, weights, **kw))

    def _bind(self, obj) -> None:
        obj.bind(self)

    def build(self) -> "Network":
        if self._built:
            return self
        for p in self.populations.values():
            p.bind(self)
        for pr in self.projections:
            pr.bind(self)
        for m in self.modulators:
            m.bind(self)
        for r in self.rules:
            r.bind(self)
        for mon in self.monitors:
            mon.bind(self)
        self._built = True
        return self

    # ------------------------------------------------------------- running
    @property
    def t(self) -> float:
        """Current simulated time in ms."""
        return self.step_count * self.dt

    def step(self) -> None:
        n = self.step_count
        pops = self.populations.values()
        for p in pops:
            p.integrate(n)
        for p in pops:
            p.threshold(n)
        for pr in self.projections:
            pr.transmit(n)
        for p in pops:
            p.reset()
        for m in self.modulators:
            m.update(n)
        for r in self.rules:
            r.step(n)
        for mon in self.monitors:
            mon.record(n)
        self.step_count += 1

    def run(self, duration: float, label: Optional[str] = None) -> None:
        """Advance the simulation by ``duration`` ms.

        If ``label`` is given, a learning-log entry summarising all synaptic
        changes made during this run segment is appended to ``learning_log``.
        """
        self.build()
        n_steps = int(round(duration / self.dt))
        t_start = self.t
        tic = time.perf_counter()
        for _ in range(n_steps):
            self.step()
        self.wallclock += time.perf_counter() - tic
        if label is not None:
            self.flush_learning_log(label, t_start, self.t)

    def flush_learning_log(self, label: str, t_start: float, t_end: float) -> None:
        for r in self.rules:
            entry = r.pop_summary()
            entry.update({"label": label, "t_start_ms": t_start, "t_end_ms": t_end})
            self.learning_log.append(entry)

    def reset_dynamics(self) -> None:
        """Reset membrane potentials, synaptic drives, buffers and plasticity traces.

        Weights are kept.  Used between trials to model an inter-trial
        interval long enough for all fast variables to decay; the step counter
        keeps running so time stamps stay unique.
        """
        self.build()
        for p in self.populations.values():
            p.reset_state()
        for pr in self.projections:
            pr.reset_state()
        for m in self.modulators:
            m.reset_state()
        for r in self.rules:
            r.reset_traces()

    def elapse(self, duration: float) -> None:
        """Let ``duration`` ms pass *without* activity (e.g. a retention interval).

        Fast state is reset; plasticity rules that model slow weight
        recovery/forgetting apply their exact decay over the interval.
        """
        self.build()
        self.reset_dynamics()
        for r in self.rules:
            r.elapse(duration)
        self.step_count += int(round(duration / self.dt))

    # ------------------------------------------------------------- weights
    def plastic_projections(self) -> list[Projection]:
        return [p for p in self.projections if p.plastic]

    def get_weights(self) -> dict[str, np.ndarray]:
        return {p.name: np.array(p.w, copy=True) for p in self.plastic_projections()}

    def set_weights(self, weights: dict[str, np.ndarray]) -> None:
        for p in self.plastic_projections():
            if p.name in weights:
                p.w[...] = weights[p.name]

    # ---------------------------------------------------------- reporting
    def summary(self) -> dict:
        self.build()
        return {
            "dt_ms": self.dt,
            "batch": self.batch,
            "seed": self.seed,
            "dtype": str(self.dtype),
            "populations": {
                name: {"type": type(p).__name__, "n": p.n, "params": _params_dict(p), "meta": p.meta}
                for name, p in self.populations.items()
            },
            "projections": [
                {
                    "name": pr.name, "pre": pr.pre.name, "post": pr.post.name, "n_syn": pr.n_syn,
                    "delay_ms": pr.delay, "channel": pr.post.channel_names[pr.ch], "plastic": pr.plastic,
                    "weight_mean": float(np.mean(pr.w0)) if pr.n_syn else 0.0,
                    "weight_sum": float(np.sum(pr.w0)), "meta": pr.meta,
                }
                for pr in self.projections
            ],
            "modulators": [m.describe() for m in self.modulators],
            "rules": [r.describe() for r in self.rules],
        }

    def __repr__(self) -> str:
        return (f"Network(dt={self.dt}, batch={self.batch}, populations={list(self.populations)}, "
                f"projections={len(self.projections)})")


def _params_dict(pop) -> dict:
    p = getattr(pop, "params", None)
    if p is None:
        return {}
    out = {}
    for k, v in vars(p).items():
        if isinstance(v, tuple):
            out[k] = [vars(c) if hasattr(c, "__dict__") else c for c in v]
        else:
            out[k] = v
    return out
