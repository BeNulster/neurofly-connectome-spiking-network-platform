"""Deterministic parallel execution of independent simulation chunks.

Each chunk carries its own seed in its configuration, so results do not depend
on the number of workers or on scheduling order.  Workers are separate
processes (one NumPy thread each); results are returned in submission order.
"""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Sequence


def _init_worker():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def parallel_map(fn: Callable, items: Sequence, workers: int | None = None) -> list:
    """``[fn(x) for x in items]`` computed in up to ``workers`` processes (order preserved)."""
    items = list(items)
    workers = workers or min(len(items), os.cpu_count() or 1)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    # 'spawn' avoids forking a process that may hold threads (unsafe on POSIX)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, mp_context=ctx) as ex:
        return list(ex.map(fn, items))
