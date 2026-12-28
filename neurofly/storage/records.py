"""Reproducible run records.

Every experiment run writes a self-describing directory::

    runs/<UTC time>_<experiment>_<config hash>/
        config.json        full configuration (including seeds)
        environment.json   Python/NumPy/SciPy versions, platform, git commit, dataset checksums
        provenance.json    biological-vs-artificial ledger of all circuit components
        metrics.json       numbers reported in the docs (no number is reported that is not here)
        arrays.npz         raw per-replicate results
        learning_log.json  every labelled plasticity segment with summed weight changes
        figures/*.png
        log.txt
        MANIFEST.json      sha256 of every file above
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "as_dict"):
        return o.as_dict()
    if hasattr(o, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(o)
    return repr(o)


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_jsonable))


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=_jsonable).encode()).hexdigest()[:8]


def environment_info(repo: Path | None = None) -> dict:
    import scipy

    info = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        import neurofly
        info["neurofly"] = neurofly.__version__
    except Exception:  # pragma: no cover
        pass
    repo = repo or Path(__file__).resolve().parents[2]
    try:
        info["git_commit"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                            text=True, check=True).stdout.strip()
        info["git_dirty"] = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                                                capture_output=True, text=True).stdout.strip())
    except Exception:
        info["git_commit"] = None
    return info


class RunRecord:
    def __init__(self, experiment: str, config: dict, root: str | Path | None = None):
        root = Path(root) if root else Path(__file__).resolve().parents[2] / "runs"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.dir = root / f"{stamp}_{experiment}_{config_hash(config)}"
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.config = config
        dump_json(config, self.dir / "config.json")
        dump_json(environment_info(), self.dir / "environment.json")
        self._log = open(self.dir / "log.txt", "a")

    def log(self, msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    def save_json(self, name: str, obj) -> Path:
        p = self.dir / name
        dump_json(obj, p)
        return p

    def save_arrays(self, **arrays) -> Path:
        p = self.dir / "arrays.npz"
        np.savez_compressed(p, **arrays)
        return p

    def save_figure(self, fig, name: str, dpi: int = 160) -> Path:
        p = self.dir / "figures" / f"{name}.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        return p

    def finalize(self) -> Path:
        self._log.close()
        manifest = {}
        for f in sorted(self.dir.rglob("*")):
            if f.is_file() and f.name != "MANIFEST.json":
                manifest[str(f.relative_to(self.dir))] = hashlib.sha256(f.read_bytes()).hexdigest()
        dump_json(manifest, self.dir / "MANIFEST.json")
        return self.dir
