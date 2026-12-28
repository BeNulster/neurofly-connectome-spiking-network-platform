"""FlyWire connectome access: build and load a mushroom-body subset.

Sources (FlyWire public release 783; data licence CC BY-NC 4.0):

* neuron annotations: ``Supplemental_file1_neuron_annotations.tsv`` from
  github.com/flyconnectome/flywire_annotations (Schlegel et al. 2024 and
  later updates; cite as listed in that repository);
* synapse-count connectivity: ``Connectivity_783.parquet`` from
  github.com/philshiu/Drosophila_brain_model (Shiu et al. 2024), one row per
  connected neuron pair with its synapse count and the sign derived from the
  predicted neurotransmitter (Eckstein et al. 2024): +1 for acetylcholine and
  other non-inhibitory transmitters, -1 for GABA and glutamate.

The builder extracts the mushroom body of one hemisphere: all Kenyon cells
(KCs), the APL and DPM neurons, every antennal-lobe projection neuron (PN) and
visual projection neuron (VPN) presynaptic to those KCs, every MBON receiving
KC input, and all dopaminergic neurons (DANs) of that side, together with all
connections among them.  Nothing is invented: neurons, synapse counts and
signs are copied, and the provenance file records source commits and file
checksums so the subset can be regenerated and audited.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ANN_COLS = ["root_id", "super_class", "cell_class", "cell_sub_class", "cell_type", "hemibrain_type", "side",
            "top_nt", "top_nt_conf", "known_nt", "known_nt_source", "pos_x", "pos_y", "pos_z",
            "soma_x", "soma_y", "soma_z"]
VOXEL_NM = np.array([4.0, 4.0, 40.0])  # FlyWire coordinates are in 4x4x40 nm voxels

LICENSE_TEXT = """# Data licence and attribution

The files in this directory are a *derived subset* of the FlyWire whole-brain
connectome, public release 783.

* FlyWire public release data are made available under the
  **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**
  licence (https://flywire.ai/guidelines). Use of this subset is subject to
  the same terms: non-commercial use, with attribution.
* Connectivity (synapse counts, sign) was taken from the table distributed with
  Shiu et al. (2024), Nature 634:210-219 (github.com/philshiu/Drosophila_brain_model, MIT-licensed code).
* Cell annotations come from github.com/flyconnectome/flywire_annotations.

Please cite, when using these data:
Dorkenwald et al. (2024) Nature 634:124-138; Schlegel et al. (2024) Nature 634:139-152;
Matsliah et al. (2024) Nature; Berg et al. (2026) Cell; Tastekin et al. (2026) Cell
(as requested by the annotation repository for versions >= 3.2.0);
Eckstein et al. (2024) Cell (neurotransmitter predictions); Shiu et al. (2024) Nature.
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except Exception:
        return None


def build_mb_dataset(annotations_tsv: str | Path, connectivity_parquet: str | Path, out_dir: str | Path,
                     side: str = "right", min_kc_syn_mbon: int = 10) -> dict:
    """Extract the mushroom-body subset of one hemisphere and write it to ``out_dir``.

    Returns the summary dictionary (also written as ``summary.json``).
    """
    annotations_tsv, connectivity_parquet, out_dir = map(Path, (annotations_tsv, connectivity_parquet, out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(annotations_tsv, sep="\t", usecols=ANN_COLS, low_memory=False).set_index("root_id")
    con = pd.read_parquet(connectivity_parquet,
                          columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"])
    con.columns = ["pre", "post", "n_syn", "sign_nt"]

    S = ann[ann.side == side]
    kc = S.index[S.cell_class == "Kenyon_Cell"]
    apl = S.index[S.cell_type == "APL"]
    dpm = S.index[S.cell_type == "DPM"]
    dan = S.index[S.cell_class == "DAN"]
    if len(apl) != 1:
        raise RuntimeError(f"expected exactly one APL on side {side}, found {len(apl)}")

    to_kc = con[con.post.isin(kc)]
    pre_kc = to_kc.groupby("pre").n_syn.sum()
    pre_cls = ann.cell_class.reindex(pre_kc.index)
    pre_super = ann.super_class.reindex(pre_kc.index)
    pn = pre_kc.index[pre_cls.values == "ALPN"]
    vpn = pre_kc.index[(pre_super.values == "visual_projection")]
    from_kc = con[con.pre.isin(kc)]
    kc_to_mbon = from_kc[from_kc.post.map(ann.cell_class) == "MBON"].groupby("post").n_syn.sum()
    mbon = kc_to_mbon.index[kc_to_mbon.values >= min_kc_syn_mbon]

    groups = [("PN", pn), ("VPN", vpn), ("KC", kc), ("APL", apl), ("DPM", dpm), ("MBON", mbon), ("DAN", dan)]
    rows = []
    for pop, ids in groups:
        sub = ann.loc[list(ids)].copy()
        sub["population"] = pop
        rows.append(sub)
    neurons = pd.concat(rows)
    if neurons.index.duplicated().any():
        dup = neurons.index[neurons.index.duplicated()].tolist()[:5]
        raise RuntimeError(f"neurons assigned to more than one population, e.g. {dup}")
    for ax, k in zip("xyz", range(3)):
        neurons[f"soma_{ax}_um"] = neurons[f"soma_{ax}"] * VOXEL_NM[k] / 1000.0
        neurons[f"pos_{ax}_um"] = neurons[f"pos_{ax}"] * VOXEL_NM[k] / 1000.0
    neurons = neurons.reset_index()
    order = {p: k for k, (p, _) in enumerate(groups)}
    neurons = neurons.sort_values(["population", "cell_type", "root_id"],
                                  key=lambda s: s.map(order) if s.name == "population" else s)
    neurons = neurons.reset_index(drop=True)

    ids = set(neurons.root_id)
    edges = con[con.pre.isin(ids) & con.post.isin(ids)].copy()
    pop_of = neurons.set_index("root_id").population
    edges["pre_pop"] = edges.pre.map(pop_of)
    edges["post_pop"] = edges.post.map(pop_of)
    edges = edges.sort_values(["pre", "post"]).reset_index(drop=True)

    neurons.to_csv(out_dir / "neurons.csv", index=False)
    edges.to_csv(out_dir / "edges.csv.gz", index=False, compression="gzip")

    # ------------------------------------------------------------- summary
    pn_kc = to_kc[to_kc.pre.isin(pn)]
    inputs_per_kc = pn_kc.groupby("post").size().reindex(kc, fill_value=0)
    total_in = to_kc.n_syn.sum()
    in_by_class = (to_kc.assign(c=to_kc.pre.map(ann.cell_class).fillna("unannotated"))
                   .groupby("c").n_syn.sum().sort_values(ascending=False))
    kc_nt = ann.loc[kc]
    d2m = edges[(edges.pre_pop == "DAN") & (edges.post_pop == "MBON")]
    ct = neurons.set_index("root_id").cell_type
    comp = {}
    for mt, g in d2m.assign(dt=d2m.pre.map(ct), mt=d2m.post.map(ct)).groupby("mt"):
        by = g.groupby("dt").n_syn.sum().sort_values(ascending=False)
        comp[mt] = {"top_dan_type": by.index[0], "fraction": round(float(by.iloc[0] / by.sum()), 3),
                    "total_dan_synapses": int(by.sum())}
    summary = {
        "side": side,
        "counts": {p: int((neurons.population == p).sum()) for p, _ in groups},
        "n_edges": int(len(edges)),
        "n_synapses": int(edges.n_syn.sum()),
        "pn_inputs_per_kc": {"mean": float(inputs_per_kc.mean()), "sd": float(inputs_per_kc.std()),
                             "median": float(inputs_per_kc.median()),
                             "fraction_without_pn_input": float((inputs_per_kc == 0).mean())},
        "kc_input_fraction_by_presynaptic_class": {k: round(float(v / total_in), 4) for k, v in
                                                   in_by_class.head(8).items()},
        "kc_predicted_top_nt": kc_nt.top_nt.value_counts().to_dict(),
        "kc_known_nt": kc_nt.known_nt.value_counts().to_dict(),
        "kc_types": kc_nt.cell_type.value_counts().to_dict(),
        "mbon_dan_compartments_from_dan_to_mbon_synapses": comp,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    prov = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "flywire_release": 783,
        "data_license": "CC BY-NC 4.0 (FlyWire public release)",
        "sources": {
            "annotations": {"file": annotations_tsv.name, "sha256": _sha256(annotations_tsv),
                            "repo": "https://github.com/flyconnectome/flywire_annotations",
                            "commit": _git_commit(annotations_tsv.parent)},
            "connectivity": {"file": connectivity_parquet.name, "sha256": _sha256(connectivity_parquet),
                             "repo": "https://github.com/philshiu/Drosophila_brain_model",
                             "commit": _git_commit(connectivity_parquet.parent)},
        },
        "selection": {"side": side, "min_kc_synapses_for_mbon": min_kc_syn_mbon,
                      "populations": "KC, APL, DPM, DAN by annotation; PN/VPN = ALPN / visual_projection neurons "
                                     "presynaptic to the KCs; MBON = MBONs receiving >= threshold KC synapses"},
        "files": {"neurons.csv": _sha256(out_dir / "neurons.csv"), "edges.csv.gz": _sha256(out_dir / "edges.csv.gz")},
    }
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2))
    (out_dir / "LICENSE_DATA.md").write_text(LICENSE_TEXT)
    return summary


@dataclass
class MBConnectome:
    """Loaded mushroom-body subset (see :func:`build_mb_dataset`)."""

    neurons: pd.DataFrame
    edges: pd.DataFrame
    summary: dict
    provenance: dict
    path: Path

    @classmethod
    def load(cls, path: str | Path) -> "MBConnectome":
        path = Path(path)
        neurons = pd.read_csv(path / "neurons.csv")
        edges = pd.read_csv(path / "edges.csv.gz")
        summary = json.loads((path / "summary.json").read_text())
        provenance = json.loads((path / "PROVENANCE.json").read_text())
        return cls(neurons, edges, summary, provenance, path)

    def population(self, name: str, cell_types=None) -> pd.DataFrame:
        sub = self.neurons[self.neurons.population == name]
        if cell_types is not None:
            sub = sub[sub.cell_type.isin(list(cell_types))]
        return sub.reset_index(drop=True)

    def edges_between(self, pre: pd.DataFrame, post: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Edges between two neuron tables as (pre_index, post_index, n_syn, sign) in table order."""
        pre_ix = pd.Series(np.arange(len(pre)), index=pre.root_id.values)
        post_ix = pd.Series(np.arange(len(post)), index=post.root_id.values)
        e = self.edges[self.edges.pre.isin(pre_ix.index) & self.edges.post.isin(post_ix.index)]
        return (pre_ix.loc[e.pre].values, post_ix.loc[e.post].values, e.n_syn.values.astype(float),
                e.sign_nt.values.astype(float))


def default_dataset_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "flywire_mb_right_783"
