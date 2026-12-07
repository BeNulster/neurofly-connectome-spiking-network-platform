"""Stage 2 numerosity task on the connectome mushroom body (simulation side).

Biological motivation: flies discriminate numerical quantities by their ratio
and can learn to associate a quantity with reward; lobula columnar LC11
neurons are required (Bengochea et al. 2023, Cell Rep 42:112772).  How visual
numerosity information could reach the mushroom body is unknown.  This module
tests what the *existing* connectome pathway (visual projection neurons ->
Kenyon cells -> MBONs, with dopamine-gated plasticity) can do with dot images.

Pathway A (connectome): image -> DoG front end (artificial) -> 140 VPN rates
    (artificial random receptive fields) -> VPN->KC (connectome) -> KCs, APL ->
    plastic KC->MBON (connectome) -> readout MBON.
Pathway B (artificial control): the same features -> fixed random projection
    onto the 84 PN types -> PN->KC (connectome, olfactory KCs) -> same readout.

Reinforcement pairs the rewarded quantity with the readout compartment's own
dopamine neurons (found from DAN->MBON synapse counts), which depresses the
readout's response to it.  Declared choice rule: the network chooses the
stimulus that evokes the *lower* readout response.  Whether that means approach
or avoidance depends on the compartment's valence; here the sign is a readout
convention, not a claim about behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from ..biodata.flywire import MBConnectome, default_dataset_path
from ..biodata.mushroom_body import MBConfig, MushroomBody
from ..core import SpikeCounter
from ..memory.calibration import MBCalibration, default_calibration_path, olfactory_kc_mask, visual_kc_mask
from ..memory.protocols import Segment, TrialRunner
from ..sensory.visual import DoGRetina, DotArrayGenerator, RandomFeatureEncoder

PAIRS = ((1, 2), (2, 3), (3, 4), (4, 5), (1, 3), (2, 4), (1, 4), (2, 5))
SETS = ("constant_dot", "constant_area", "random")
TRAIN_SETS = ("constant_dot", "random")
IMAGE_FEATURES = ("total_area", "mean_dot_area", "convex_hull_area")


# ------------------------------------------------------------------ readout from the connectome
def select_visual_readout(cx: Optional[MBConnectome] = None, min_kc_synapses: int = 200,
                          dan_cumulative: float = 0.8) -> dict:
    """Readout compartment for visual learning, chosen from the connectome.

    The MBON *type* with the largest two-step input from the visual pathway,
    sum over KCs of (net signed VPN synapses onto the KC) x (KC->MBON synapses),
    among MBONs with at least ``min_kc_synapses`` KC synapses.  Its
    reinforcement is the smallest set of DAN types that together supply at
    least ``dan_cumulative`` of the DAN->MBON synapses onto it.
    """
    cx = cx or MBConnectome.load(default_dataset_path())
    kc, mbon, vpn, dan = (cx.population(p) for p in ("KC", "MBON", "VPN", "DAN"))
    vis = visual_kc_mask(kc.cell_type)
    vi, vj, vn, vs = cx.edges_between(vpn, kc)
    v_in = np.bincount(vj, weights=vn * vs, minlength=len(kc))
    i, j, ns, _ = cx.edges_between(kc, mbon)
    tab = pd.DataFrame({
        "type": mbon.cell_type.values,
        "kc_synapses": np.bincount(j, weights=ns, minlength=len(mbon)),
        "visual_kc_synapses": np.bincount(j, weights=ns * vis[i], minlength=len(mbon)),
        "vpn_kc_mbon_two_step": np.bincount(j, weights=ns * v_in[i], minlength=len(mbon)),
    })
    tab = tab[tab.kc_synapses >= min_kc_synapses]
    by_type = tab.groupby("type").sum().sort_values("vpn_kc_mbon_two_step", ascending=False)
    best = by_type.index[0]
    di, dj, dn, _ = cx.edges_between(dan, mbon)
    d = pd.DataFrame({"dan": dan.cell_type.values[di], "mbon": mbon.cell_type.values[dj], "n": dn})
    shares = d[d.mbon == best].groupby("dan").n.sum().sort_values(ascending=False)
    shares = shares / shares.sum()
    cum = shares.cumsum()
    dan_types = tuple(cum.index[: int(np.searchsorted(cum.values, dan_cumulative) + 1)])
    return {"mbon_type": best, "dan_types": dan_types, "dan_shares": shares.round(4).to_dict(),
            "ranking": by_type.head(10).reset_index().to_dict(orient="records"),
            "criterion": "max over MBON types of sum_k VPN->KC_k (signed synapses) x KC_k->MBON synapses",
            "dan_criterion": f"smallest set of DAN types supplying >= {dan_cumulative:.0%} of DAN->MBON synapses"}


def compartment_candidates(cx: Optional[MBConnectome] = None, min_visual_synapses: int = 300,
                           min_dan_share: float = 0.5) -> dict:
    """Compartments suitable for a 5-way identification (T2.2): substantial visual-KC input and an
    independent dominant dopamine type (pre-registered anatomical criteria)."""
    cx = cx or MBConnectome.load(default_dataset_path())
    sel = select_visual_readout(cx)
    kc, mbon, dan = cx.population("KC"), cx.population("MBON"), cx.population("DAN")
    di, dj, dn, _ = cx.edges_between(dan, mbon)
    d = pd.DataFrame({"dan": dan.cell_type.values[di], "mbon": mbon.cell_type.values[dj], "n": dn})
    rows = []
    for r in sel["ranking"]:
        sh = d[d.mbon == r["type"]].groupby("dan").n.sum()
        top = sh.idxmax() if len(sh) else None
        share = float(sh.max() / sh.sum()) if len(sh) else 0.0
        rows.append({"type": r["type"], "visual_kc_synapses": float(r["visual_kc_synapses"]),
                     "two_step": float(r["vpn_kc_mbon_two_step"]), "top_dan": top, "top_dan_share": share,
                     "suitable": bool(r["visual_kc_synapses"] >= min_visual_synapses and share >= min_dan_share)})
    suitable, used = [], set()
    for r in rows:
        if r["suitable"] and r["top_dan"] not in used:
            suitable.append(r["type"])
            used.add(r["top_dan"])
    return {"criteria": {"min_visual_kc_synapses": min_visual_synapses, "min_dominant_dan_share": min_dan_share,
                         "distinct_dominant_dan": True}, "candidates": rows, "suitable": suitable,
            "five_available": len(suitable) >= 5}


# ------------------------------------------------------------------ stimuli
@dataclass
class ImageSet:
    images: np.ndarray        # (N, H, W)
    n: np.ndarray             # (N,)
    mode: np.ndarray          # (N,) str
    features: dict            # name -> (N,)


def make_images(numbers, modes, rng, gen: DotArrayGenerator) -> ImageSet:
    arrs = [gen.make(int(n), m, rng) for n, m in zip(numbers, modes)]
    return ImageSet(np.stack([a.image for a in arrs]), np.array([a.n for a in arrs]), np.array(modes),
                    {f: np.array([getattr(a, f) for a in arrs]) for f in IMAGE_FEATURES})


@dataclass
class StimulusPlan:
    """Images for every replicate, shared by all conditions (common random numbers).

    Replicate b is trained on pair ``PAIRS[b // per_pair]``; even b reward the larger number,
    odd b the smaller.  Training pairing k uses set ``TRAIN_SETS[k % 2]``.  Test images are
    drawn from a separate random stream, so no test arrangement is ever shown in training.
    """

    per_pair: int
    n_pairings: int
    n_test: int
    seed: int
    pair_idx: np.ndarray = field(init=False)
    reward_larger: np.ndarray = field(init=False)

    def __post_init__(self):
        B = self.per_pair * len(PAIRS)
        self.pair_idx = np.arange(B) // self.per_pair
        self.reward_larger = (np.arange(B) % 2) == 0
        gen = DotArrayGenerator(size=32)
        small = np.array([PAIRS[p][0] for p in self.pair_idx])
        large = np.array([PAIRS[p][1] for p in self.pair_idx])
        self.small, self.large = small, large
        self.rewarded = np.where(self.reward_larger, large, small)
        self.unrewarded = np.where(self.reward_larger, small, large)
        rng_tr = np.random.default_rng([self.seed, 1])
        self.train_rew, self.train_unrew = [], []
        for k in range(self.n_pairings):
            mode = TRAIN_SETS[k % 2]
            self.train_rew.append(make_images(self.rewarded, [mode] * B, rng_tr, gen))
            self.train_unrew.append(make_images(self.unrewarded, [mode] * B, rng_tr, gen))
        rng_te = np.random.default_rng([self.seed, 2])
        self.test_large, self.test_small = {}, {}
        for s in SETS:
            self.test_large[s] = [make_images(large, [s] * B, rng_te, gen) for _ in range(self.n_test)]
            self.test_small[s] = [make_images(small, [s] * B, rng_te, gen) for _ in range(self.n_test)]

    @property
    def batch(self) -> int:
        return self.per_pair * len(PAIRS)


def normalisation_images(seed: int, per_number: int = 100) -> ImageSet:
    """Images from the *training* distribution (constant_dot and random sets, 1-5 dots)."""
    gen = DotArrayGenerator(size=32)
    rng = np.random.default_rng(seed)
    nums, modes = [], []
    for m in TRAIN_SETS:
        for n in range(1, 6):
            nums += [n] * per_number
            modes += [m] * per_number
    return make_images(nums, modes, rng, gen)


class VisualFrontEnd:
    """DoG retina + random-feature encoders for VPNs (pathway A) and PN types (pathway B).  Artificial."""

    def __init__(self, n_vpn: int, n_pn_types: int, norm: ImageSet, k: int = 8, vpn_seed: int = 0,
                 pn_seed: int = 1, baseline_hz: float = 5.0, max_hz: float = 150.0):
        self.retina = DoGRetina(size=32, grid=8, sigma_c=1.2, sigma_s=3.0)
        f = self.features(norm.images)
        self.vpn = RandomFeatureEncoder(f.shape[1], n_vpn, k=k, seed=vpn_seed).fit(f)
        self.pn = RandomFeatureEncoder(f.shape[1], n_pn_types, k=k, seed=pn_seed).fit(f)
        self.baseline_hz, self.max_hz = baseline_hz, max_hz

    def features(self, images) -> np.ndarray:
        imgs = np.asarray(images, float)
        flat = imgs.reshape(imgs.shape[0], -1)
        resp = flat @ self.retina.filters.T
        return np.concatenate([np.maximum(resp, 0), np.maximum(-resp, 0)], axis=1)

    def vpn_rates(self, images) -> np.ndarray:
        a = self.vpn.activation(self.features(images))
        return self.baseline_hz + (self.max_hz - self.baseline_hz) * a

    def pn_activation(self, images, gain: float = 1.0) -> np.ndarray:
        return self.pn.activation(self.features(images), gain=gain)

    def describe(self) -> dict:
        return {"retina": {"size": 32, "grid": 8, "sigma_c": 1.2, "sigma_s": 3.0, "features": 128},
                "vpn_encoder": self.vpn.describe(), "pn_encoder": self.pn.describe(),
                "rate": f"{self.baseline_hz} + ({self.max_hz} - {self.baseline_hz}) x activation Hz"}


# ------------------------------------------------------------------ circuit
@dataclass
class Stage2Calibration:
    scale_vpn_kc: float
    pn_gain: float
    target_fraction: float
    achieved_visual_kc_fraction: float
    achieved_olfactory_kc_fraction_pathway_b: float
    readout_median_hz_a: float
    readout_median_hz_b: float
    n_images: int
    seed: int


def base_config(**overrides) -> MBConfig:
    cal = MBCalibration.load(default_calibration_path())
    return cal.apply(replace(MBConfig(), **overrides))


def _kc_fraction_and_readout(cfg: MBConfig, imgs: ImageSet, fe: VisualFrontEnd, pathway: str, pn_gain: float,
                             readout: str) -> dict:
    mb = MushroomBody(replace(cfg, batch=len(imgs.n), plastic=False))
    kc_c = mb.net.add(SpikeCounter(mb.kc))
    mb_c = mb.net.add(SpikeCounter(mb.mbon))
    mb.set_odor(None)
    if pathway == "A":
        mb.set_vpn(None)
    mb.net.run(50.0)
    if pathway == "A":
        mb.set_vpn(fe.vpn_rates(imgs.images))
    else:
        mb.set_odor(fe.pn_activation(imgs.images, gain=pn_gain))
    kc_c.reset()
    mb_c.reset()
    mb.net.run(300.0)
    kt = mb.tables["KC"].cell_type
    resp = kc_c.counts > 0
    ro = mb.mbon_index([readout])
    return {"visual": float(resp[:, visual_kc_mask(kt)].mean()), "olfactory": float(resp[:, olfactory_kc_mask(kt)].mean()),
            "readout_hz": float(np.median(mb_c.counts[:, ro].sum(1) / 0.3))}


def calibrate_stage2(fe: VisualFrontEnd, readout: str, seed: int, n_images: int = 24, target: float = 0.075,
                     out=print) -> Stage2Calibration:
    """Bisect the VPN->KC weight scale (pathway A) and the PN input gain (pathway B) so that
    ``target`` of visual (A) or olfactory (B) KCs respond to dot images from the training distribution."""
    rng = np.random.default_rng(seed)
    gen = DotArrayGenerator(size=32)
    nums = rng.integers(1, 6, n_images)
    modes = [TRAIN_SETS[k % 2] for k in range(n_images)]
    imgs = make_images(nums, modes, rng, gen)
    cfgA = base_config(include_vpn=True)

    def fa(s):
        r = _kc_fraction_and_readout(replace(cfgA, scale_vpn_kc=s), imgs, fe, "A", 1.0, readout)
        out(f"    VPN scale {s:.4f} -> visual KC fraction {r['visual']:.4f}, readout {r['readout_hz']:.1f} Hz")
        return r["visual"]

    def fb(g):
        r = _kc_fraction_and_readout(base_config(), imgs, fe, "B", g, readout)
        out(f"    PN gain {g:.4f} -> olfactory KC fraction {r['olfactory']:.4f}, readout {r['readout_hz']:.1f} Hz")
        return r["olfactory"]

    s = _bisect_log(fa, target, 0.25, 32.0)
    g = _bisect_log(fb, target, 0.05, 4.0)
    ra = _kc_fraction_and_readout(replace(cfgA, scale_vpn_kc=s), imgs, fe, "A", 1.0, readout)
    rb = _kc_fraction_and_readout(base_config(), imgs, fe, "B", g, readout)
    return Stage2Calibration(scale_vpn_kc=s, pn_gain=g, target_fraction=target,
                             achieved_visual_kc_fraction=ra["visual"], achieved_olfactory_kc_fraction_pathway_b=rb["olfactory"],
                             readout_median_hz_a=ra["readout_hz"], readout_median_hz_b=rb["readout_hz"],
                             n_images=n_images, seed=seed)


def _bisect_log(fn, target, lo, hi, iters: int = 14, tol: float = 0.002) -> float:
    mid = None
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        v = fn(mid)
        if abs(v - target) < tol:
            break
        if v < target:
            lo = mid
        else:
            hi = mid
    return mid


# ------------------------------------------------------------------ T2.1
@dataclass(frozen=True)
class T21Config:
    pathway: str = "A"                 # "A" connectome VPN pathway, "B" artificial PN projection
    condition: str = "trained"         # "trained", "plasticity_off", "shuffled_labels"
    per_pair: int = 16
    n_pairings: int = 4
    n_test: int = 10
    image_ms: float = 500.0
    us_onset_ms: float = 200.0
    test_ms: float = 300.0
    dan_rate_hz: float = 30.0
    seed: int = 0                      # stimulus plan, network noise and label shuffling
    scale_vpn_kc: float = 1.0          # from the Stage 2 calibration
    pn_gain: float = 1.0               # from the Stage 2 calibration
    readout: str = "MBON05"
    dan_types: tuple = ("PAM08", "PAM07")
    frontend_seed: int = 0             # normalisation images for the front end


def build_frontend(n_vpn: int, n_pn_types: int, seed: int) -> VisualFrontEnd:
    return VisualFrontEnd(n_vpn, n_pn_types, normalisation_images(seed), vpn_seed=seed + 1, pn_seed=seed + 2)


def run_t21(c: T21Config, plan: Optional[StimulusPlan] = None, log=print) -> dict:
    plan = plan or StimulusPlan(c.per_pair, c.n_pairings, c.n_test, c.seed)
    B = plan.batch
    cfg = base_config(batch=B, seed=c.seed, include_vpn=(c.pathway == "A"), scale_vpn_kc=c.scale_vpn_kc)
    mb = MushroomBody(cfg)
    fe = build_frontend(len(mb.cx.population("VPN")), mb.n_pn_types, c.frontend_seed)
    tr = TrialRunner(mb)
    if c.condition == "plasticity_off":
        mb.rule.set_enabled(0.0)
    ro = mb.mbon_index([c.readout])
    kt = mb.tables["KC"].cell_type
    code_kcs = visual_kc_mask(kt) if c.pathway == "A" else olfactory_kc_mask(kt)

    def seg_input(images):
        if c.pathway == "A":
            return {"vpn_rates": fe.vpn_rates(images)}
        return {"odor": fe.pn_activation(images, gain=c.pn_gain)}

    da = tr.dan_rates(list(c.dan_types), c.dan_rate_hz)
    flip = np.zeros((c.n_pairings, B), bool)
    if c.condition == "shuffled_labels":
        flip = np.random.default_rng([c.seed, 3]).random((c.n_pairings, B)) < 0.5
    for k in range(c.n_pairings):
        rew, unrew = plan.train_rew[k].images, plan.train_unrew[k].images
        x = np.where(flip[k][:, None, None], unrew, rew)      # image paired with dopamine
        y = np.where(flip[k][:, None, None], rew, unrew)
        tr.run([Segment(c.us_onset_ms, **seg_input(x)), Segment(c.image_ms - c.us_onset_ms, dan_rates=da, **seg_input(x))],
               label=f"pairing {k + 1}: paired image")
        tr.run([Segment(c.image_ms, **seg_input(y))], label=f"pairing {k + 1}: unpaired image")
    log(f"T2.1 {c.pathway}/{c.condition}: training done")
    resp = {"large": {}, "small": {}}
    n_active = {"large": {}, "small": {}}
    codes = {"large": {}, "small": {}}
    for s in SETS:
        for key, imgsets in (("large", plan.test_large[s]), ("small", plan.test_small[s])):
            R = np.zeros((B, c.n_test), np.int64)
            A = np.zeros((B, c.n_test), np.int64)
            C = []
            for t, im in enumerate(imgsets):
                if c.pathway == "A":
                    o = _test_vpn(tr, fe.vpn_rates(im.images), c.test_ms)
                else:
                    o = tr.test(fe.pn_activation(im.images, gain=c.pn_gain), c.test_ms)
                R[:, t] = o["mbon"][:, ro].sum(1)
                act = o["kc"][:, code_kcs] > 0
                A[:, t] = act.sum(1)
                C.append(np.packbits(act, axis=1))
            resp[key][s], n_active[key][s] = R, A
            codes[key][s] = np.stack(C, axis=1)                 # (B, n_test, bytes)
        log(f"T2.1 {c.pathway}/{c.condition}: tested set {s}")
    w = mb.proj["KC->MBON"]
    on_ro = np.isin(w.post_idx, ro)
    rel_w = (w.w[:, on_ro] / w.w0[on_ro] - 1.0).mean(1)
    return {"config": c, "pair_idx": plan.pair_idx, "reward_larger": plan.reward_larger, "small": plan.small,
            "large": plan.large, "flip": flip, "resp": resp, "n_active": n_active, "codes": codes,
            "n_code_kcs": int(code_kcs.sum()), "rel_weight_change_readout": rel_w,
            "provenance": mb.ledger.as_list(), "frontend": fe.describe(), "wallclock_s": mb.net.wallclock,
            "learning_log": mb.net.learning_log}


def _test_vpn(tr: TrialRunner, rates, ms):
    return tr.run([Segment(ms, None, None, record=True, vpn_rates=rates)])
