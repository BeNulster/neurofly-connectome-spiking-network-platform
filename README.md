# NEUROFLY

A connectome-grounded spiking-network platform inspired by *Drosophila
melanogaster*. Its purpose is to test, not assume, whether a biologically
constrained circuit can acquire memory, numerical and symbolic abilities
through its own neural activity and plasticity.

Version 0.1 delivers the architecture, a validated simulation engine, and
the first stage of experiments, which run on the real mushroom body
(the fly's learning centre) reconstructed from the FlyWire connectome.

## What is in v0.1

* **Simulation engine** (`neurofly.core`).
  * Exact-integration LIF, AdEx and non-spiking graded neurons.
  * Event-driven delayed synapses.
  * Many replicate "flies" simulated in parallel.
  * It reproduces Brian2 spike for spike: 428/428 and 503/503 spikes in a
    recurrent network, in two LIF semantics.
* **Learning** (`neurofly.plasticity`).
  * STDP, Hebbian, and a dopamine-timing rule for Kenyon cell → output neuron
    synapses.
  * Neuromodulator compartments.
  * Forgetting.
  * A log of every weight change.
* **Biological data** (`neurofly.biodata`, `data/`).
  * The right mushroom body from FlyWire release 783: 2,597 Kenyon cells,
    168 projection neurons, the APL neuron, 41 output neurons (MBONs) and
    165 dopamine neurons (DANs), with real synapse counts.
  * SHA-256 checksums and a provenance ledger that tags every component as
    connectome, measured, literature, calibrated, assumption or artificial.
* **Experiments** (`neurofly.memory`, `neurofly.experiments`).
  * Stage 0 engine validation.
  * Stage 1 memory experiments with controls, ablations, replicate flies and
    pre-registered pass/fail rules.
* **Visualisation** (`neurofly.viz`). Rasters, learning figures, a circuit
  diagram, and an interactive 3D viewer of real neuron positions with
  simulated activity.
* **Reproducibility** (`neurofly.storage`). Each run writes config, seeds,
  versions, git commit, data checksums, raw arrays and figures to
  `runs/…` with a manifest. `docs/RESULTS_v0.1.md` is generated from these
  records.
* **Next stages, designed but not run.** Numerosity stimuli with
  area/size/hull confound controls, and a glyph vocabulary, are ready
  (`neurofly.numeracy`, `neurofly.symbols`). The experiments are gated on
  Stage 1, as the brief requires.

## Results at a glance

Full tables are in `docs/RESULTS_v0.1.md` and interpretation in
`docs/DISCUSSION_v0.1.md`.

| Hypothesis (pre-registered) | Outcome |
|---|---|
| H1 Pairing an odor with dopamine creates an odor-specific memory; backward pairing reverses it | **Not supported as a whole.** The forward-pairing memory is strong (memory index 0.34, d_z 3.4; all controls flat; the change is confined to synapses from odor-activated Kenyon cells). The backward-pairing reversal had the right sign but p = 0.059. |
| H2 Blocking APL feedback selectively impairs discrimination of similar odors | **Not supported (inconclusive, n = 8).** APL sparsens and decorrelates KC codes as expected, but the direct intact-vs-blocked comparison was not significant, and the largest effect was for dissimilar odors. |
| H2b Learning generalises by odor similarity | **Supported** |
| H3 Dopamine-dependent familiarity in the α′3 compartment | **Supported** (familiar-odor response −75%; no effect without dopamine or plasticity) |

Nothing here shows numerical, symbolic or "intelligent" behaviour; those
stages have not been run.

## Quick start

```bash
pip install -e ".[dev]"            # numpy, scipy, matplotlib, pandas (+ brian2, pyarrow, pytest)
pytest                             # 54 tests, about 10 s; Brian2 cross-checks run if brian2 is installed
neurofly validate                  # Stage 0, about 1 min
neurofly stage1 --quick            # smoke test of Stage 1, about 1.5 min
neurofly stage1                    # full Stage 1, about 13 min on 2 cores
neurofly viewer mb3d.html          # interactive 3D anatomy and activity viewer
python -m neurofly.storage.report  # regenerate docs/RESULTS_v0.1.md from the latest runs
```

Minimal use of the engine:

```python
from neurofly.core import Network, LIFPopulation, PoissonPopulation, SpikeMonitor
net = Network(dt=0.1, batch=4, seed=1)
inp = net.add(PoissonPopulation("inp", 50, rate=40.0))
out = net.add(LIFPopulation("out", 10))
net.connect(inp, out, pre_idx, post_idx, weights_mV, delay=1.8)
mon = net.add(SpikeMonitor(out))
net.run(500.0)
```

## Repository layout

```
neurofly/core         engine: populations, projections, network, monitors
neurofly/plasticity   STDP, Hebbian, dopamine-timing rule, neuromodulators
neurofly/biodata      FlyWire extraction, mushroom-body builder, parameters, provenance, references
neurofly/sensory      rate encoders, synthetic odors, visual dot arrays, glyphs, retina front end
neurofly/memory       calibration, trial runner, Stage 1 experiments
neurofly/numeracy     Stage 2 stimulus sets and confound audit (experiments gated)
neurofly/symbols      Stage 3 glyph sets (experiments gated)
neurofly/viz          figure style, plots, circuit diagram, 3D viewer
neurofly/experiments  Stage 0/1 orchestration, CLI
neurofly/storage      run records, results generator
neurofly/analysis     bootstrap, permutation tests, Holm, effect sizes
neurofly/validation   Brian2 reference models
data/                 FlyWire subset (+ licence, provenance) and calibration
docs/                 ARCHITECTURE, ROADMAP, SCIENTIFIC_BASIS, DECISIONS, RESULTS, DISCUSSION
runs/                 run records behind every reported number
```

## Data licence and citation

The code is under the MIT licence. The FlyWire-derived data in `data/` are
CC BY-NC 4.0 (non-commercial, attribution); see
`data/flywire_mb_right_783/LICENSE_DATA.md`. Please cite:

* Dorkenwald et al. 2024 and Schlegel et al. 2024 (FlyWire).
* Eckstein et al. 2024 (transmitter predictions).
* Shiu et al. 2024 (connectivity table and LIF parameters).
* The other annotation papers listed in that file.
