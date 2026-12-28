# Scientific basis: what is data, what is a choice

This document lists every ingredient of the v0.1 model with its provenance.
The same information is machine-readable in `neurofly/biodata/parameters.py`
and is written into each run record as `provenance.json`.

## 1. Connectome data

| Item | Value | Source |
|---|---|---|
| Release | FlyWire public release 783 (adult female, whole brain) | Dorkenwald et al. 2024; Schlegel et al. 2024 |
| Annotations | `Supplemental_file1_neuron_annotations.tsv`, flywire_annotations commit `a83b277` (v ≥ 3.2.0) | github.com/flyconnectome/flywire_annotations |
| Connectivity | `Connectivity_783.parquet` (synapse counts and NT-derived sign per neuron pair), commit `91bdd1e` | github.com/philshiu/Drosophila_brain_model (Shiu et al. 2024) |
| Licence | CC BY-NC 4.0 (FlyWire public release) | flywire.ai/guidelines |
| Shipped subset | Right mushroom body: 168 PN, 140 VPN, 2,597 KC, APL, DPM, 56 MBON (≥ 10 KC synapses), 165 DAN; 242,897 connections and 710,434 synapses | `data/flywire_mb_right_783/` (SHA-256 in `PROVENANCE.json`) |

### Sanity checks against independent measurements

| Quantity | FlyWire subset | Independent measurement |
|---|---|---|
| Distinct PN inputs per KC | 5.3 ± 2.3 | 5.2 ± 1.6 claws per KC (EM, Zheng et al. 2022); about 7 claws (light microscopy, range 2–11; Caron et al. 2013) |
| KCs without olfactory PN input | 5.4%: γd and αβp KCs, which receive visual input | Visual input to γd and αβp KCs (Vogt et al. 2016; Li et al. 2020) |
| Dopamine compartment pairings (from DAN→MBON synapse counts) | PPL101→MBON11 (89%), PPL106→MBON14 (98%), PPL104→MBON16/17 | Match the named compartments γ1pedc, α3 and α′3 |

### Data caveats found while building the model

1. **Kenyon cell transmitter.** FlyWire's automatic classifier (Eckstein et
   al. 2024) gives `top_nt = dopamine` for all 2,597 right-side KCs. The
   annotation table's `known_nt` field and the experimental literature
   (Barnstedt et al. 2016) say acetylcholine. NEUROFLY sets KC outputs
   excitatory from the literature. The connectivity table already marks them
   excitatory, so the two sources agree on sign.
2. **α′β′ KCs receive about 3× fewer PN synapses** (22–27 per KC) than γ and
   αβ KCs (about 70). With uniform neuron parameters they barely fire, which
   conflicts with the strong novelty responses of their output MBON-α′3
   (Hattori et al. 2017). This is resolved by a labelled calibration (§3).
3. **Contralateral MBON cell bodies.** MBON01–06 and MBON09 have their somata
   on the opposite side from their dendrites. Selecting MBONs by soma side
   would wrongly drop major outputs, so v0.1 selects MBONs by KC input
   (≥ 200 synapses).
4. **A few inhibitory PNs.** 0.3% of PN→KC synapses come from PNs predicted
   to be GABA- or glutamatergic (mostly ventral and multiglomerular PNs).
   They keep their predicted inhibitory sign.
5. **KC→KC synapses are the most numerous KC input** (about 41% of input
   synapses onto these KCs). Their functional sign is not established, so
   they are excluded and documented. Adding them as an ablation is on the
   roadmap.

## 2. Neuron and synapse parameters

| Parameter | Value | Provenance |
|---|---|---|
| v_rest, v_reset, v_th | −52, −52, −45 mV | literature (Kakaria & de Bivort 2017, via Shiu et al. 2024) |
| τ_m | 20 ms | literature (same) |
| τ_syn | 5 ms | literature (Jürgensen et al. 2021, via Shiu et al. 2024) |
| refractory | 2.2 ms | literature (Lazar et al. 2021, via Shiu et al. 2024) |
| delay | 1.8 ms | literature (Paul et al. 2015, via Shiu et al. 2024) |
| w_syn | 0.275 mV per synapse | literature (free parameter of Shiu et al. 2024) |
| APL | non-spiking, graded release | measured (Amin et al. 2020; Papadopoulou et al. 2011) |

## 3. Calibrated quantities (each with its target)

| Quantity | Value | Target | Source of target |
|---|---|---|---|
| APL release gain | 0.00487 /ms/mV | 7.5% of olfactory KCs respond to an odor (achieved 7.3%; 26.1% with APL blocked) | 5–10% measured (Lin et al. 2014; Honegger et al. 2011) |
| α′β′ KC PN-input gain | ×2.38 | same response fraction as γ/αβ KCs | assumption: comparable sparseness across classes |
| KC→MBON scale | ×6.17 | median readout MBON response 30 Hz | assumption: responsive range (MBONs lack modelled extra inputs) |

Calibration uses its own odors (seed 12345), which are never used in
experiments. `tests/test_mushroom_body.py` re-measures the calibrated KC
fraction on every test run.

## 4. Plasticity

| Ingredient | Provenance |
|---|---|
| Dopamine plus KC activity depresses KC→MBON synapses, with no need for MBON spiking | measured (Hige et al. 2015) |
| Forward pairing depresses, backward pairing potentiates | measured (Handler et al. 2019) |
| Dopamine reaches the compartment matched to each MBON | connectome (DAN→MBON synapse counts) |
| Time constants (KC trace 300 ms, dopamine 300 ms), amplitudes (A_dep 0.02, A_pot 0.005), soft bounds (0 to 2×w0) | assumption; behavioural time scales are compressed |
| Passive recovery (forgetting), off by default; τ = 60 s in E3b | assumption |
| Odor-evoked PPL1-α′3 activity during exposure (20 Hz from 100 ms after odor onset) | assumption informed by Hattori et al. 2017 (DAN activity required) |

## 5. Artificial components

* Synthetic odors: each PN type is active with probability 0.3 at an
  activation drawn from U(0.3, 1). PN rate = 5 + 145 × activation Hz.
* Reinforcement schedules: a dopamine neuron driven as a Poisson process,
  for example PPL101 at 30 Hz for 300 ms.
* Readout rules. The choice index compares MBON-γ1pedc>α/β responses
  between two odors (less activity means "avoid"). The familiarity index is
  1 − R_familiar / R_novel on MBON-α′3. Downstream behaviour circuits are not
  modelled.

## 6. References

The full list with DOIs is in `neurofly/biodata/references.py`.
