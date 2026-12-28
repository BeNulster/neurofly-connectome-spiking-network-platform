# Decision log

Short records of design decisions, in the order they were taken.

### D1. Own NumPy engine, Brian2 as an independent referee

The brief recommends Brian2. NEUROFLY instead implements a small engine,
because the experiments need three things that are awkward to express or
slow in Brian2:

* Batched independent replicates, each with its own plastic weights.
* Per-replicate ablation gains.
* A learning log of every plasticity segment.

Brian2 is kept as the *validation oracle*: the same networks run in both
simulators and must agree spike for spike (`tests/test_brian2_crossval.py`,
Stage 0 V3). Brian2 is an optional dependency.

### D2. Two LIF semantics, published and physiological

Cross-validation showed that the published whole-brain model behaves in a
way its equations do not show. Because `g` carries Brian2's
`(unless refractory)` flag, Brian2 discards synaptic input arriving at a
refractory neuron, and it also freezes and resets `g`. This was confirmed in
Brian2's generated code:
`_numpy.add.at(g, post[not_refractory], w[not_refractory])`.

`LIFParams.shiu2024()` reproduces this exactly. The default `LIFParams()`
lets synaptic currents decay normally and keeps input that arrives during
refractoriness. Both match Brian2 spike for spike when Brian2 is given the
matching equations.

### D3. Start with one hemisphere's mushroom body

The brief says not to start with a whole brain. The mushroom body is the
fly's associative-learning centre, its plasticity rule is characterised at
the synapse level, and its full wiring is available. Every memory objective
in the brief (retention, familiarity, recall, generalisation) has a measured
counterpart here.

### D4. APL as a graded neuron

APL is non-spiking (Amin et al. 2020). It is modelled as a passive membrane
with rectified, saturating transmitter release. Release is in spike
equivalents, so connectome weights keep the same mV-per-synapse scale.

### D5. Dopamine compartments from the connectome

A compartment is an MBON's set of KC synapses. Each compartment's dopamine is
the DAN spike train weighted by DAN→MBON synapse fractions. The data alone
recover the known pairings (PPL101→γ1pedc, PPL104→α′3, PPL106→α3) without a
hand-written lookup table.

### D6. Calibrate as little as possible, and record targets

Only two quantities are fitted, the APL gain and a global KC→MBON scale. One
explicit class gain (α′β′ KCs) is added to resolve a contradiction with
experimental observations. Each is stored with its target and source. The
literature value `w_syn = 0.275 mV` is never changed. PN peak rate (150 Hz)
is an assumption.

### D7. Replicates are "flies" that share one connectome

FlyWire is a single individual. Replicates therefore differ in odors and
noise, not wiring, so between-individual wiring variability is *not*
represented. Results generalise across stimuli and noise only. A
degree-preserving shuffled-wiring control is on the roadmap.

### D8. MBONs selected by KC input, not soma side

Several major MBONs have contralateral cell bodies (MBON01–06, MBON09).
Selection uses at least 200 synapses from the modelled KCs. Readouts are
unaffected, because MBONs do not feed back in v0.1. The change was made
before the final runs.

### D9. Minimal, declared readouts

The network's output is MBON spike counts. Turning them into a "choice" uses
one declared comparison. No decoder is trained on network activity in
Stage 1, so learning lives entirely in the synapses the fly uses.

### D10. Pre-registration and multiplicity

Hypotheses, controls and pass rules were written in code docstrings and
`ROADMAP.md` before the runs. Families of comparisons are Holm-corrected.
Tests are non-parametric (sign-flip and permutation). Replicates matched on
odor pairs are analysed as paired data.

### D11. Not built yet: desktop app, REST API, GPU

These are useful, but the brief puts scientific correctness before
impressive demonstrations. They wrap stable interfaces that now exist
(`neurofly.experiments`, `RunRecord`).
