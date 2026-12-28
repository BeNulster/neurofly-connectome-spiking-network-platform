# Discussion, v0.1

Numbers quoted here come from `docs/RESULTS_v0.1.md`, which is generated from
the run records.

## What the results show

**The engine is exact for what it models.** Closed-form checks agree to
machine precision, apart from the expected one-step spike-time quantisation.
An 80-neuron recurrent network produced the same 428 and 503 spikes in
NEUROFLY and Brian2, in both LIF semantics. STDP weights agree with Brian2 to
1e-14 mV. Any later surprise in a learning experiment is therefore unlikely
to be a numerical artefact.

**Odor-specific associative memory forms where biology puts it (E1).** Three
pairings of an odor with PPL1-γ1pedc dopamine cut the
MBON-γ1pedc>α/β response to that odor by 39%, while the unpaired odor
changed by −5%. That gives a memory index of 0.34 (d_z = 3.4) and all 16
replicate flies "avoided" the paired odor after training. Every control was
flat: unpaired dopamine, odor alone, and plasticity switched off. The memory
sits where the mechanism says it should. Synapses from KCs that the trained
odor activated weakened by 25%; all other KC synapses onto the same MBON
changed by −0.4%.

**The pre-registered H1 nonetheless failed on one component.** Backward
pairing (dopamine before the odor) produced the predicted sign: the CS+
response rose by 15% and the memory index was −0.09. It was not significant
(sign-flip p = 0.059, d_z = −0.51, n = 16), so H1 as written is **not
supported**. The weak backward effect follows from an a-priori assumption:
the potentiation amplitude was set to a quarter of the depression amplitude.
A test with 80% power needs about 32 replicates (t-test approximation on
the observed effect). That replication will be
pre-registered rather than run until significance appears.

**APL feedback decorrelates KC codes, but its effect on learned
discrimination is inconclusive (E2).** Blocking APL raised KC response
fractions from 6–9% to 23–31% and increased the overlap between KC
representations of odor pairs. Both directions match Lin et al. (2014). The
intact circuit learned to discriminate every pair tested, down to cosine
similarity 0.9 (all p ≤ 0.039). The APL-blocked circuit discriminated
dissimilar pairs but not the two most similar levels (p = 0.68 and 0.14).

That pattern *resembles* Lin et al., but it is not evidence of a difference.
A significant and a non-significant result are not significantly different
from each other (Gelman & Stern 2006, Am Stat 60:328). The pre-registered
direct comparison, intact minus blocked, was not significant at any
similarity after Holm correction. The largest observed effect was at the
*least* similar pair (d_z = 1.41, Holm p = 0.062), which is the opposite of
the predicted selectivity. H2 is **not supported** at n = 8 per cell. A
plausible reason is that dense KC codes inflate overlap most for dissimilar
odors: the overlap index rose from 0.11 to 0.28 at similarity 0.3, against
0.39 to 0.53 at 0.9. A replication with 80% power needs about 62 odor pairs per cell. This
comes from a t-test approximation on the observed d_z = 0.44 at similarity
0.9, with α = 0.05/4.

**Learning generalises by similarity (E2b, supported).** After training on
odor A, test odors with cosine similarity of about 0.7 or more to A were
depressed almost as much as A (−27% to −32%). Dissimilar odors were depressed by about 10%.
That residual comes from KC→MBON synapses shared between unrelated odors,
an intrinsic limit of a single readout compartment.

**Familiarity is dopamine- and plasticity-dependent (E3, supported).** Eight
exposures with odor-evoked PPL1-α′3 activity reduced the MBON-α′3 response
to the familiar odor by 75% (familiarity index 0.57, p < 0.001). The α′3
response separated a familiar odor from novel ones in 82% of comparisons.
Without dopamine, or with plasticity frozen, there was no familiarity
(indices 0.08 and −0.07, both p > 0.5). This is the qualitative result of
Hattori et al. (2017).

Two caveats apply to E3.

* Novel odors also dropped (34.1 Hz against 46.5 Hz without dopamine), so
  familiarity partly generalises.
* The "similar odor" index is confounded by stimulus construction. Morphed
  odors are mixtures, and they evoke weaker responses even without learning
  (index 0.38 with no dopamine). Only the excess, 0.50 − 0.38, is
  attributable to learned generalisation.

**Forgetting behaves as specified (E3b).** With an assumed 60 s recovery
constant, familiarity decayed on that time scale. This is a check of the
mechanism, not a finding about flies.

**The pipeline is deterministic.** Stage 1 was run twice from scratch, at
commits `119bcc5` and `46057ec`; the second change touched only plotting.
`metrics.json` and every raw array were bit-identical. Both records are in
`runs/` (`…181526Z…` and `…183357Z…`).

## What the results do not show

* **No numerical, symbolic or "cognitive" ability has been tested yet.**
  Stage 1 reproduces known mushroom-body memory functions in a connectome-
  constrained model. That validates the platform; it does not show
  intelligence.
* **One individual.** FlyWire is a single female fly. Replicates differ in
  stimuli and noise, not wiring.
* **Synthetic stimuli and compressed time.** Odors are random PN activation
  patterns. Behavioural protocols last seconds to minutes; these last
  hundreds of milliseconds.
* **Assumed plasticity parameters.** Amplitudes and time constants were set
  before the runs and not fitted. Different values would change effect
  sizes, especially for backward pairing.
* **Missing circuitry.** KC→KC, MBON→MBON, MBON→DAN feedback and visual
  inputs are absent. α′β′ KCs needed a labelled input gain.
* **Declared readouts.** The model has no motor system. Choice is a declared
  comparison on one MBON.
* **Pre-training imbalance.** The pre-training choice index was +0.4 to
  +0.6 rather than 0, because in 16 randomly drawn odor pairs the CS+ odors
  happened to drive MBON-γ1pedc>α/β less. The memory index (relative
  change) and the change in choice index are insensitive to this. Future
  runs will counterbalance odor roles (reciprocal design).

## Next steps (in gated order)

1. Pre-registered confirmatory replications: E1-backward with n = 32, and E2
   with about 62 pairs per cell. Add reciprocal odor assignment.
2. Robustness: sweep plasticity amplitudes and time constants, and test
   degree-preserving shuffled PN→KC wiring against the real connectome.
3. Stage 2 numerosity pilot (ROADMAP), using the controlled dot-array sets
   already in `neurofly.numeracy.stimuli`.
4. Engineering: GPU backend, then the whole-brain model and the desktop
   application.
