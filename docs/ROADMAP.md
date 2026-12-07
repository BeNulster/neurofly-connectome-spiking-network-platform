# Roadmap and pre-registered experiments

Progress is gated: a stage starts only when the previous stage's success
criteria are met. Every hypothesis below was written before its simulations
were run. Each comes with controls and a pass/fail rule, and a failed
hypothesis is reported as a result, not hidden.

## Stage 0: engine validation (done, v0.1)

Pass criteria:

* Closed-form agreement (f–I curve, PSP, STDP window, dopamine window).
* Spike-for-spike agreement with Brian2 on a recurrent E/I network, in both
  LIF semantics and for AdEx.
* STDP weights equal to Brian2's.

Result: all passed. See `docs/RESULTS_v0.1.md`.

## Stage 1: memory in the connectome mushroom body (done, v0.1)

The circuit is the FlyWire right mushroom body, described in
`docs/ARCHITECTURE.md`. Replicates are simulated "flies" that share the
connectome but receive independent odors and Poisson noise. The tests are
two-sided permutation tests on per-replicate indices, with Holm correction
for families of comparisons.

| ID | Hypothesis | Controls / ablations | Pass rule |
|---|---|---|---|
| H1 | Forward odor + PPL1-γ1pedc pairing selectively depresses MBON-γ1pedc>α/β responses to the paired odor (memory index > 0); backward pairing gives the opposite sign | unpaired dopamine, odor only, plasticity off | paired MI > 0 (p < .05); paired > each control (Holm p < .05); backward MI < 0 (p < .05) |
| H2 | Blocking APL feedback makes KC representations of similar odors overlap more and impairs learned discrimination of similar, not dissimilar, odors | APL intact vs blocked, same odor pairs | intact − blocked MI > 0 at the highest similarity (Holm p < .05) and not significant at the lowest |
| H2b | Response depression generalises to untrained odors in proportion to their similarity to the trained odor | APL intact vs blocked | negative slope of response change vs similarity (p < .05) |
| H3 | Repeated exposure with odor-evoked PPL1-α′3 dopamine suppresses MBON-α′3 responses to the familiar odor but not to novel odors | no dopamine, plasticity off | familiarity index > 0 (p < .05) with dopamine; not significant in either control |
| H3b | With an assumed passive recovery (τ = 60 s), familiarity decays on that time scale | none (consistency check) | descriptive |

Known limitations going in:

* Timescales are compressed relative to behavioural experiments.
* Odors are synthetic.
* MBON→MBON, MBON→DAN feedback and KC→KC connections are absent.
* Behaviour is read out by a declared comparison rule on one MBON, not by a
  modelled motor system.

## Stage 2: numerosity (designed; gated on Stage 1)

Biological motivation: flies discriminate numerical quantities depending on
their ratio, can learn to associate a quantity with sucrose reward, and
need lobula columnar LC11 neurons to do so (Bengochea et al. 2023, Cell Rep
42:112772). The pathway from LC neurons to learning centres is not yet
mapped in the model. The mushroom body's real visual input arrives through
visual projection neurons onto γd and αβp Kenyon cells (Vogt et al. 2016;
Li et al. 2020), and 140 of those VPNs are already in the shipped dataset.

**Circuit.**

1. Images go through an artificial centre-surround front end
   (`sensory.visual.DoGRetina`) to give VPN rates. This mapping is
   artificial and labelled as such.
2. VPNs connect to KCs through the connectome (VPN→KC synapses).
3. KCs connect to MBONs through plastic synapses.

Reinforcement is a PAM (reward) dopamine signal. Two alternatives will be
compared: (a) the connectome visual pathway only, and (b) the olfactory KCs
driven by a random projection of the visual features. Option (b) tests
whether the 200 visual KCs limit capacity.

**Stimuli (`sensory.visual.DotArrayGenerator`).**

* 1–5 non-overlapping dots on 32×32 images.
* Three sets: constant dot size, so total area tracks number; constant total
  area, so area is uninformative; and random sizes.
* Every image stores its total area, mean dot size and convex hull, for
  confound regression.

**Tasks.**

* T2.1 Two-alternative discrimination, n vs m: reward-paired quantity against
  an unpaired one, tested on novel dot arrangements.
* T2.2 Five-way identification, with one MBON readout per quantity.

**Pre-registered predictions and pass rules.**

* P2.1 Performance above chance (binomial p < .05, Holm) on held-out
  arrangements in the area-controlled set.
* P2.2 A ratio effect: accuracy for n vs m increases with max/min, the
  signature seen in flies.
* P2.3 Performance not explained by non-numerical cues. A logistic
  regression of the network's choices on total area, hull and density must
  not match the network's accuracy on the area-controlled set.

**Baselines.**

* Chance.
* A single-feature total-luminance classifier.
* Logistic regression on raw pixels.
* The same circuit with plasticity disabled.
* The same circuit with shuffled reward labels.
* A rate-based (non-spiking) mushroom-body abstraction, to show whether
  spiking matters.

## Stage 3: symbols (designed; gated on Stage 2)

**Stimuli.** A custom vocabulary of 8 stroke glyphs (`sensory.visual.GLYPHS`),
rendered with affine jitter: shift, scale, rotation and stroke width.

**Tasks.**

* T3.1 Recognition: which glyph? Tested on held-out jitter.
* T3.2 Symbol–quantity association: glyph k is paired with the reward
  associated with quantity k, then tested for transfer.
* T3.3 Sequences.

**Honest prior.** The mushroom body has no known mechanism for ordered
sequences or for producing written output. T3.3 and "reproduction of
symbols" need a recurrent or motor circuit, such as the central complex ring
attractor or a descending premotor readout, in which case the claim would be
about that circuit. Recognising a symbol is not treated as understanding it.

## Stage 4: operations on quantities (exploratory; gated on Stage 2)

Addition and subtraction need working memory across stimulus presentations.
The current circuit only has synaptic memory and no persistent activity, so
the expected outcome with the mushroom body alone is failure. Honeybees have been
trained to use colour as a symbol for "add one" or "subtract one" in a
delayed matching-to-sample task (Howard et al. 2019, Sci Adv 5:eaav0961).
That is a behavioural result in another species, cited here only as
motivation.
The plan is to test it, not assume it.

**Design.**

* Present quantity A, a delay, then an operator symbol and quantity B.
* Reward the correct result among two choices.
* Controls: the operator symbol shuffled; magnitude-only heuristics such as
  "choose the larger".
* Success requires beating heuristic baselines on held-out (A, B) pairs.

## Engineering track

| Item | Why it waits |
|---|---|
| GPU backend (CuPy/PyTorch) behind `Population`/`Projection` | The current CPU engine gives about 2.5 replicate-seconds per wall second for the full mushroom body. A GPU is needed for whole-brain (~139k neurons) experiments. |
| Whole-brain model (Shiu et al. 2024 table, already Brian2-equivalent semantics via `LIFParams.shiu2024()`) | Next biological expansion after Stage 2 |
| PySide6 desktop app (experiment browser, live raster, 3D viewer) | Wraps `neurofly.experiments` and `RunRecord`; build once the science interfaces are stable |
| FastAPI local research API | Same |
| Real odor response profiles (DoOR database) instead of synthetic odors | Improves biological realism of Stage 1 |
| MBON→MBON, MBON→DAN feedback; KC→KC with sign variants as an ablation | Next circuit-completeness step |
