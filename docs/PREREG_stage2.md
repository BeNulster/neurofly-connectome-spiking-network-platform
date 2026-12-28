# Pre-registration: Stage 2, numerosity pilot (T2.1)

Status: **written and committed before the Stage 2 experiment (`neurofly stage2 run`) was run.**
The Stage 2 calibration (`neurofly stage2 calibrate`, record
`runs/20261207T200935Z_stage2_calibration_33abc580`) had been run. It fits two input
gains to a KC response-fraction target and uses no learning, labels or test images.
A feasibility check on the calibration images had been looked at. It showed that the
untrained readout response rises with total luminance, which is the confound this design
controls for. No T2.1 training or test trial had been simulated.

The analysis code that implements the rules below is `neurofly/numeracy/analysis.py` and
`neurofly/experiments/stage2.py` (constants marked "pre-registered"). Both are committed
together with this file. Changing a value below after the run is a protocol deviation and
will be reported as one.

## Question

Can the connectome mushroom body, using its own dopamine-gated plasticity, learn to choose
the image with the rewarded *number* of dots (1–5) rather than the image with more or less
luminance, total area, dot size or spread? The test is whether that preference survives on
held-out images where total dot area is equal across numbers.

This tests numerosity *discrimination*. It is a precondition for, and much weaker than,
arithmetic. A pass would not show that the circuit counts. A failure would show that this
circuit, with this front end and protocol, does not discriminate number once
area cues are removed.

## Circuit and inputs (fixed)

* **Network:** FlyWire 783 right mushroom body with the v0.2 calibration
  (`data/calibration/mb_calibration.json`). Plasticity parameters as in Stage 1.
* **Pathway A (main, connectome input):**
  * Dot images (32×32) go through the DoG retina into 140 VPNs. Each VPN has an
    *artificial* receptive field (8 random DoG features), per-channel p99 normalisation and
    rates of 5–150 Hz.
  * VPNs project to KCs through the FlyWire VPN→KC projection (866 connections), scaled by
    `scale_vpn_kc` = 1.016378 (calibrated so that 7.5% of visual KCs respond; achieved
    7.44%).
  * Front-end seed 81001: normalisation images 81001, VPN receptive fields 81002, PN-type
    receptive fields 81003.
* **Pathway B (descriptive comparison only):** the same image features are projected
  *randomly* onto the 84 PN types, with input gain `pn_gain` = 0.917784 (calibrated to 7.5% of
  olfactory KCs; achieved 7.49%). Pathway B results are reported but carry no pass/fail rule.
* **Readout compartment (connectome):**
  * The MBON type with the most two-step VPN→KC→MBON input is **MBON05** (γ4>γ1γ2).
  * Its reinforcing DANs are the smallest set of DAN types that supply ≥ 80% of the DAN→MBON05
    synapses: **PAM08 and PAM07**.
  * Both choices come from `neurofly.numeracy.task.select_visual_readout()`. No other
    compartment was examined for performance.
* **Choice rule (declared):** of two test images, the network chooses the one with the
  *lower* MBON05 spike count over 300 ms. Dopamine-paired learning depresses KC→MBON05
  synapses. Equal counts are ties.

## T2.1 design

* **Pairs (ratio):** 1v2 (2), 2v3 (1.5), 3v4 (1.33), 4v5 (1.25), 1v3 (3), 2v4 (2), 1v4 (4),
  2v5 (2.5).
* **Replicates:** 16 per pair, 128 in one batch. Replicate *b* is trained on pair
  `PAIRS[b // 16]`. Even *b* are rewarded on the larger number, odd *b* on the smaller (8 + 8,
  counterbalanced).
* **Training:** 4 pairings.
  * Each pairing is 500 ms of the rewarded-number image with PAM08+PAM07 at 30 Hz from
    200 ms to 500 ms, then 500 ms of the other-number image without dopamine.
  * Pairing *k* uses the `constant_dot` set when *k* is even and `random` when *k* is odd.
  * Every training image is a new arrangement.
* **Test:** after training, with no dopamine during tests (as in Stage 1, so the
  dopamine-gated rule does not change weights during testing).
  * In each of the three sets (`constant_dot`, `constant_area`, `random`), 10 test trials per
    replicate. Each trial is one large-number and one small-number image of the replicate's
    pair, each shown for 300 ms.
  * Test images come from a separate random stream (`[83001, 2]`), so no test arrangement
    is ever seen in training. `constant_area` was never used in training.
* **Seed 83001:** stimulus plan, network noise, label shuffles (`[83001, 3]`).
* **Conditions** share the plan and seed (common random numbers):
  1. `A_trained` (**confirmatory**)
  2. `A_plasticity_off` (learning rule disabled)
  3. `A_shuffled_labels`: on each pairing and replicate, which image receives dopamine is
     swapped with probability 0.5
  4. `B_trained`
  5. `B_plasticity_off`
* **T2.2 (five-compartment numerosity task)** is **not run**. The criteria (≥ 300 visual-KC
  synapses, dominant DAN share ≥ 0.5, distinct dominant DAN types) yield only four suitable
  compartments (MBON05, MBON09, MBON11, MBON07), and T2.2 was conditional on P2.1 anyway.

## Confirmatory hypotheses and pass rules (condition `A_trained` only)

The three tests form one hypothesis family. Each has its own rule, and **Stage 2 passes only
if all three pass.**

**P2.1: discrimination with total area controlled.**
* For each of the 8 pairs, take the replicates' `constant_area` test trials, excluding ties.
* Test accuracy > 0.5 with a one-sided exact binomial test: n = number of non-tied trials,
  up to 16 × 10 = 160 per pair.
* Holm correction over the 8 pairs.
* **Pass if ≥ 1 pair has Holm-adjusted p < .05.**
* Also reported, but not part of the rule: a sign-flip test of replicate-level accuracy − 0.5
  (replicates as units).

**P2.2: ratio effect.**
* On `constant_area` non-tied trials, fit a logistic regression of correctness on
  log(larger/smaller) of the replicate's pair.
* p comes from a two-sided permutation test that permutes the pair assignment across the 128
  replicates, so trials stay clustered within replicates. Use 10,000 permutations, seed 0, and
  p = (#{|slope_perm| ≥ |slope_obs|} + 1)/(10,000 + 1).
* **Pass if slope > 0 and p < .05.**

**P2.3: beats non-numerical cues.**
* The confound model is an L2 logistic regression per pair on the differences in total area,
  mean dot area and convex-hull area.
* It is trained on 400 training-distribution image pairs per numerosity pair (200
  `constant_dot` + 200 `random`, seed 84001), with presentation order randomised and the
  penalty chosen by 5-fold cross-validated log-likelihood from {1e-3, …, 100}.
* It is applied to the replicates' own `constant_area` test trials, choosing the image it
  identifies as the rewarded number.
* Difference = network accuracy − confound accuracy per replicate, with a 95% bootstrap CI
  (10,000 resamples of replicates, seed 0).
* **Pass if the CI lower bound > 0.**

## Baselines (descriptive; same test trials, same choice scoring)

* **Chance:** 0.5.
* **Luminance learner:** chooses the test image whose total luminance lies in the direction
  that separated its own rewarded and unrewarded training images.
* **Pixel logistic regression, matched experience:** L2 = 1.0, trained on the replicate's own
  8 training images.
* **Pixel logistic regression, data-rich:** 800 images per pair, penalty chosen by CV from
  {0.1, 1, 10, 100}.
* **Confound model** as in P2.3, reported on all sets.
* **Rate-based mushroom body abstraction:**
  * random expansion (each unit samples 6 inputs), k-WTA at 7.5%, and multiplicative
    depression by η = 0.1 of the units active for each rewarded image;
  * the lower summed output is chosen;
  * two sizes: 209 units on the VPN activations, and 2386 units on the PN activations.
* **Network controls:** plasticity off and shuffled labels (above).

## Secondary analyses (descriptive)

* Accuracy per set and pair for every condition and baseline.
* Tie fractions.
* Readout rates and KC activity fractions.
* Relative change of KC→MBON05 weights.
* Logistic models of the network's *own choices*, comparing number only, non-numerical
  features only, and both (5-fold CV accuracy; per set and pooled).
* KC-code Jaccard overlap for images with the same number versus different numbers.

## What will not be done

* No additional replicates, pairings, seeds, sets or test trials after seeing the results.
* No change of readout, DAN set, choice rule, gains, protocol or analysis to obtain a pass.
  No replicate exclusions.
* Failures are reported as results in `docs/RESULTS_v0.2.md`.

## Consequence for later stages

The original plan ran Stage 3 (symbols) only if P2.1–P2.3 all pass. After this file was
drafted, the user asked that the platform be made able to do basic arithmetic whatever the
Stage 2 outcome. That work is a separate stage (Stage 4: arithmetic extension) with its own
pre-registration, written before its runs. It adds circuitry that the mushroom-body
connectome does not contain, and it is labelled as such. The Stage 2 result is reported
unchanged either way.
