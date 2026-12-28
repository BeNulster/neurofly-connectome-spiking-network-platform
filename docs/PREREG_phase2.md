# Pre-registration: Phase 2 confirmatory replications (R1, R2)

Status: **written and committed before any R1 or R2 simulation was run.**
The analysis code that implements these rules is `neurofly/experiments/phase2.py`
(constants `R1_CONFIG`, `R2_*`), committed together with this file. Changing
any of the values below after the runs would be a protocol deviation and must
be reported as such.

## Background and motivation

Two v0.1 hypotheses failed their pre-registered rules on one component each,
with effect sizes that suggest low power rather than absence of an effect:

* H1, backward-pairing component: memory index (MI) −0.092, sign-flip
  p = 0.059, d_z = −0.51, n = 16.
* H2: intact − blocked MI at cosine 0.9: d_z ≈ 0.44, Holm p = 0.516, n = 8
  odor pairs per cell.

These replications use new seeds, larger samples and a reciprocal
(counterbalanced) design, and are run on the v0.2 circuit. They are reported
whatever their outcome. Neither R1 nor R2 gates Stage 2.

### Circuit (fixed for R1 and R2)

* FlyWire 783 right mushroom body as shipped in `data/flywire_mb_right_783/`.
* v0.2 calibration in `data/calibration/mb_calibration.json`, refitted with
  the corrected olfactory-KC definition (v0.1 counted the 61 visual KCab-p
  cells as olfactory). The calibration targets and procedure are unchanged
  (APL gain → 7.5% olfactory KCs respond; α′β′ gain → equal class response
  fractions; KC→MBON scale → 30 Hz median readout response). The refitted
  calibration file is committed before R1 and R2 run.
* Plasticity parameters unchanged from v0.1: A_dep 0.02, A_pot 0.005,
  τ_pre 300 ms, τ_DA 300 ms, w_max = 2·w0, multiplicative soft bounds.

### Sample sizes

From 80%-power normal approximations to the one-sample t-test on the v0.1
effects, rounded up for the t distribution:

* R1: d_z = 0.51, α = 0.05 two-sided → n ≈ ((1.96 + 0.84)/0.51)² ≈ 30 → **32**
  odor pairs per condition.
* R2: d_z = 0.44, α = 0.05/4 = 0.0125 two-sided (Holm, worst case) →
  n ≈ ((2.50 + 0.84)/0.44)² ≈ 58, about 62 with the t correction → **64** odor
  pairs per similarity level.

### Reciprocal design

In both experiments, every second odor pair (pairs 1, 3, 5, …) swaps the roles
of its two odors (CS+ ↔ CS− in R1; A ↔ A′ in R2). The same pair, with the same
role assignment, is used in every condition of that experiment. The memory
index is defined by role, so the analysis is unchanged; the swap removes the
systematic pre-training imbalance seen in v0.1 (choice index +0.4 to +0.6)
and, in R2, balances "pure" versus "morphed" odors between A and A′.

## R1: backward pairing

**Hypothesis.** Presenting dopamine (PPL1-γ1pedc, 30 Hz, 300 ms) *before* an
odor potentiates the KC→MBON-γ1pedc>α/β synapses of the odor-activated KCs, so
the MBON response to that odor rises relative to the unpaired odor
(MI < 0), as reported for backward pairing by Handler et al. (2019).

**Design.** E1 protocol exactly as in v0.1 (3 training iterations; CS+ trial
= 300 ms dopamine (backward only), 100 ms gap, 200 ms CS+, 300 ms CS+ with
dopamine (paired only); CS− trial 500 ms; readout MBON11 spike counts, two
300 ms test presentations per odor before and after training). Conditions:
`paired` (positive control) and `backward`.

* n = 32 odor pairs per condition, 64 replicates in one batch (≤ 128).
* Seed **41017** (network noise and odor draws), never used before.
* Reciprocal roles as above (16 original, 16 swapped pairs).

**Analysis.**

* Per replicate: MI = (R−post/R−pre − 1) − (R+post/R+pre − 1), using the
  mean of the two test presentations.
* Test: two-sided sign-flip test of mean MI = 0 (n = 32 > 16, so Monte Carlo
  with 20,000 random sign patterns, RNG seed 0), as implemented in
  `neurofly.analysis.stats.one_sample`. 95% bootstrap CI (10,000 resamples)
  and Cohen's d_z are reported.

**Pass rule (R1).** Backward mean MI < 0 **and** sign-flip p < .05.
Single test; no multiple-comparison family.

**Manipulation check (reported, not part of the pass rule).** Paired MI > 0,
p < .05. If the paired condition fails, R1 is reported as uninterpretable
in addition to its pass/fail outcome.

**Secondary (descriptive only).** Paired − backward MI; CS+ and CS− response
changes; pre- and post-training choice indices; MI separately for original and
swapped role assignments; weight changes of CS+-activated vs other KC
synapses.

## R2: APL feedback and odor similarity

**Hypothesis.** APL feedback inhibition keeps KC odor codes sparse and
decorrelated. Blocking it impairs learned discrimination of similar odors more
than of dissimilar odors (Lin et al. 2014).

**Design.** E2 protocol exactly as in v0.1 (pre-training KC measurement: one
300 ms presentation of A and of A′; MBON11 tests twice per odor before and
after training; training 3 × (A+ trial = 200 ms A, then 300 ms A with PPL1-γ1pedc
dopamine at 30 Hz; A′− trial = 500 ms A′)). Odor pairs are built by morphing to
a target cosine similarity ± 0.02.

* Similarity levels: cosine 0.3, 0.6, 0.8, 0.9.
* APL intact vs blocked (APL→KC gain 0), the same odor pairs in both.
* **64 odor pairs per level**, i.e. 512 replicates in four chunks of 128
  (one chunk per level: 64 pairs × 2 APL conditions).
* Chunk seeds **52001, 52002, 52003, 52004** for levels 0.3, 0.6, 0.8, 0.9
  (network noise and odor draws), never used before.
* Reciprocal roles as above.

**Analysis.**

* Per replicate MI as in R1 (A = trained, A′ = untrained, by role).
* Per odor pair: D = MI(intact) − MI(blocked).
* R2a: at each level, two-sided sign-flip test of mean D = 0 (n = 64, Monte
  Carlo, 20,000 sign patterns, seed 0). Holm correction over the **four
  levels** (family of 4).
* R2b: OLS slope of D on the pair's *achieved* cosine similarity, pooled over
  all 256 pairs. Two-sided permutation test: D permuted across pairs, 20,000
  permutations, seed 0, p = (#{|slope_perm| ≥ |slope_obs|} + 1)/(20,000 + 1).

**Pass rules.**

* **R2a**: mean D at cosine 0.9 > 0 **and** Holm-adjusted p < .05.
* **R2b**: slope > 0 **and** permutation p < .05.

R2b replaces the v0.1 rule "not significant at cosine 0.3", which treated a
non-significant result as evidence of no effect.

**Secondary (descriptive only).** KC response fraction, Pearson correlation
and Jaccard overlap of the KC responses to A and A′, by level and APL
condition; blocked − intact KC correlation per level; MI per cell.

## What will not be done

* No additional replicates, seeds or chunks after seeing the results.
* No change of parameters, protocols, readouts or analyses to obtain a pass.
* No exclusion of replicates. A replicate whose pre-training response is 0
  contributes through the 1e-9 floor of the ratio, as in v0.1; the number of
  such replicates is reported.
* Failures are reported as results in `docs/RESULTS_v0.2.md`.

## Exploratory analyses in the same phase (not confirmatory)

Labelled *exploratory* wherever they appear; no pass/fail claims:

* Plasticity-parameter grid: A_pot/A_dep ∈ {0.25, 0.5, 1} (A_dep = 0.02),
  τ_pre ∈ {150, 300, 600} ms, τ_DA ∈ {150, 300, 600} ms; E1 paired and
  backward, n = 16 reciprocal pairs per cell, seed 63001 in every cell.
* Wiring control: degree-preserving shuffle of PN→KC partners (each KC keeps
  its synapse counts; presynaptic PNs redrawn uniformly without replacement;
  signs follow the new PN), 3 shuffles (seeds 74001–74003) against the real
  connectome; E2 protocol with APL intact, 32 reciprocal pairs per level,
  seed 75001.
