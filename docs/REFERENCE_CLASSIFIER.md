# The reference classifier

An electron/proton classifier for the AMS-02 ECAL, rebuilt from published AMS
shower variables. It is the baseline against which new shower variables are
tested. All results on this page are exploratory and come from simulation.

Code: [`ams_two_step_classifier.py`](../src/ams_ecal/benchmarks/ams_two_step_classifier.py)
(method) and [`ams_shower_variables.py`](../src/ams_ecal/benchmarks/ams_shower_variables.py)
(variable definitions).

## Why a reference is needed

Image networks have been reported to reject more simulated protons than classifiers
built on shower variables. That alone does not show that they use new spatial
information. They may combine the same variables better, be trained on different
events, or use features that exist only in the simulation. A transparent classifier
on known variables, trained on the same events, makes it possible to test the first
two explanations.

## Method

The two steps follow S. Li et al., Radiat. Detect. Technol. Methods 8, 1614 (2024).

**Step 1** uses only the longitudinal shape: the fraction of the shower energy in
each layer. The cut keeps 99% of electrons. In the paper about 5% of protons pass.

**Step 2** is trained only on events that pass step 1, and uses the lateral shape:

| Variable | Meaning |
|---|---|
| σᵢ | Energy-weighted width of the shower in layer *i*, around the shower axis |
| r3ᵢ | Fraction of the energy of layer *i* in the axis cell and its two neighbours |
| σ_shower | Overall spread of the shower around its centre of gravity |

The shower axis is a straight line fitted separately in the x and y views, and the
two views are never mixed. Both steps are gradient-boosted decision trees.

This is a reconstruction, not the AMS classifier itself. The paper tunes its
simulated protons to flight data, which is not possible here.

## Variables under test

Every version uses the same events, the same step 1 and the same model settings.

| Version | Added to the step 2 variables | Question |
|---|---|---|
| A | nothing | The reference |
| B | Energy fraction within 1, 5, 9 and 17 cells of the axis | Is there information beyond the three-cell core? (primary comparison) |
| B1, B5, B9, B17 | One of these fractions | Which distance matters? |
| C | Energy concentration at 9 to 72 mm, mean distance between deposits | Do concentration variables help? |
| S | One slope of energy fraction against distance | Is a single scaling number enough? |
| A_r | Energy fraction of each layer | Does step 2 still need the longitudinal shape? The paper can be read either way |

## Samples

Geant4 events with inclined incidence up to 25° and entry over the full face. The
classifier uses reconstructed energies from 400 to 2000 GeV.

| Sample | Electrons | Protons | Use |
|---|---:|---:|---|
| Pilot | 1,500 | 6,000 | Training |
| Additional training events | 2,000 | 12,000 | Training |
| Evaluation | 1,250 | 6,100 | To be evaluated once |
| **Training events after selection** | **2,329** | **2,966** | Inside the ECAL and the energy range |

The evaluation sample has not been used with this classifier. Its events were used
in earlier tests of this project, so it is not an untouched validation sample.

## Decision rules

These were fixed before any second-step model was evaluated.

- **Minimum sample.** Step 2 is trained only if at least 100 training protons
  survive step 1. The number is a project choice without an external basis.
- **Measure.** The number of protons that pass both steps when 90% of all
  evaluation electrons pass (65% as a second working point).
- **Useful variable.** A version is useful if fewer protons pass than in A, and no
  stress test changes its electron efficiency by more than one percentage point.
- **Uncertainty.** Exact binomial intervals, a paired exact test against A and a
  bootstrap over the training events are always reported, so that a difference of
  a few protons is not read as a gain.

The stress tests change the evaluation events while the trained models stay fixed:

| Stress | Size | Basis |
|---|---|---|
| Proton core fraction | ± 0.044 | Our simulation against flight data in one layer (Li et al., Fig. 5a), applied to all layers as a simplification |
| Electron core fraction | ± 0.007 | Largest difference between our simulation and flight data |
| Photoelectrons per minimum-ionising particle | 10 and 8 | The two published AMS values |
| Fibre saturation | switched off | Nominal value fitted to a published AMS curve |
| Readout threshold | 0.1 to 1.5 MeV | Scan around the nominal 0.5 MeV; the AMS value is unpublished |

## Results so far

Training events only.

**The minimum sample is not reached.** 60 of 2,966 protons survive step 1, and 56 to
70 with seven other random splits. Step 2 was therefore not trained and the
evaluation sample was not opened. With the 550 pilot electrons alone the count is
108, but it varies between 75 and 119 because the 99% cut then rests on five or six
electrons. That number is not used.

**The survivors interact early.** The median depth of the first interaction is 21 mm,
against 61 mm for rejected protons (one-sided Mann–Whitney p = 8 × 10⁻¹⁷). This
agrees with the description by Li et al.

**A larger neutral-pion share is not established.** The median share is 0.24 against
0.20 (p = 0.06). Only pions from the first interaction are counted.

Outputs: [`step2_survivor_count.json`](../results/decision_checks/2026-12-10_step2_survivor_count.json),
[`step1_survivor_physics.json`](../results/decision_checks/2026-12-10_step1_survivor_physics.json).

## Open points

- More protons that survive step 1 are needed before step 2 can be trained.
- The simulated protons are not tuned to flight data.
- The published electron cuts of Crespo Roces (2013) are not yet reproduced. The
  first attempt used different variable definitions. The corrected version passes
  77% of electrons against 80 to 86.5% published, but the corrections were chosen
  after seeing the result.
- Too few evaluation protons are available to measure a rejection near 10⁴. This
  study can compare variables; it cannot quote an AMS rejection power.
