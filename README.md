# AMS-02 ECAL Research

Separating electrons from protons by the shape of their showers in the
electromagnetic calorimeter (ECAL) of the AMS-02 experiment, using detailed
Geant4 simulation.

**Question.** Published AMS classifiers describe a shower with a few physical
variables: how the energy is shared between layers, how wide the shower is, and
how much energy lies in its core. Is there spatial information in the ECAL that
these variables miss, and does it survive known errors of the simulation?

**Approach.** Rebuild a published AMS classifier as a transparent reference,
then add one group of shower variables at a time and measure what changes.

> **Status, December 2026.** The first step of the reference classifier is
> trained and checked. The second step is not trained yet: too few simulated
> protons survive the first one (60, against a required minimum of 100). There
> is **no classifier performance result yet**. Everything here is simulation;
> no AMS data are used.

## Contents

- [Background](#background)
- [Current work: the reference classifier](#current-work-the-reference-classifier)
- [Earlier work: multiscale shower structure](#earlier-work-multiscale-shower-structure)
- [Simulation](#simulation)
- [Repository layout](#repository-layout)
- [Installation and use](#installation-and-use)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [References](#references)

## Background

AMS-02 is a particle detector on the International Space Station. Its ECAL is a
block of lead and scintillating fibres. A particle that enters it can start a
*shower*, a cascade of secondary particles, whose energy is read out as an image
of 18 layers with 72 cells each.

| ECAL property | Value |
|---|---:|
| Active volume | 648 × 648 × 166.5 mm³ |
| Readout | 18 layers × 72 cells, 9 mm cells |
| Depth for electromagnetic showers | 17 radiation lengths |
| Depth for hadronic showers | about 0.6 interaction lengths |

Successive pairs of layers measure x and y in turn, so the 18 × 72 image is a
stack of one-dimensional views, not a picture of a plane.

Cosmic-ray protons far outnumber electrons and positrons, so an electron
measurement must reject almost all protons. Most are easy to recognise, because
they cross the ECAL without a shower or shower late. The hard ones interact in
the first layers and give much of their energy to a neutral pion, which decays
to photons and starts an electron-like shower (Li et al. 2024).

## Current work: the reference classifier

The reference follows the two-step boosted decision tree of Li et al. (2024).

| Step | Input | Purpose | State |
|---|---|---|---|
| 1 | Energy fraction of each layer | Remove easy protons, keep 99% of electrons | Trained and checked |
| 2 | Width per layer, three-cell core fraction per layer, overall spread | Separate the remaining, electron-like protons | Written and tested, **not trained** |

Once step 2 can be trained, the same events and model settings are used with
extra variables added to it:

- the energy fraction within 1, 5, 9 and 17 cells of the shower axis;
- the energy concentration at 9 to 72 mm and the mean distance between deposits;
- a single slope that summarises how the energy grows with distance.

Each version is then tested against simulation errors of a known size, such as a
shifted core fraction, fewer photoelectrons or a different readout threshold.

What has been measured so far, on training events only:

- **Step 1 leaves 60 of 2,966 protons.** With other random splits the count is
  56 to 70, so the shortage is not an accident of one split.
- **The survivors are the expected kind.** They interact early: the median depth
  is 21 mm, against 61 mm for the rejected protons. The expected excess of
  neutral-pion energy is not established (p = 0.06).

Definitions, samples, decision rules and open points are in
[`docs/REFERENCE_CLASSIFIER.md`](docs/REFERENCE_CLASSIFIER.md).

## Earlier work: multiscale shower structure

The project began with a different question: do showers have a multiscale or
fractal structure that helps particle identification? The work up to November
2026 tested this with generalised dimensions (D₀, D₁, D₂). It did not reach a
usable answer in either direction.

| Question | Outcome |
|---|---|
| Do D₀, D₁, D₂ separate electrons from protons? | D₁ and D₂ differ at equal cell count and visible energy (exploratory, matching chosen after seeing the data; computed with the x and y views mixed). |
| Do they add information to 24 conventional variables? | No gain was seen, but the result is **unverified**: the readout version mixed the x and y views, and the chosen threshold had no physical basis. |
| Are electron showers fractal? | **Undecided.** A first positive reading was withdrawn, because the comparison sample itself created most of the signal. A second test failed on synthetic showers. |
| Are fractal features more efficient? | No advantage shown. Simple per-layer variables did as well or better and are much cheaper to compute. |

Two lessons led to the present approach. Conventional variables already separate
the simulated samples almost perfectly, so a new variable has to be tested on
the protons that are really difficult. It also has to be compared with the
variables AMS uses. The multiscale idea remains as one group of extra variables
in the reference classifier. Quantum machine learning, an early long-term goal
of the project, has not been started.

## Simulation

- **Geant4 (main tool).** Geant4 11.4.1 with a fibre-level model of the ECAL.
  The realistic samples use inclined particles up to 25°, entry over the full
  face and continuous energy spectra.
- **Detector response.** Photoelectron statistics, readout threshold and an
  effective fibre saturation fitted to a published AMS curve.
- **Fast parametric simulation (paused).** Not used for any performance claim,
  because it does not reproduce the number of hit cells in Geant4.

Without saturation, the energy of the hottest cell agrees with the published AMS
simulation within 3% (200 to 800 GeV, normal incidence). When the published
electron cuts of Crespo Roces (2013) were first applied, no simulated electron
passed. This was traced mainly to different variable definitions, and it remains
an open check.

## Repository layout

```text
src/ams_ecal/
├── detector/               geometry, event format, readout and detector response
├── geant4_simulation/      Geant4 backend and simulation truth
├── benchmarks/             AMS shower variables, reference classifier, earlier classifier tests
├── inference/              confidence limits, permutation tests, cross-fitting
├── multiscale_estimators/  generalised dimensions and their control tests
├── electron_model/         fast electron simulation (paused)
├── electron_studies/       studies behind the electron model
├── proton_model/           fast proton simulation (paused)
└── validation/             dataset checks and access control for sealed samples
tests/                      unit and control tests, same folders as the source
configs/                    geometry and simulation settings
notebooks/                  00 to 08: step-by-step explanations of the finished models
results/                    tables, figures and the scripts of individual checks
research/                   research log, research graph, data manifest, sealed-sample records
docs/                       description of the current work
```

## Installation and use

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Chagatai404/ams-ecal-research.git
cd ams-ecal-research
uv sync --group geant4 --group validation
uv run pytest -q
```

The simulated events are too large for the repository. They are regenerated from
the files in `configs/`. A small batch of four protons as a first test:

```bash
uv run python -m ams_ecal.geant4_simulation.geant4_backend run \
  --pilot-config configs/geant4_realistic_regime_training_proton.yaml \
  --sample t01 --energy 400 --events 4 --workers 2 --out test_batch
```

The full samples are produced by the `configs/run_*` scripts and take many CPU-hours.

With the pilot and training samples in `data/`, this repeats the step 1 count
quoted above:

```bash
uv run python -m ams_ecal.benchmarks.ams_two_step_classifier data --out survivors.json --count-survivors
```

## Documentation

| Document | Content |
|---|---|
| [`docs/REFERENCE_CLASSIFIER.md`](docs/REFERENCE_CLASSIFIER.md) | The current work in detail |
| [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md) | How evidence is labelled, tested and accepted |
| [`research/COMPLETED_WORK.md`](research/COMPLETED_WORK.md) | Full research log: every result, registered test, decision and correction |
| [`notebooks/`](notebooks/) | Introduction to the detector, the event format and the shower models |

## Limitations

- All results come from simulation. They are not AMS performance figures.
- Geant4 models of proton showers differ from data and from each other.
- Several AMS readout parameters are unpublished and are varied, not known.
- Two Geant4 validation samples are sealed and have never been opened. No result
  here is called validated.

This is an independent academic project. It is not an official AMS Collaboration
product and is not endorsed by AMS-02, CERN or NASA.

## References

- S. Li et al., *Improvement in the electron/positron proton separation based on
  the Electromagnetic Calorimeter of the Alpha Magnetic Spectrometer*, Radiat.
  Detect. Technol. Methods 8, 1614 (2024),
  [doi:10.1007/s41605-024-00475-8](https://doi.org/10.1007/s41605-024-00475-8).
- R. K. Hashmani, E. Akbaş, M. B. Demirköz, *A Comparison of Deep Learning Models
  for Proton Background Rejection with the AMS Electromagnetic Calorimeter*,
  [arXiv:2402.16285](https://arxiv.org/abs/2402.16285) (2024).
- D. Crespo Roces, *AMS-02 detector capabilities for cosmic ray positron
  measurements*, PhD thesis (2013).

Sources for individual parameters are given in the code, the configuration files
and the research log.

## License

Apache License 2.0, see [`LICENSE`](LICENSE).
