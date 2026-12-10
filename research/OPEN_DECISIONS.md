# What is waiting to be decided, and what comes next

_Consolidated 2026-10-21; updated 2026-10-22 (R-A round, EXP-010, EXP-011 pilot) and 2026-11-09 (realistic regime, EXP-015 to EXP-018; section 0). Companion file: `COMPLETED_WORK.md` (what has been done, tested and decided). Status words: DECIDE (waits for the researcher) · TODO (planned, not run) · BLOCKED (named blocker) · GAP (fact not verified). Nothing here is accepted until the researcher says so; every duration and cost is an estimate, not a measurement._

_Design and evidence records behind each item are in the Obsidian vault, `01 Projects/AMS ECAL QML/Research Records/` (names in brackets below)._

## 0e. State after the 2026-11-23 status review

The review was done by the agent and covers status, an independent literature pass and a defence brief. It is published as a private claude.ai page, https://claude.ai/artifact/YYdT7XgUEGpTRMyyFD66tQ. Nothing in it is accepted until the researcher decides.

**Correction to 0d.**
- The EXP-022 gate FAILED, but the cause is NOT isolated, so "undecidable at 3 mm voxels" is withdrawn (`COMPLETED_WORK.md` 4.9 and 7).
- A review check found three faults in the gate itself:
  - a normalisation bias;
  - a planted "known fractal" that does not scale over the window even before voxelisation;
  - a random catalogue that does not match the control's density.
- Check: `results/decision_checks/2026-11-23_exp022_gate_review_check.py` (with its `.json`).

**Live blockers, in order.**
1. **The evaluation sample.** Conventional variables reach AUC 0.998 on the matched simulated subset. TRD tagging of flight data stops working above about 100 GeV (Hashmani 2024, ISS-data section, read in the PDF). Question for the AMS group (0b item 9).
2. **View mixing in the readout D_q (0b).** Needs a per-view or 3D re-analysis.
3. **No valid two-point gate.** The 0d resolution scan below would inherit the same faults.
4. **Particle type is entangled with primary energy** (0b item 3; item 3 below).
5. **AMS-internal parameters and the official MC** (0b item 5).

**DECIDE (each is the researcher's call; nothing is running).**
- **A fixed two-point gate, or drop the two-point route.** This is a new registration, about a day of synthetic work. A fixed gate needs:
  - DR normalised consistently, or the 2 Σp² bias subtracted;
  - controls whose scaling is verified before voxelisation;
  - a catalogue drawn from each control's own smoothed density;
  - replicates passed through `decide`.

  Even fixed, it covers only about one decade (3 mm to about 50 mm), so it can show at best "consistent with scaling", never "fractal" (Malcai et al. 1997).
- **Direction (review section 5).** The options are not exclusive:
  - A: a methods-and-null paper;
  - B: keep the fractal hypothesis behind a fixed gate;
  - C: move the benchmark to the electron-like proton tail, on a sample the group accepts.
- **Per-view re-analysis** of the EXP-015/018/019 readout class comparison.
- **Reproduce or drop** the EXP-020/021 numbers labelled "adversary probe, not reproduced" before anything is presented.

**Record integrity (found 2026-11-23).**
- Research OS marks the record `realistic-regime-multiscale` as deleted. Section 0 and `COMPLETED_WORK.md` 4.7 cite it for quoted decisions. Only the researcher can restore it, from the workspace menu.
- The project's claims ledger was empty. The defence practice started on 2026-11-23 enters the headline claims.
- Three commits on `realistic-regime-pilot` (`11cd297`, `089f685`, `2bf1845`) are not pushed. Pushing is the researcher's call.

**Superseded items in section 1 (kept for history, no longer blocking).**
- Item 2, the 3D control design: settled by EXP-016, usable at 27-160 mm.
- Items 4 (energies) and 7 (DECIDE-9): done by EXP-015 and the powered production.
- Item 5, P5 as registered: re-specified in practice by EXP-023.
- Item 3, R-A: closed.
- Item 1 names old branches; the live push question is the one above.

## 0d. State after 2026-11-15 (EXP-022 gate, EXP-023)

- ~~EXP-022 at 3 mm voxels is UNDECIDABLE~~ (withdrawn 2026-11-23, see 0e).
  - The synthetic gate never recognised a known fractal in any of the tried revisions (`COMPLETED_WORK.md` 4.9).
  - The review found the gate itself faulty, so the failure is not attributed to resolution.
  - The real-shower run was not done.
- **DECIDE: a synthetic resolution scan**: the same gate on finer synthetic voxels, e.g. 1.5 and 0.75 mm. Synthetic only; hours of compute. As specified it would inherit the gate's faults and be uninformative. It is meaningful only after a fixed gate (0e).
- **DECIDE: sub-millimetre core scoring in Geant4** (new production), only if a fixed gate's scan says it would decide.
- EXP-023: fractal features alone are not more sample- or compute-efficient than conventional ones; the combined gain is matched by the cheaper per-layer baseline. A confirmatory version needs fresh events.
- GAP: primary texts of Landy-Szalay 1993, Soneira-Peebles 1978 and the integral constraint (Peebles 1980) are not in the library; ask the researcher for the PDFs.

## 0c. State after 2026-11-13: the fractal question (EXP-020) and the fair baseline (EXP-021)

Researcher's direction, 2026-11-13: Experiment A (are EM showers fractal?) is the priority; stop developing more detailed simulations; prepare tangible results for the physicists' meeting next week; a fractal-specific ML architecture is planned later, so the hypothesis must be proved or disproved. Results and the retraction are in `COMPLETED_WORK.md` 4.8.

**Where it stands.** On existing Geant4 events, nothing establishes structure beyond the smooth shower envelope (the first positive reading came from the null itself and was retracted), and 3 mm voxels cannot test a scaling law for shower-sized objects at all. "Disproved" is NOT the reading: the test as built cannot decide. A fractal-specific architecture has no supporting evidence from this simulation yet.

**DECIDE (each is the researcher's call; nothing is running):**
1. **A null without within-ring gradient** (analysis only, existing events, hours): either azimuth-only repositioning at each deposit's own radius, or a per-event energy- and occupancy-matched smooth reference. Without it, Q1 stays undecidable.
2. **A cluster-preserving null** (move connected clusters, not single voxels), to separate trivial track contiguity from hierarchical branching, which is what "fractal" would mean here.
3. **A planted control that keeps each deposit's energy attached** and reports its realised contrast, so a power statement becomes possible.
4. **Sub-millimetre truth scoring** (a simulation change, outside the current "no more simulation development" direction): the only way to widen the scale range below 9 mm, where a scaling law could in principle be seen.
5. **EXP-021 next step, if any:** a confirmatory residual screen on fresh events, with the scale fixed in advance at 72 mm; and a population that is not near-separable by B0+ (the question for the AMS group about an accepted evaluation sample still stands, 0b item 9).
6. **For the meeting:** what can be presented is the method, the calibration that rules out a scaling-law test at this resolution, and the null-leakage lesson. The figures are `results/em_scaling/exp020_fig_null_leakage.png`, `exp020_fig_local_slopes_rung2.png` and the rung-0b calibration; the earlier "structure detected" figures sent on 2026-11-13 are superseded.

## 0. State after 2026-11-09 and the next steps (presentation Thursday 2026-11-12)

**Where it stands (details and numbers in `COMPLETED_WORK.md` section 4.7; quoted decisions in Research OS record `realistic-regime-multiscale`; branch `realistic-regime-pilot`, pushed).** Realistic-regime Geant4 option built and checked; EXP-015 pilot produced (1,500 electrons, 6,000 protons) and analysed: the pre-stated matching was not testable, the post-hoc pooled matching shows D1/D2 (not D0) differences at equal occupied cells and scintillator energy that survive photoelectron smearing (EXPLORATORY). EXP-016: 3D estimator usable at 27-160 mm, matching on occupancy and deposit insufficient for P1. EXP-017: our Geant4 matches the AMS MC without saturation within 3%; effective per-fibre saturation e_s = 260 MeV (shape off by 4-6% at 200-400 GeV). The Win32 event display does not draw interactively (offscreen PNG works). **EXP-018** (registered 15f2e58a0b3d34d3, commit 9ecd16a): on the matched hard subset (191 electrons, 206 protons, mostly 0.4-4 TeV) D0/D1/D2 added **nothing** to 24 conventional variables: log-loss change +0.0065, 95% interval -0.0065 to +0.0195. The controls passed. The interval excludes gains larger than about 0.0065 in log-loss (a gain is minus the change, so the lower limit bounds it); smaller gains remain possible. This is a low-power null, not a demonstration of no information (`COMPLETED_WORK.md` 4.7).

**Update 2026-11-11.**
- **Powered production done.** Protons: 6,100 at 0.8-8 TeV. Electrons: 1,100 at 0.4-2 TeV.
- **EXP-019 (registered 4efe4d15d845e6aa, commit 03cac63) supersedes EXP-018.**
  - On 448 fresh electrons and 640 protons: registered label "no gain as large as 0.010", change +0.0012 (-0.0048 to +0.0072), with the controls passing. **Unverified as of 2026-12-10:** delta_min had no stated basis and the readout D_q mixes the x and y views; redo per view or in 3D before drawing any conclusion.
  - Under photoelectron smearing and fibre saturation (amendment 08f86018f9ec1a6a) the results are inconclusive, leaning toward a small gain.
  - The pooled pilot + fresh secondary is not readable, because its same-class null failed.
- **Next decisions:** see steps 3-5 below. A new open question: whether multiscale features matter under realistic readout noise, which needs its own powered design.

**Done since the list was written (2026-11-09).**
- **Presentation material (former step 1).** A 17-slide deck for Thursday covers motivation, method, Phase 1, the realistic regime, EXP-015 to EXP-018, the claims, the plan and the questions. It was published as a private claude.ai artifact; the slide figures include the pooled matched D1/D2 distributions. Claims were not recorded in Research OS at "presentation" assurance.
- **The decisive next test (former step 2).** Option (a) was chosen and run as EXP-018: "no addition detected".

**Next steps, in the order the agent recommends (every one is the researcher's to approve):**
1. **DONE 2026-11-10 18:17 UTC (overnight subset): powered realistic production.** All 11 overnight chunks exited 0.
   - **Produced.** Protons: 2,500 at 0.8-2 TeV, 2,400 at 2-4 TeV, 1,200 at 4-8 TeV (50-53% truth-interacting). Electrons: 600 at 0.8-2 TeV, 500 at 0.4-0.8 TeV. Energies stay inside their bands and theta stays at or below 25 deg; no grid has a NaN.
   - **Share with at least 572 occupied cells, before the fiducial cut.** Electrons: 46-61% at 0.8-2 TeV, 13% at 0.4-0.8 TeV. Protons (all, not only interacting): 23-34%.
   - **Expected gain.** Roughly 350 new hard-subset electrons, an estimate from the pilot's fiducial and common-support fractions. With the pilot's 191, about 550, so electrons remain the smaller class.
   - Started 2026-11-09 19:14 UTC; the details of the run follow. Researcher: "do this overnight today"; "Generate as much as you need. Time is not a problem here. ... focus on protons. If you need electrons as well, you can do electrons."
   - **Electrons are needed too.** The EXP-018 hard subset is limited by electrons: every pilot electron with at least 572 occupied cells was already in it (2 / 36 / 153 in the 200 / 400 / 800 GeV bands). Protons alone cannot enlarge it.
   - **Protons first.** Three bands in chunks: [0.8, 2) TeV 2 x 2,500; [2, 4) TeV 5 x 1,200; [4, 8) TeV 4 x 600. The [4, 8) TeV band is new: it is where the equal-deposit partners of 0.8-2 TeV electrons sit. The physical-spectrum weights there are an extrapolation, because the AMS proton fit stops at 1.8 TV.
   - **Then electrons.** [0.8, 2) TeV 12 x 150 and [0.4, 0.8) TeV 2 x 500.
   - **Regime.** Identical to the EXP-015 pilot, so the batches can be pooled. Every chunk has its own base seed (protons 20276101-111, electrons 20276201-214); a check against all 32 configs found no collision among the chunks that run.
   - **Target.** About 1,000 per class in an EXP-018-style hard subset, which would cut the interval half-width from 0.013 to about 0.005-0.007.
   - **Estimated time.** About 30 h on 14 workers: protons about 13 h, electrons about 17 h. The smoke test measured about 60 CPU-s per 4-8 TeV proton and about 300 CPU-s per 0.8-2 TeV electron.
   - **Cut to one night.** Researcher, 2026-11-09: "30 hours are a bit too much for 1 run, plan it for overnight for now." The run was switched after proton chunk c01 to `configs/run_realistic_regime_powered_overnight.sh`, about 12 h, with protons and electrons interleaved.
     - Protons: 2,500 at [0.8, 2) TeV, 2,400 at [2, 4) TeV, 1,200 at [4, 8) TeV.
     - Electrons: 750 at [0.8, 2) TeV, 500 at [0.4, 0.8) TeV.
     - Expected new hard-subset events, from the pilot yields: about 400-450 electrons and about 650-700 protons. Pooled with the pilot, about 2.5-3x the EXP-018 hard subset, with an interval half-width of about 0.008.
     - **Interrupted and restarted.** The first overnight pass finished three chunks: proton c01 (2,500 at 0.8-2 TeV), proton c03 (1,200 at 2-4 TeV) and electron c03 (150 at 0.8-2 TeV). It then died during proton c08 (4-8 TeV, no output) when the Claude app's terminal tabs were reset; the PC did not reboot. On 2026-11-10 06:32 UTC the same overnight driver and the keep-awake script were restarted as detached Windows processes (minimized windows, independent of the app), so an app restart cannot end them again. The remaining 8 chunks take about 8 h.
     - The remaining chunks (proton c02, c05-c07, c10-c11; electron c02, c08-c14) keep their seeds. A later run of the full driver produces exactly them, because it skips finished chunks.
   - **Files.** Configs `configs/geant4_realistic_regime_powered_{proton,electron}.yaml`. Resumable drivers `configs/run_realistic_regime_powered.sh` (all chunks) and `configs/run_realistic_regime_powered_overnight.sh`; both skip finished chunks. Logs in `data/geant4_realistic_regime_powered_logs/` (`driver.log` lists chunk starts and ends).
   - **Still to decide (in the step-2 registration):** whether the powered test may pool the pilot events EXP-018 already looked at, or must use fresh events only. Fresh-only gives about 1.5-3x the current size instead of about 2.5-4x.
   - Also feeds EXP-013 sizing.
2. **DONE 2026-11-11: powered repeat of the incremental-classifier test (EXP-019, registration 4efe4d15d845e6aa, approved "Approve and run").**
   - **Primary (fresh, 448 / 640): "no gain as large as delta_min".** Change in log-loss +0.0012, interval -0.0048 to +0.0072; controls pass. **Unverified as of 2026-12-10** (baseless delta_min, view mixing).
   - **Pooled secondary: not readable** (the same-class null failed).
   - **Photoelectron sensitivities:** inconclusive.
   - **Saturation:** run after amendment 1 (hash 08f86018f9ec1a6a, a float32-relative gate tolerance). The gate passes and R3 is inconclusive: -0.0046, -0.0141 to +0.0049.
   - **Open question for a future registration.** All three response variants lean negative (toward M helping), while the scintillator-level primary does not. Testing whether multiscale features matter more under realistic readout noise would need a design powered for it; the photoelectron hard subsets shrink to 127-179 electrons.
   - Details in `COMPLETED_WORK.md` 4.7.

   The draft record of this step: `~/.research-os-backups/registrations/DRAFT_2026-11-11_exp019_powered_incremental_classifier.txt`.
   - **Both choices made 2026-11-11 by the researcher.** DECIDE-A: fresh powered events only is primary, with pilot + powered pooled as a secondary. DECIDE-B: smallest gain of interest 0.010 in log-loss (the agent's proposal, chosen for reachability; judged baseless by the researcher on 2026-12-10).
   - **Still needed:** approval of the full text before it is hashed and run.
   - **Counted before drafting**, from the matching keys only, with the EXP-018 standardisation frozen:

     | Sample | Electrons | Protons | θ ≤ 12° (e / p) | Projected half-width |
     |---|---|---|---|---|
     | Fresh only | 448 | 640 | 83 / 167 | ~0.008 |
     | Pooled | 639 | 935 | 121 / 229 | ~0.0066 |

   - **Nothing else computed.** No feature and no classifier has been run on the powered events.

   The original plan for this step: A new registration on the step-1 data, fixing the sample size so that a stated minimum log-loss gain is detectable. Add the θ ≤ 12° stratum as a testable secondary, and the photoelectron and saturation response as sensitivities. Considering a matched-energy design to separate particle type from primary energy.
2b. **DECIDE (scoped 2026-11-11): a benchmark that is not at the ceiling.** On the matched EXP-019 subset the conventional variables reach AUC 0.998, with about 3 of 640 protons passing at 90% electron efficiency, so classifier comparisons there measure noise. The researcher asked for "the fastest way to find a lead for making a machine learning comparison benchmark possible" and to scope the electron-like proton tail.
   - **What the data show (exploratory, very few events).** Within each energy band, protons at least as bright as the dimmest 1% of same-band electrons (visible energy / primary energy) are 0.25-0.6% of interacting protons:
     - counts: 8 of 1,366 at 0.8-2 TeV, and 4 of 1,380 at 2-4 TeV (against the 0.8-2 TeV electrons);
     - almost all of them have at least 572 cells, so they are eligible for the multiscale features;
     - they interact early (median 0.6-1.1 X0, against about 7 for the bulk) and are π0-rich (π0 energy fraction 0.4-0.7, against 0.15).
   - **Literature (six scouts, verified where marked).**
     - **AMS measures its rejection on flight data, verified.** It combines the ECAL estimator (16 variables) with E/p > 0.7 (Phys. Rep. 894 Sec. 1.7.3, p.21; Fig. 29, 1.03 billion protons). The rejection exceeds 10^4 at 90% efficiency, measured with a TRD-selected proton sample (Kounine 2017 Sec. 5, Fig. 17). Simulation is used for calibration and systematics.
     - **AMS-MC deep learning hits the same ceiling, verified.** Hashmani et al. 2024 (MLST 5 045008) used about 5 million AMS-MC protons at 200 GeV-2 TeV (Table 1). Their best model rejects every test proton above 350 GeV at 90% efficiency (Fig. 13).
     - **Physics features helped when data were scarce, verified.** On flight data at 50-70 GeV (about 30k electrons), adding physics features to a CvT improved rejection 2.4x (Fig. 14). With ample data above 1 TeV it made no difference (Sec. 6).
     - **Other experiments (scout reports, not verified).**
       - CALET, DAMPE and Fermi-LAT estimate proton contamination with MC templates normalised to flight data.
       - CALET above 4.8 TeV uses weighted MC (2e5-1e6 protons per candidate).
       - The hadronic-model systematic is quoted as below 10% by DAMPE (QGSP vs FTFP) and 0.2-0.3% by CALET (Geant4 vs EPICS).
     - **Geant4 tooling (scout reports, not verified).** Built-in occurrence biasing is documented for neutral particles, and leading-particle biasing alters shower multiplicity, so neither suits charged protons. Ending an event from the stepping action after the first interaction is used in Geant4 examples (TestEm14, Hadr03).
     - **Rare-event sampling.** Keep-and-sample stratification is unbiased with weights 1/p_keep. Classifiers should be trained on unweighted events and scored with weights.
   - **Two leads (the agent's proposal).**
     - **(L1, fastest, existing data) a registered sample-efficiency test (P5 style).** Learning curves at 25-300 training events per class on the fresh EXP-019 events:
       - conventional variables against conventional + multiscale, plus a raw-image CNN;
       - log-loss, plus parameter count and training/inference time as the compute-efficiency secondary.

       Motivation: Hashmani's data-scarce gain. Limits: these events are already used in EXP-019, and the sizes are capped at about 360 per class.
     - **(L2, the real hard set) two-stage proton-tail generation at 0.8-2 TeV.**
       - Transport each proton to its first inelastic interaction.
       - Fully simulate every proton passing an early, π0-rich filter, plus a fixed random fraction of the rest, weighted 1/p_keep.

       The first step is a pilot measuring the filter's tail efficiency at TeV. An estimated 1.5-2e5 protons give a few hundred tail events overnight (an estimate from 12 tail events). It also needs:
       - a backend change with tests;
       - an FTFP_BERT vs QGSP_BERT comparison as the model systematic.

       The result is a relative classifier comparison on a simulated hard set, never an AMS rejection number.
3. **DECIDE: P1 redesign.** EXP-016 C2 showed that matching on occupancy and deposit leaves a dependence on primary energy. Add observable covariates (longitudinal profile, shower-start proxy) and register a new P1 design. The 3D route is usable only at 27-160 mm.
4. **TODO: saturation follow-up.** Fit a two-parameter law with an onset, validate it on the EXP-015 electrons at 800-2000 GeV with theta <= 12 deg, then apply it as a sensitivity to the TeV bands.
5. **Housekeeping.**
   - DONE 2026-11-11: `research/graph/` synced (EXP-010 to EXP-019, DEC-014).
   - Rerun the full test suite.
   - Copy the decisions into Obsidian if wanted.
   - Low priority: a Qt viewer is possible only by building Geant4 and geant4_pybind from source.
   - R-A above 200 GeV is still an extrapolation.

### Record of 2026-11-09

Researcher decisions of 2026-11-09 (answers to three questions): "fix the simulated data models" means the **Geant4 realistic regime** (FastMC stays paused under DECIDE-3); an **EXPLORATORY realistic-regime pilot** is acceptable for Thursday **and** the 3D control design is decided this week through **option (i)** (item 2 below); the backend capability may be built now, values set from verified literature. Later the same day: EXP-016 amendment 1 (lateral-only partial boxes), DEC-013 eligibility primary for EXP-015, theta <= 12 deg sensitivity stratum, EXP-017 approved ("We should derive it ourselves"), post-hoc pooled matching approved after the pre-stated pairings were not testable.

- **Done 2026-11-09.** Four independent literature scouts (AMS regime, ECAL readout parameters, finite-sample D_q estimation, null results), filed in Research OS record `realistic-regime-multiscale`; verified in the PDFs by the primary agent: AMS ECAL angular acceptance 25 degrees (Kounine et al. NIM A 869 (2017) p.111 Sec 3, p.115 Sec 4); electron flux index -3.180 +- 0.008 over 55.58-1400 GeV (AMS Phys. Rep. 894 (2021) PDF p.35 Sec 3). Backend option for per-event cos-weighted angles, power-law energy bands and full-face entry (old configs unchanged) built and under review. A read-only check found: lateral leakage is not recorded (handled by an analytic fiducial cut), box grids are anchored to the mesh corner (handled by grid-offset averaging), the 336-cell and 23,721-voxel thresholds and R-A do not transfer to inclined or > 200 GeV events.
- **Decided later on 2026-11-09.** EXP-015 generation spectrum: first option B (physical indices, once the proton index was verified in AMS Phys. Rep. 894 Sec 4 Eq 12, PDF p.44: -2.853, +0.22 above R0 = 331 GV, s = 0.09), then, after an external review reported that AMS Monte Carlo is generated as E^-1 and reweighted (Vagelli thesis, not yet read), **option A: E^-1 generation within bands, physical spectra (electrons -3.180; protons Eq 12) as analysis weights** ("Switch to A"). To add to the library: Vagelli (KIT), Crispoltoni (Perugia), Crespo (CIEMAT) theses. A Poisson photoelectron scan (none, 10, 8, 5 p.e. per MIP; matching redone after smearing) was added to EXP-015's analysis. EXP-016 was redesigned around controls built from real showers, with phi* = 0.2 set by the researcher (registration `~/.research-os-backups/registrations/2026-11-09_exp016_3d_controls_from_real_showers.txt`, hash 55a9e9489a51580e, binding on portal approval); a same-class random half-split is only a machinery check, the informative null is the same-class cross-energy matched comparison.
- **APPROVED 2026-11-09 by the researcher in the session chat** ("I approve it from here, we don't need the portal now"): EXP-015 (realistic-regime pilot, rungs 0 and 1, EXPLORATORY) and EXP-016 (3D controls from real showers, registration hash 55a9e9489a51580e). The Research OS record still shows "awaiting" because only the researcher can set it there.
- Rungs 0 and 1 of EXP-015 and EXP-016 ran on 2026-11-09 (planned for Tuesday); EXP-017 ran the same day.
- EXP-018 (incremental classifier): the researcher's go was "Yes to both" (presentation material, then the incremental-classifier test). It was registered before any model was fitted (hash 15f2e58a0b3d34d3, `~/.research-os-backups/registrations/2026-11-09_exp018_incremental_classifier_realistic_pilot.txt`) and run the same evening. Result: "no addition detected", EXPLORATORY.
- GAPS still open (not found in what was searched): AMS zero-suppression threshold, cross-talk, numerical saturation constants (derived instead, EXP-017), incidence-angle distribution inside the acceptance, material below the ECAL. Vagelli, Crispoltoni and Crespo theses and AMS PRL 113, 221102 are now in the library.

## 0b. Blockers met so far and realistic ways through them (written 2026-11-12 for the group presentation)

Researcher, 2026-11-12: note "every blocker we faced ... and how we can realistically solve this"; "don't try to invent a solution we don't have evidence for. We can use this presentation to ask the questions we need to ask"; the researcher now works in an AMS group and may have access to the collaboration's simulation and data. Each entry gives: what happened · evidence · what was done · realistic path (only where there is evidence) or the question for the group · who acts.

**New finding, 2026-11-12: the readout D_q mixes the two ECAL views.**
- **What.** Superlayers alternate x-fibres and y-fibres. In the 18 x 72 readout image, column k is an x position in x-view rows and a y position in y-view rows. Readout boxes 3 or more rows tall, and every box after the random layer offsets, sum cells of both views. Every registered readout window contains such boxes.
- **Evidence.** In the realistic regime the energy-weighted shower centres of the two views differ by a median of 18 cells (90th percentile 41-42; above 3 cells in 90-92% of events), the same for electrons and protons, pilot and powered. The mixed image therefore usually holds two separate shower strips whose distance is set by the entry point, not by shower physics.
- **Consequences.**
  - The readout D_q results EXP-015, EXP-018 and EXP-019 are computed on this mixed image.
  - Both classes have the same entry distribution, but how the two view strips merge in a box depends on shower width, which differs between classes. So the mixing is NOT shown to be neutral, and the readout D_q class comparison is unverified until redone per view or in 3D (independent physics review, 2026-11-12).
  - The D_q values are partly a geometry measurement. A swap test (re-pairing each event's y view with another offset) can quantify this without new data.
  - The ideal-regime work used central normal-incidence beams, where the two views line up.
  - The 3D voxel estimator (EXP-016) uses true 3D positions and is not affected.
- **Done.** Found while preparing the presentation; recorded; not yet corrected or re-analysed.
- **Question for the group.** How does AMS treat the x and y views in shower-shape variables, and is a per-view or 3D estimator the accepted practice?
- **Who.** Researcher with the group; any re-analysis needs a new registration.

**Physics and simulation**
1. **The ideal regime was too easy.**
   - Evidence: normal incidence and fixed energies gave AUC 0.9999; the registered 0.01 AUC-gain rule could never pass (largest possible gain at most 1e-4).
   - Done: moved to the realistic regime and redesigned the controls.
   - Path: settled for this question.
2. **3D estimator eligibility.**
   - Evidence: the original controls needed 23,721 occupied voxels; no development event qualified (S4, EXP-010). EXP-016 controls built from real showers make the estimator usable only at 27-160 mm.
   - Path: settled at that range. Finer scales would need new evidence.
3. **The energy confound.**
   - Evidence: matching on visible energy forces protons to about 3-4.4x the electron primary energy (EXP-015, EXP-019). Electrons put about 5.5% of their primary energy into scintillator, interacting protons about 0.8%. At equal primary energy only 0.25-0.6% of interacting protons look electron-like at 0.8-4 TeV (12 events; exploratory).
   - Question for the group: how is the electron-like proton population studied in AMS (flight data with TRD and E/p, official MC, or both)?
4. **Hadronic modelling of that tail is unvalidated at TeV.**
   - Evidence: no beam-test validation of the electron-like proton rate at TeV was found (scouts 2026-11-11). DAMPE and CALET quote model differences of under 10% and 0.2-0.3% (unverified).
   - Question for the group: which hadronic models and validations does the AMS MC use for this tail?
5. **AMS-internal detector parameters were not found in the literature.**
   - Missing: zero-suppression threshold, cross-talk, the saturation parametrisation, light attenuation along fibres (Kounine 2017 gives 5-8%, not modelled), the angular distribution inside the acceptance, and material above and below the ECAL (TRD, TOF, upper tracker).
   - Done: an effective saturation law derived from a published figure (EXP-017); photoelectron smearing at the published 10 p.e. per MIP (Kounine p.110).
   - Question for the group: access to these values, or to the official simulation that contains them.
6. **The deposit-to-fibre response (R-A) cannot meet 3% closure for protons.**
   - Evidence: the noise floor is 2.7-4.4%; 8 registered versions closed without success (EXP-012).
   - Done: unsplit tables kept with a disclosed error.
   - Path: settled unless the group's simulation provides the fibre-level response directly.
7. **The fast simulation (FastMC) does not match Geant4.**
   - Evidence: cell occupancy is the main disagreement (AUC 1.00, 2026-10-05).
   - Done: paused under DECIDE-3.
   - Question: is a fast simulation needed at all if the official MC is available?

**Statistics and design**
8. **Planned matched comparisons had too few pairs.** EXP-015 per-band matching gave 2-40 pairs, so the pooled matching was chosen post hoc and labelled so.
9. **The classifier ceiling (the main blocker for a benchmark).**
   - Evidence: on the matched subset the conventional variables reach AUC 0.998, with about 3 of 640 protons passing at 90% electron efficiency, so comparisons measure noise.
   - The published AMS-MC deep-learning study shares this limit: Hashmani et al. 2024 report that their CvT models reject all available protons above 350 GeV at 90% efficiency (Fig. 13), with about 5 million MC protons (Table 1).
   - Path with evidence: AMS measures rejection on flight data with a TRD-selected proton sample (Kounine 2017 Sec. 5; Phys. Rep. 894 Sec. 1.7.3), and physics features helped a CvT when data were scarce (Hashmani Fig. 14).
   - Question for the group: what evaluation sample would they accept for a classifier comparison?
10. **Sensitivity strata and secondaries were underpowered or not readable.**
    - θ ≤ 12° had 83 electrons (needs 100).
    - The pooled EXP-019 secondary failed its same-class null.
    - The photoelectron re-selection halves the matched subset.
    - The three response checks used the same events, so they are not independent hints.
    - Path: larger samples; to be decided after the group's input on data.
11. **The registered efficiency endpoint P5 is out of date.** It targets 100 GeV and 1,000-3,000 events per class, which the realistic regime cannot supply. It needs re-specifying once the data source is known.

**Compute and operations**
12. **Compute cost.**
    - Evidence: 0.8-2 TeV electrons cost about 300 CPU-s each; 1,100 electrons and 6,100 protons took one night on 14 workers.
    - Interruptions: a terminal reset killed one chunk; closing the lid paused the run for 1 h 40 min. Runs are now launched as detached processes.
    - Question: access to group computing or to existing MC samples.

## 1. Decisions waiting for the researcher

Listed in the order they block work. The agent's recorded advice is shown where it exists; every choice is the researcher's.

### 1. Push the local commits
Commits `daa0007` and `42410c6` (branch `statistical-foundations`) and `70cfedf` and `d97c2f4` (branch `exp-010-011-ra-capped-round`, branched from it) are not pushed. The researcher pushes or allows it. Git will convert line endings of the new `.sh` driver to CRLF the next time it rewrites it, which would break it under bash; a `.gitattributes` line `*.sh text eol=lf` is the usual fix (not made).

### 2. The 3D result (S4 part 1 was negative) — (b) and (c) done on 2026-10-22, the next step is a decision
The researcher chose to do both (b) and (c). Results are in `COMPLETED_WORK.md` section 4.4.
- **(b) DONE (EXP-010, EXPLORATORY, hash 5ec9ca672a04f1c0).** No window is usable under all three baselines and both cascades, so the original NEGATIVE verdict stands as the primary result. The Geant4-mean baseline cannot be tested at a realistic occupancy within the registered hit grid (6,737 occupied voxels at 30,000 hits against 16,505 for real 100 GeV electrons), and windows starting at the four finest scales have reversed ordering (D0 < D1) even when the saturation rule (a = 1, d_f = 3) calls them reliable.
- **(c) pilot DONE (EXP-011).** Electrons at 400 GeV reach the 23,721-voxel threshold in 98% of events (41.7% at 200 GeV); interacting protons at 0.5 to 2 TeV overlap the occupancy of 100 to 400 GeV electrons; leakage behind the prefix at 1 TeV is a median 20.9%. The production for P1 (EXP-013) is **blocked** on the decision below and on the amendment edits (EXP-014).
- **DECIDE: the control design.** The 23,721 threshold comes from the window (4,5,6,7), which is not robust across baselines, so occupancy is measured but eligibility is not established. Options: **(i)** register a new control design (a Geant4-mean baseline evaluated at a realistic hit number, and a saturation rule that explains the ordering reversal), reported beside the original verdict; **(ii)** accept the negative result and drop the claim that the fine-scale route is available (original option (a)); **(iii)** leave the finite-scale question to the readout-level statistics (original option (d)). (i) costs one registration and a few CPU-hours; (ii) and (iii) cost nothing but shrink Paper 1's P1 and P2.
[S4 part 1 record, section 3]

### 3. R-A (deposit to fibre energy) — CLOSED at 8 registered versions (2026-10-22)
The researcher asked for the untried candidates first. They were registered (hash 417e7a22681d944d) and run on the old odd events (EXP-012): the crossing flag with finer share bins, the energy scale jointly with the share, and the slow-hadron share each came out worse than the unsplit baseline at two or three energies, so none was eligible and the fresh confirmation was not needed. **The unsplit class tables are the working R-A** with their disclosed error (closure 3.5 to 7.1% on one draw, 4 to 5.5% on another; the draw-to-draw spread is about 1 point). The noise floor (hash d996fae236341618) is 1.2 to 1.4% for electrons and 2.7 to 4.4% for protons, so the 3% criterion is unmeetable for interacting protons under the registered reading. Still the researcher's:
- whether to re-state the 3% criterion in noise terms (the floor compares two independent halves and may overstate by up to about 1.4x against a nearly noise-free table); a new, separately dated registration;
- whether to validate the electron tables above 200 GeV on the pilot electrons (200, 400, 800 GeV, tagged); the lookup size axis ends at 10^4 MeV, so TeV core cells may extrapolate in deposit size too;
- whether a closure error of the adopted size moves the P2 degradation-curve statistic (materiality; not yet registered).
[R-A design record, section 20 (in the backup, see `COMPLETED_WORK.md` header); registrations in `~/.research-os-backups/registrations/`]

### 4. Energies to test (researcher requirement, 2026-10-21) — pilot done, production needs sizes
Also test at AMS-relevant energies: flight 50 to 70 GeV, and Monte Carlo 200 GeV to 2 TeV as in Hashmani et al. 2024 (the energies are from a paper not re-read here; GAP). The researcher wants higher energies tested for sure. The pilot gives measured costs for 200 to 800 GeV electrons, 1 TeV extended electrons and 0.5 to 2 TeV protons (CPU-s per event 42 to 135 for electrons, 8 to 23 for protons; `COMPLETED_WORK.md` section 4.4). DECIDE: the production sizes and energies (EXP-013); a tenfold pilot (about 3,000 electrons per energy and 10,000 protons per energy) gives roughly 1,500 matched pairs at about 1e6 CPU-s, one day on 14 workers (an extrapolation). R-A above 200 GeV stays an unvalidated extrapolation unless the electron tables are validated on the tagged pilot electrons. Feeds DECIDE-9.

### 5. The DECIDE-1 amendment: named primaries P1 to P5, freezing rule, null headline
The single 0.01 AUC-gain rule is replaced by five endpoint families, each with ONE named primary (DRAFT; the researcher said "Rest seems okay to proceed" on 2026-10-12, recorded as acceptance as the WORKING version only; it becomes binding when the dated addendum is committed after S4 and before any confirmatory look). Choices that are the researcher's:

| primary | what it tests | named primary (summary) | decision rule / failure meaning |
|---|---|---|---|
| P1 physics difference | interacting protons differ from electrons in the finite-scale concentration of energy at equal occupancy and equal deposited energy | D2 (q = 2) of the energy measure on 3D fine voxels, window and box sizes in mm frozen by a dated addendum after S4; electrons against truth-interacting protons, 50 GeV; stratum-weighted KS within five equal-count occupancy-and-energy strata; matched design with different primary energies, 200 GeV protons added | adjusted p at most 0.05 AND same sign under FTFP_BERT, QGSP_BERT and the 0.1 mm cut AND the planted control recovers; a null is not called "no effect" without a power statement |
| P2 readout survival | the P1 separation persists as the fine voxels are degraded to the AMS-like readout | ratio of KS at the readout to KS at the fine level, 100 GeV, over four levels (fine voxel, 9 mm cells, fibre energy via R-A, one view per layer); paired bootstrap | "survived" if KS exceeds the cell-shuffle surrogate's upper 95% limit with the fine level's sign; levels with fewer than 100 eligible events per class are "not testable", never "destroyed" |
| P3 simulator fidelity | a generator can match Geant4 on standard metrics and still differ in the finite-scale statistic | KS of D2 between generator and Geant4 events relative to the 95th percentile of the Geant4 split floor; INACTIVE until DECIDE-3 releases generator work | the multiscale statistic adds a diagnostic only if it exceeds the floor while the standard set does not flag the defect |
| P4 realistic performance | finite-scale features raise proton rejection at fixed 90% electron efficiency in an AMS-like regime | paired count of protons passing at the same electron efficiency, gradient boosting with and without multiscale features, all protons, spectrum-weighted energies and angles; INACTIVE until realistic-regime data exist | exact paired test plus a censored Clopper-Pearson lower limit; at least 3 x 10^4 evaluation protons per claimed 10^4 rejection; never a statement of actual AMS performance |
| P5 efficiency | finite-scale features let a classifier reach the same performance with fewer training events, or a smaller or faster model | difference of cross-fitted log-loss at 300 training events per class on an observable-defined hard subset of the 100 GeV readout events, averaged over 10 repeated role splits; full learning curve at 100, 300, 1,000, 3,000 per class | upper 95% limit below zero AND negative at three of four sizes; model and compute efficiency are pre-specified SECONDARIES |

Decided 2026-10-22: q = 2 for P1 is acceptable for now, but higher energies must be tested (a q scan and the other energies form a separate secondary generalisation family with its own Westfall-Young or Holm correction, nothing promoted); KS as the statistic; alpha = 0.05. The P1 energy is set by a rule, not named: the lowest energy at which at least 50% of electrons reach the eligibility threshold, fixed before any D statistic (2D at 50 GeV as a secondary). With the pilot and the 23,721-voxel threshold that energy is 400 GeV, but the threshold is not established (see item 2), so the rule stays unapplied until the control design is decided.
Still to confirm or change: 100 GeV for P2 (a 3D statistic is untestable at 100 GeV, where only 18,219 occupied voxels is the 99th percentile); electrons against truth-interacting protons for P1 but all protons for P4; a same-class cross-energy matched null (electron against electron, proton against proton) that P1 must pass; the estimand stated as conditional on eligibility; the planted control must establish the power of D2 itself (the eligibility was derived from D0 minus D2).
- **Freezing rule.** Window, box sizes, strata and eligibility thresholds are fixed in a dated addendum written after S4 and before the first look at any confirmatory event, from rules not from data (the widest window passing the 3D controls, box sizes in mm, equal-count quintile strata). After the tag and hash the primaries cannot change; a changed primary is a new registration and the set that was looked at is consumed.
- **Planted positive control (P1).** Before P1 runs on confirmatory data the statistic must recover a planted loss of lateral organisation at fixed occupancy (a fraction phi of cells permuted within each layer; phi = 1 is the full cell-shuffle): power at least 0.90 at the planned sample size, and a false-positive rate of at most 0.10 on two independent halves of one class.
- **Multiplicity (update needed).** The draft still says Benjamini-Hochberg for secondaries; the researcher decided on 2026-10-15 Westfall-Young where the guard passes, otherwise Holm, B = 10,000, with BH only exploratory. The text must be brought in line.
- **Is a null headline acceptable for Paper 1?** The literature makes a null plausible (HEGRA precedent; EM nearly monofractal); the roadmap already lists negative outcomes as results; P5 keeps the paper reportable whatever the finite-scale features do.
- **A sixth family for model and compute efficiency, or a secondary?** The agent advises a secondary (as drafted).
[Amendment draft record, sections 4 to 5]

### 6. DECIDE-2: the sealed sets
Recorded and accepted: the existing sealed sets stay closed (an untouched reserve; opened for FastMC validation only when a frozen candidate exists); new sealed sets per purpose with 63-bit seeds, including protons at 200 GeV. Still open:
- the **exit date**: if no frozen FastMC candidate exists by that date, the purpose is re-scoped in writing;
- the **two sealed-proton seed collisions** with exposed events: regenerate those events or record them in the opening ledger (the agent advises a ledger).

### 7. DECIDE-9: the realistic regime
Incidence angle (required for a realistic regime; today only normal incidence and a 9 x 9 mm entry spot), backsplash and what lies behind the real AMS ECAL, material ordering, and the spectra and sizes (electron spectrum, proton spectrum, angular range, full-face entry, ECAL-only). Also rename the misleading "G-train" label.

### 8. Classifier list for the benchmarks
Candidates: gradient-boosted trees and logistic regression on conventional features, the same with multiscale features, a small CNN, and larger image models (MLP, CNN, ResNet, CvT-like in the style of Hashmani et al.). The harness defects must be fixed first (see section 3).

### 9. Release the independent reviewers
The agent advises a statistics review of the S1 and S3 tools soon (SV-9); the others (ML, simulation, physics, reproducibility) after the R-A choice and dataset v1.

### Smaller open items
- Confirm 0.90 as the ordering fraction (the verdict does not depend on it); whether a window rule stricter than the saturation-window rule is wanted.
- Which statistic `T_bar` represents; whether the `deposition` regime should use the Grindhammer-Peters homogeneous constants. Configuration level.
- The pre-stated signs of "gamma family inadequate" (before any sealed electron read) await confirmation.
- Re-register the KS thresholds from a split-Geant4 floor before any sealed opening (a universal KS 0.05 was not confirmed).
- Promote the fractal-inspired architectures and the three-efficiency study into the roadmap (lower urgency; waits for the hard-regime evidence).
- Sync the Research OS repository with the installed version.
- Researcher review of the agent-introduced unreviewed choices (tolerances, moment weights, spot structure, doubling constant, tail exponent, Grindhammer-Peters assumptions; listed in the Slice 2 lateral note).
- Whether to ask for a citation trace of Ruan 2014 (INSPIRE `refersto:arxiv:1312.7662`) and add the paywalled references to the library.
- Eligibility count: the 3D rule replaces the 336/572-cell thresholds only if the controls pass; otherwise the 2D thresholds stay (64 of 192 tests testable). After EXP-010 the controls do not pass under all baselines, so the 2D thresholds stay for now.
- GAP: the Obsidian folder `01 Projects/AMS ECAL QML/Research Records/` cited in the headers of both record files and in `COMPLETED_WORK.md` section 9 was not found in the vault (only `AMS ECAL QML.md` was); the R-A design record survives only in the backup `~/.research-os-backups/ams-ecal-docs-before-consolidation-2026-10-21`. Either copy the records into the vault or correct the pointers.
- Test count (corrected 2026-11-23): the last full run passed 1,073 tests on 2026-10-21 (`~/pytest_after_docs_consolidation.log`). Tests added later, for EXP-010 onward and EXP-020 to 023, have been run only as subsets. A full rerun is still pending.
- DONE 2026-11-11: `research/graph/` synced to DEC-014 and EXP-019.
- Repository `README.md`, `research/README.md`, `MODULE_MAP.md` and `PUBLICATION_ROADMAP.md` were brought up to date on 2026-10-26 (status, results, plan, glossary, missing modules). Keep the README's sections 5 and 6 in step with these two files when they change.
- Hashmani et al. 2024 (the source of the 200 GeV to 2 TeV and 50 to 70 GeV energies) has not been re-read; the energies are as relayed by the previous agent.
- Ollama and its `llama-server` runner were stopped on 2026-10-22 at the researcher's instruction to free memory (they respawned while the Geant4 pilot ran); start Ollama again if a tool needs a local model.

## 2. Plan: the road to the machine-learning benchmarks

**Status 2026-10-22.** Done: the R-A capped round (closed, unsplit tables), the 3D control sensitivity check (EXP-010, negative-consistent) and the high-energy pilot (EXP-011). Blocked: the production for P1 (EXP-013) on the control-design decision (item 2) and on the amendment edits (EXP-014: P1 energy rule, generalisation family, cross-energy null, the Westfall-Young and Holm text). Not started: the P2 materiality registration; validating the electron R-A tables above 200 GeV on the tagged pilot electrons; the harness defects of section 3.

**"Ready to start" (proposed).**
- *Exploratory dry run (no claims)*: done on the existing ideal-regime development data (see `COMPLETED_WORK.md` section 4.6).
- *Registered benchmarks (the Paper 1 numbers)*: conventional-feature gradient boosting, raw-image models, and the same with finite-scale features, at detector level in the AMS-like regime, evaluated for P4 and P5. All entry conditions required: (1) the amendment signed and frozen; (2) the benchmark protocol registered before any evaluation event is looked at; (3) detector-level dataset v1 produced with passing checks; (4) R-A and R-B in place with sensitivity scans; (5) harness reviewed; (6) independent reviews done; (7) role-disjoint sets and electron-calibration thresholds fixed.

| work package | depends on | what is done | researcher input | estimate |
|---|---|---|---|---|
| Housekeeping | nothing | push the commits; register component and large-proton samples in the manifest (done in code); proton reproducibility caveat recorded; unit test for `run_proton_split`; rerun the full suite; refresh these two files and the graph | push or allow | 0.5 to 1 day |
| Re-read of existing evidence (S3) | S1 tools | remaining stages: cut and EMZ variant comparison (EMV after its diagnosis), occupancy- and morphology-matched hard subsets, proton smooth-baseline look, view-aware readout statistics after DECIDE-4 box sizes; register which statistics use B = 10,000 and which a smaller B | list of secondary statistics | 3 to 5 days |
| Fine-scale and degradation analysis (S4) | S3, the 3D decision | planted-structure recovery, depth-resolved statistics, paired degradation curves fine voxel, 9 mm 3D, fibre energy (R-A), one view per layer | the 3D option (section 1, item 2) | 4 to 6 days |
| Detector-response completion | the R-A choice | R-A decision; R-B scan design (gain, photoelectrons, cross-talk, threshold) with provenance labels, no value without evidence | R-A choice; scan ranges | 2 to 3 days |
| Amendment, freeze and review | the amendment draft, S4 | update the multiplicity text; planted-control criteria; the dated addendum after S4; statistics review of the frozen code; tag and hash | items 5 and 6 above | 2 to 3 days plus review latency |
| Realistic-regime design and generator | DECIDE-9, detector-response completion | spectra, angular distribution, full-face entry, ECAL-only, backsplash and material; the backend today has normal incidence and a 9 x 9 mm spot only, so angles and full-face entry are backend changes with a control run | DECIDE-9; spectra and angular range | 3 to 5 days |
| Production | the generator and control | protons at least 10^6 (P4 needs at least 3 x 10^4 evaluation protons per claimed 10^4 rejection; about 10^6 for a measured 10^4 at 10%), electrons 10^5 to 3 x 10^5; roles train / validation / calibration / evaluation with 63-bit seeds; new sealed sets with protons at 200 GeV (about 9 h per 100,000 events, extrapolated). Estimated cost under proton E^-2.7 and electron E^-3 between 10 and 1000 GeV: 10^6 protons about 12 h, 3 x 10^5 electrons about 33 h on 14 workers | spectra, sample sizes | 2 to 4 days wall |
| Detector-level dataset v1 | production, R-A, R-B | apply the response with the scans, roles and manifest, checks D1 to D9, label-leakage check, KS thresholds re-registered | thresholds | 2 to 3 days |
| Benchmark protocol and harness | the amendment text | registered protocol: classifier list and budgets, tuning discipline, energy-only, logistic and same-class baselines, metrics (censored Clopper-Pearson rejection, log-loss learning curves, parameters, time), nested or whole-pipeline bootstrap uncertainty with a coverage test, leakage controls; the machine has an RTX 4050 (6 GB) and 15 GB RAM; 10^6 events x 18 x 72 is 5.2 GB in float32 | the classifier list | 4 to 6 days |
| Independent reviews | the frozen code and protocol | statistics (SV-9), ML (leakage, fair comparison), simulation, physics, reproducibility | the command to release them | latency unknown |
| Learning and defence track | throughout | sampling calorimetry, the meaning of the ratios, fractals from zero, permutation and multiplicity, one claim card per result, spaced retrieval; a defence viva before writing | start T1 | in parallel |

**Critical path.** Housekeeping, then S3 and detector-response completion in parallel, then S4, then the amendment and freeze with review, then realistic-regime design, production, dataset v1, and the registered benchmarks. The protocol and harness run in parallel once the amendment text is settled. If decisions arrive promptly the chain is about 4 to 6 weeks of working time, 3 to 6 days of it compute; the estimate is dominated by the decisions and the review latency.

**What would change the plan.**
- A null result in S3 or S4 (the literature-plausible outcome): the benchmarks still run because P5 and efficiency curves are reportable; the claims shrink, not the programme.
- R-A not meeting 3% closure in the realistic regime: report the disclosed systematic in the degradation curves; a new R-A version only by the researcher's go.
- Electron energies above 200 GeV: R-A is an extrapolation; cap at 200 GeV or tag a higher-energy sample.
- Cost: cloud or fewer events change the schedule, not the design; the 6 GB GPU needs small batches and float16 for ResNet or CvT-like models.
- The reviews may invalidate a result; their findings are fixed before the registration, not after.

## 3. Harness defects to fix before the benchmark protocol is registered

1. Same-class null: at least 2,500 per class and a tolerance stated in standard errors (3 standard errors of the AUC), with independent pools per seed.
2. Evaluation set: at least 3 x 10^4 evaluation protons so rejection is not capped by the evaluation size; report the censored lower limit as such.
3. The ideal regime cannot discriminate rungs at 1,000 or more events per class: the registered learning curves belong to the detector-level, realistic-regime dataset, with the P5 hard subset defined by observables and frozen in the amendment addendum.
4. At least 10 repeats and an uncertainty procedure that accounts for fold correlation (nested or whole-pipeline bootstrap), not the spread over seeds.
5. Re-check the unexplained +0.0085 logistic offset on independent pools.

## 4. Planned work never started (or open)

- Electron generator: layer-to-layer residual noise; occupancy mismatch against Geant4 (one time-boxed attempt only after the multiscale-fidelity endpoint is defined).
- Proton model: final validation on the sealed set (step 10); QGSP_BERT calibration; final report; teaching notebook; backsplash.
- Estimator controls: a cell-shuffle control inside the estimator module and controls on a finer 2D grid (the 3D route changes how the second is needed).
- Fractal-preservation gate comparing fine Geant4, the 18 x 72 projection and FastMC (needs the fine-image definition and a FastMC at fidelity).
- Scale-removal ablations; raw 18 x 72 baselines in the style of Hashmani et al.; learnable multiscale representation and fractal-inspired architectures (gated, not in the roadmap papers); QML (Paper 2, gated, nothing started).
- Production-cut sensitivity before any sub-cell claim; the EMV anomaly (seven differing settings; further swaps not approved).
- Research OS v0.7 rule: per-paper outcomes for the detector-response literature pass.

## 5. Learning and ownership

- T1 (sampling calorimetry from zero) waits for the researcher to start. A decision-readiness diagnostic and curriculum are in the Obsidian vault (`Tutor Sessions`); its first run (2026-10-21) showed strong procedures and recurring gaps in what an absent or bounded result licenses and in writing the working down.
- A defence viva (Research OS `defend-research`) before writing, after the curriculum.
