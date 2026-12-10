"""Do the protons that survive the first step look like the "hard" protons Li et al. describe? (researcher's go 2026-12-10)

EXPLORATORY, training sample only; the evaluation sample is not read. Same events, energy scale and first step as the final step-2 count
(results/decision_checks/2026-12-10_step2_survivor_count.json): pilot + extra training electrons and protons, 400 < E_rec < 2000 GeV,
out-of-fold first step at 99 % electron efficiency, fold seed ams_two_step_classifier.SEED.

Li et al., Radiat. Detect. Technol. Methods 8 (2024) 1614, Eqs. 1-2 and p.1615: the protons that mimic electrons interact early (first
layer) and give most of their energy to a neutral pion, whose two photons start an electromagnetic shower. Expectation fixed before the
run: survivors interact earlier and carry a larger neutral-pion (photon) energy share than all interacting protons in the window.

Truth (geant4_truth.py): truth_z_mm is the z of the primary's first hadronic inelastic interaction (ECAL front near z = 0, 18 layers in
166.5 mm, so about 9.25 mm per layer; z is vertical depth, the track may be inclined by up to 25 degrees); truth_pi0_gamma_energy_mev is
the energy of the neutral pions or their photons produced in that interaction, divided here by the primary energy.

    PYTHONPATH=src python results/decision_checks/2026-12-10_step1_survivor_physics.py C:/Users/ASUS/ams-ecal-qml/data
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from ams_ecal.benchmarks import ams_two_step_classifier as m

LAYER_MM = 166.5 / 18

electrons, protons, scale = m.training_samples(Path(sys.argv[1]))
grids = np.concatenate([m.respond(electrons), m.respond(protons)])
y = np.r_[np.ones(len(electrons["plain"]), int), np.zeros(len(protons["plain"]), int)]
survive = m.first_step(grids, y)[2][y == 0]

interacting = protons["truth_occurred"].astype(bool)
depth = protons["truth_z_mm"]
share = protons["truth_pi0_gamma_energy_mev"] / 1e3 / protons["primary_energy_gev"]


def describe(mask: np.ndarray) -> dict:
    d, s = depth[mask], share[mask]
    return {
        "count": int(mask.sum()),
        "first_interaction_z_mm_quartiles": np.percentile(d, [25, 50, 75]).round(1).tolist(),
        "fraction_in_first_two_layers": float((d < 2 * LAYER_MM).mean()),
        "pi0_share_quartiles": np.percentile(s, [25, 50, 75]).round(3).tolist(),
        "fraction_pi0_share_above_half": float((s > 0.5).mean()),
    }


groups = {"survivors": survive & interacting, "non_survivors": ~survive & interacting, "all_interacting_in_window": interacting}
result = {
    "label": "EXPLORATORY",
    "protons_in_window": len(survive),
    "survivors": int(survive.sum()),
    "survivors_not_interacting": int((survive & ~interacting).sum()),
    **{name: describe(mask) for name, mask in groups.items()},
    "survivors_vs_non_survivors_mann_whitney_p": {
        "depth_smaller": float(mannwhitneyu(depth[groups["survivors"]], depth[groups["non_survivors"]], alternative="less").pvalue),
        "pi0_share_larger": float(mannwhitneyu(share[groups["survivors"]], share[groups["non_survivors"]], alternative="greater").pvalue),
    },
}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
