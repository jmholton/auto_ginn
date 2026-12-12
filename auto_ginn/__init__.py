"""
auto_ginn — Automated Multi-Conformer Macromolecular Untangling.

Helen Ginn was the first to notice the conformer-tangling problem in VagaBond and
later implemented interactive relabeling in her RoPE GUI; `auto_ginn` automates that
approach directly on Cartesian PDB `altloc` ensembles.

Core modules (`core`, `symmetry`, `pdb_io`, `waters`, `hydrogens`, `hinge_domains`,
`config`, and the pure-Python Common-Scale Nat math in `nats`) run in 100% Python 3
stdlib; map-driven modules (`ringer`, `ik`, and direct MTZ map transforms in `nats`)
use `numpy` and `gemmi` (or `phenix.python`).
"""

__version__ = "0.2.0"

from .config import ComputeSettings, parse_sourceme_file
from .core import AutoGinnOptimizer, EnergyEvaluator, ResidueGroup, StructureModel
from .nats import (
    euler_char_surprisal_3d,
    geometry_nat_gain,
    is_candidate_acceptable,
    joint_nat_gain,
    parse_pdb_precise_rfactors,
    rfactor_nat_gain,
    run_nat_untangle,
    score_pair_nats,
)
from .symmetry import CrystalSymmetry
from .waters import remediate_pdb_waters_bouquet, verify_water_tether_and_occ

__all__ = [
    "__version__",
    "AutoGinnOptimizer",
    "ComputeSettings",
    "CrystalSymmetry",
    "EnergyEvaluator",
    "ResidueGroup",
    "StructureModel",
    "euler_char_surprisal_3d",
    "geometry_nat_gain",
    "is_candidate_acceptable",
    "joint_nat_gain",
    "parse_pdb_precise_rfactors",
    "parse_sourceme_file",
    "remediate_pdb_waters_bouquet",
    "rfactor_nat_gain",
    "run_nat_untangle",
    "score_pair_nats",
    "verify_water_tether_and_occ",
]
