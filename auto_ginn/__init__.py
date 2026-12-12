"""
auto_ginn — Automated Multi-Conformer Macromolecular Untangling.

Named in honor of Helen Ginn, whose RoPE (Representation of Protein Ensembles) work
originated the insight that persistent geometric strain and steric clashes in
atomic-resolution multi-conformer crystal structures often stem from topological
conformer-label entanglement across local covalent hinges — while distinguishing
this Cartesian/altloc-graph, solvent-bouquet, Common-Scale Nat, Ringer, and IK
package from her torsion-space RoPE / Vagabond software.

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
