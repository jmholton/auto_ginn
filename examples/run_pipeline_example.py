"""
Example script demonstrating pure-Python `sourceme` configuration loading,
Mode-A conformer untangling, Common-Scale Nat scoring, and Disguised-Bouquet
water voting via the `auto_ginn` API.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from auto_ginn import (
    AutoGinnOptimizer,
    ComputeSettings,
    EnergyEvaluator,
    StructureModel,
    euler_char_surprisal_3d,
    parse_sourceme_file,
    remediate_pdb_waters_bouquet,
    verify_water_tether_and_occ,
)


def run_untangle_pipeline(in_pdb: str, out_pdb: str, compute_cfg_path: str | None = None) -> dict:
    settings = ComputeSettings.load(compute_cfg_path)
    print(f"Using compute settings from: {settings.source_path or 'portable defaults'}")

    model = StructureModel.from_pdb(in_pdb)
    evaluator = EnergyEvaluator(model)
    optimizer = AutoGinnOptimizer(model, evaluator, verbose=True)
    init_bd, final_bd = optimizer.run(max_sweeps=8, optimize_waters=False)

    stage1_tmp = out_pdb + ".stage1_tmp.pdb"
    model.write_pdb(stage1_tmp)
    try:
        wat_stats = remediate_pdb_waters_bouquet(stage1_tmp, out_pdb, e_cut=-1.0)
    finally:
        if os.path.exists(stage1_tmp):
            os.remove(stage1_tmp)

    audit = verify_water_tether_and_occ(out_pdb)
    return {
        "initial_energy": init_bd,
        "final_energy": final_bd,
        "moves": optimizer.moves_log,
        "waters": wat_stats,
        "audit": audit,
    }


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    props = parse_sourceme_file(os.path.join(here, "xtal_properties.sourceme.example"))
    print("Parsed example .sourceme properties:", props)
    ec_demo = euler_char_surprisal_3d(u_max=5.60, v_asu=14000.0, d_min=0.96)
    print("Demo 3D Euler-characteristic peak surprisal (nats):", ec_demo)
    if len(sys.argv) >= 3:
        summary = run_untangle_pipeline(sys.argv[1], sys.argv[2])
        print("Audit violations:", summary["audit"]["n_violations"])
