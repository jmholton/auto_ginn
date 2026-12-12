"""
refine.py — Site-agnostic crystallographic refinement & Hold -> Release driver.

Uses `ComputeSettings` (`compute_settings.sourceme`) to invoke `phenix.refine` and
optional dynamic `surfNturf` solvent prediction without embedding any site-specific
paths, hostnames, or cluster queue names.
"""

from __future__ import annotations

import glob
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Any

from .config import ComputeSettings
from .waters import remediate_pdb_waters_bouquet

_HEADER_R_RE = re.compile(
    r"REMARK\s+3\s+R VALUE\s+\(WORKING SET\)\s*:\s*([0-9.]+)|"
    r"REMARK\s+3\s+FREE R VALUE\s*:\s*([0-9.]+)"
)


def parse_pdb_header_r(pdb_path: str) -> tuple[float | None, float | None]:
    """Extract `(rwork, rfree)` from standard Phenix/Refmac `REMARK 3` header lines."""
    rwork = rfree = None
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("ATOM  ", "HETATM")):
                break
            if "R VALUE            (WORKING SET) :" in line or "R VALUE (WORKING SET) :" in line:
                try:
                    rwork = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "FREE R VALUE                     :" in line or "FREE R VALUE :" in line:
                try:
                    rfree = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
    return rwork, rfree


def predict_surfnturf_solvent(
    pdb_path: str,
    hkl_mtz: str,
    out_prefix: str,
    settings: ComputeSettings | None = None,
    grid_spacing: float = 0.45,
    nconf: int = 16,
) -> str:
    """Run `surfnturf predict` to generate coordinate-responsive `FPART`/`PHIPART` MTZ."""
    cfg = settings or ComputeSettings.load()
    fpart_mtz = f"{out_prefix}_fpart.mtz"
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    cmd = cfg.build_command(
        shlex.split(cfg.surfnturf_cmd)
        + [
            "predict",
            os.path.abspath(pdb_path),
            os.path.abspath(out_prefix),
            "--weights", "l2",
            "--bmob", "wet_b5b",
            "--grid", str(grid_spacing),
            "--nconf", str(nconf),
            "--hkl", os.path.abspath(hkl_mtz),
            "--displace", "auto",
        ]
    )
    env = cfg.build_env()
    with open(f"{out_prefix}_predict.log", "w", encoding="utf-8") as lf:
        subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
    if not os.path.isfile(fpart_mtz):
        raise RuntimeError(f"surfnturf predict did not produce expected {fpart_mtz}")
    return fpart_mtz


def run_phenix_refine(
    in_pdb: str,
    mtz_path: str,
    work_dir: str,
    eff_files: list[str] | None = None,
    macrocycles: int = 3,
    fpart_mtz: str | None = None,
    hold_selection: str | None = None,
    hold_sigma: float = 0.025,
    extra_phil: list[str] | None = None,
    seed: int = 2679941,
    settings: ComputeSettings | None = None,
) -> dict[str, Any]:
    """
    Execute `phenix.refine` in `work_dir` using `ComputeSettings`, preserving all output `.mtz`
    files and returning `{"out_pdb": ..., "out_mtz": ..., "rwork": ..., "rfree": ...}`.
    """
    cfg = settings or ComputeSettings.load()
    os.makedirs(work_dir, exist_ok=True)

    in_local = os.path.join(work_dir, "input_model.pdb")
    shutil.copy2(in_pdb, in_local)

    ovr_lines = [
        f'refinement.input.pdb.file_name = "{os.path.abspath(in_local)}"',
        f'refinement.input.xray_data.file_name = "{os.path.abspath(mtz_path)}"',
        f"refinement.main.number_of_macro_cycles = {int(macrocycles)}",
        f"refinement.main.random_seed = {int(seed)}",
        "refinement.main.nqh_flips = False",
        "refinement.pdb_interpretation.flip_symmetric_amino_acids = False",
        'output.prefix = "refined"',
    ]
    if fpart_mtz:
        ovr_lines.extend([
            f'refinement.input.bulk_solvent_map.file_name = "{os.path.abspath(fpart_mtz)}"',
            'refinement.input.bulk_solvent_map.amplitudes_label = "FPART"',
            'refinement.input.bulk_solvent_map.phases_label = "PHIPART"',
        ])
    if hold_selection:
        ovr_lines.extend([
            "refinement.pdb_interpretation.reference_coordinate_restraints.enabled = True",
            "refinement.pdb_interpretation.reference_coordinate_restraints.exclude_outliers = False",
            f"refinement.pdb_interpretation.reference_coordinate_restraints.sigma = {float(hold_sigma)}",
            "refinement.pdb_interpretation.reference_coordinate_restraints.top_out = False",
            "refinement.pdb_interpretation.reference_coordinate_restraints.reference_is_average_alt_confs = False",
            f'refinement.pdb_interpretation.reference_coordinate_restraints.selection = "{hold_selection}"',
        ])
    if extra_phil:
        ovr_lines.extend(extra_phil)

    ovr_path = os.path.join(work_dir, "auto_ginn_overrides.eff")
    with open(ovr_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(ovr_lines) + "\n")

    cmd_base = shlex.split(cfg.phenix_refine)
    for ef in eff_files or []:
        cmd_base.append(os.path.abspath(ef))
    cmd_base.extend([os.path.abspath(ovr_path), "--overwrite"])
    cmd = cfg.build_command(cmd_base, use_srun=True)

    scr_dir = tempfile.mkdtemp(prefix="auto_ginn_ref_", dir=cfg.resolve_scratch_root())
    env = cfg.build_env(scratch_subdir=scr_dir)
    try:
        with open(os.path.join(work_dir, "refine.log"), "w", encoding="utf-8") as lf:
            subprocess.run(cmd, cwd=work_dir, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
    finally:
        shutil.rmtree(scr_dir, ignore_errors=True)

    cands = sorted(glob.glob(os.path.join(work_dir, "refined_*.pdb")))
    if not cands:
        raise RuntimeError(f"No refined_*.pdb produced in {work_dir}")
    out_pdb = cands[-1]
    mtz_cands = sorted(glob.glob(os.path.join(work_dir, "refined_*.mtz")))
    out_mtz = mtz_cands[-1] if mtz_cands else ""
    rw, rf = parse_pdb_header_r(out_pdb)
    return {"out_pdb": out_pdb, "out_mtz": out_mtz, "rwork": rw, "rfree": rf}


def run_hold_release_refinement(
    perturbed_pdb: str,
    mtz_path: str,
    hold_selection: str,
    work_dir: str,
    eff_files: list[str] | None = None,
    hold_macrocycles: int = 2,
    release_macrocycles: int = 3,
    use_surfnturf_hold: bool = False,
    release_fpart_mtz: str | None = None,
    remediate_waters: bool = True,
    water_e_cut: float = -1.0,
    settings: ComputeSettings | None = None,
) -> dict[str, Any]:
    """
    Two-stage harmonic Hold -> unconstrained Release crystallographic refinement:
      Stage A (`hold_macrocycles`): pin exchanged/rerouted distal sidechain tips (`sigma = 0.025 A`),
        optionally generating dynamic `surfNturf` bulk solvent from `perturbed_pdb`.
      Stage B (`release_macrocycles`): release harmonic holds and refine freely, followed by
        optional Disguised-Bouquet water voting (`e_cut = -1.0 kcal/mol`).
    """
    cfg = settings or ComputeSettings.load()
    os.makedirs(work_dir, exist_ok=True)

    hold_fpart = None
    if use_surfnturf_hold:
        hold_fpart = predict_surfnturf_solvent(perturbed_pdb, mtz_path, os.path.join(work_dir, "solv_hold"), settings=cfg)

    res_hold = run_phenix_refine(
        in_pdb=perturbed_pdb,
        mtz_path=mtz_path,
        work_dir=os.path.join(work_dir, "stageA_hold"),
        eff_files=eff_files,
        macrocycles=hold_macrocycles,
        fpart_mtz=hold_fpart,
        hold_selection=hold_selection,
        settings=cfg,
    )

    rel_fpart = release_fpart_mtz
    if rel_fpart is None and use_surfnturf_hold:
        rel_fpart = predict_surfnturf_solvent(res_hold["out_pdb"], mtz_path, os.path.join(work_dir, "solv_release"), settings=cfg)

    res_rel = run_phenix_refine(
        in_pdb=res_hold["out_pdb"],
        mtz_path=mtz_path,
        work_dir=os.path.join(work_dir, "stageB_release"),
        eff_files=eff_files,
        macrocycles=release_macrocycles,
        fpart_mtz=rel_fpart,
        hold_selection=None,
        settings=cfg,
    )

    final_pdb = os.path.join(work_dir, "final.pdb")
    if remediate_waters:
        remediate_pdb_waters_bouquet(res_rel["out_pdb"], final_pdb, drop_repulsive=True, apply_refmac_cap=True, e_cut=water_e_cut)
    else:
        shutil.copy2(res_rel["out_pdb"], final_pdb)

    return {
        "final_pdb": final_pdb,
        "hold": {"rwork": res_hold["rwork"], "rfree": res_hold["rfree"], "out_pdb": res_hold["out_pdb"]},
        "release": {"rwork": res_rel["rwork"], "rfree": res_rel["rfree"], "out_pdb": res_rel["out_pdb"]},
        "hold_rwork": res_hold["rwork"],
        "hold_rfree": res_hold["rfree"],
        "release_rwork": res_rel["rwork"],
        "release_rfree": res_rel["rfree"],
    }
