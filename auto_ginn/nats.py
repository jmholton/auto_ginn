"""
nats.py — Common-Scale Nat Objective & Blind Pinch-Hinge Super-Domain Untangler.

Puts X-ray diffraction fit (`R-free` + 3D `mFo-DFc` Excursion-Set Euler-Characteristic
peak surprisal) and macromolecular geometry (`wE_v2` + physical ensemble nonbonded energy)
onto a single dimensionless natural-logarithm probability scale (**nats**, `-ln P`, where
`1 nat` = `e : 1` ~ `2.718 : 1` likelihood odds) with zero arbitrary `wxc` weight:

    dS_total = dS_geom + dS_EC + dS_R   (in nats; > 0 means candidate reduces surprisal).

Pure-Python analytical & PDB functions (`parse_pdb_precise_rfactors`,
`euler_char_surprisal_3d`, `rfactor_nat_gain`, `geometry_nat_gain`, `joint_nat_gain`,
`is_candidate_acceptable`, `enumerate_pinch_and_superdomain_candidates`, and stdlib
`score_pair_nats`) require only the Python 3 standard library. Direct MTZ `FOFCWT` map
transforms use `gemmi` + `numpy` in-process when installed, or `ComputeSettings.phenix_python`
when configured via `compute_settings.sourceme`.
"""

from __future__ import annotations

from collections import defaultdict
import concurrent.futures
import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any

from .config import ComputeSettings
from .core import AutoGinnOptimizer, EnergyEvaluator, StructureModel
from .refine import parse_pdb_header_r
from .symmetry import dist3


# ---------------------------------------------------------------------------
# 1. Dimensionless Common-Scale Nat Scoring Functions (Pure Python 3 Stdlib)
# ---------------------------------------------------------------------------


def parse_pdb_precise_rfactors(pdb_path: str) -> dict[str, Any]:
    """
    Extract both 4-decimal header `(rwork, rfree)` and 6-decimal shell-weighted
    `(rwork_prec, rfree_prec, n_free, n_work, n_bins, d_min)` from `REMARK 3`
    resolution-shell tables in a refined PDB file.

    Weighting bin `R-free` by free-reflection count `N_free,b` (rather than `|F_obs|`)
    prevents strong low-angle reflections from masking high-angle (`1.2-0.96 A`)
    atomic-resolution shells and eliminates `0.0001` header rounding plateaus.
    """
    rw_hdr, rf_hdr = parse_pdb_header_r(pdb_path)
    sum_nw = 0
    sum_nf = 0
    sum_w = 0.0
    sum_f = 0.0
    n_bins = 0
    nfree_hdr = 1500
    d_min = 0.96
    in_bins = False

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("ATOM  ", "HETATM")):
                break
            if "RESOLUTION RANGE HIGH (ANGSTROMS) :" in line:
                try:
                    d_min = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "FREE R VALUE TEST SET COUNT" in line and ":" in line:
                try:
                    val_s = line.split(":")[-1].strip()
                    if val_s and val_s.upper() != "NULL":
                        nfree_hdr = int(val_s)
                except ValueError:
                    pass
            elif "BIN  RESOLUTION RANGE  COMPL." in line:
                in_bins = True
                continue
            elif in_bins:
                if not line.startswith("REMARK   3"):
                    in_bins = False
                    continue
                body = line[10:].strip()
                if not body:
                    in_bins = False
                    continue
                toks = body.split()
                # Standard Phenix bin row: BIN d_low - d_high COMPL NWORK NFREE RWORK RFREE ...
                if len(toks) >= 9 and toks[0].isdigit() and toks[2] == "-":
                    try:
                        nw = int(toks[5])
                        nf = int(toks[6])
                        rw_b = float(toks[7])
                        rf_b = float(toks[8])
                        sum_nw += nw
                        sum_nf += nf
                        sum_w += nw * rw_b
                        sum_f += nf * rf_b
                        n_bins += 1
                    except ValueError:
                        pass

    rw_prec = (sum_w / sum_nw) if sum_nw > 0 else rw_hdr
    rf_prec = (sum_f / sum_nf) if sum_nf > 0 else rf_hdr
    nf_final = sum_nf if sum_nf > 0 else nfree_hdr
    return {
        "rwork": rw_hdr,
        "rfree": rf_hdr,
        "rwork_prec": rw_prec,
        "rfree_prec": rf_prec,
        "n_free": nf_final,
        "n_work": sum_nw,
        "n_bins": n_bins,
        "d_min": d_min,
    }


def euler_char_surprisal_3d(
    u_max: float,
    v_asu: float,
    d_min: float = 0.96,
    tail_e: float = 0.0,
    tail_weight: float = 0.35,
) -> dict[str, float]:
    """
    Compute 3D Gaussian Random Field Excursion-Set Euler-Characteristic tail
    probability `P_EC(u_max)` and surprisal `S_EC` (in nats) for a worst two-sided
    difference-map peak `u_max = max |mFo - DFc| / sigma` over asymmetric-unit
    volume `v_asu` (A^3) at high-resolution limit `d_min` (A).

    Uses Adler-Taylor / Worsley 3D isotropic GRF correlation length `ell = 0.50 * d_min`:
        N_resel = V_asu / ((2 * pi)^2 * ell^3)
        P_EC(u) ~ 2 * N_resel * (u^2 - 1) * exp(-u^2 / 2)
        S_EC    = max(0, -ln min(1, P_EC(u_max))) + tail_weight * tail_e
    """
    u = max(0.0, float(u_max))
    ell = 0.50 * max(0.25, float(d_min))
    denom = ((2.0 * math.pi) ** 2) * (ell ** 3)
    n_resel = max(1.0, float(v_asu) / denom)

    if u > 1.2:
        p_raw = 2.0 * n_resel * ((u * u) - 1.0) * math.exp(-0.5 * u * u)
        p_clamped = max(1e-30, min(1.0, p_raw))
        s_peak = max(0.0, -math.log(p_clamped))
    else:
        p_clamped = 1.0
        s_peak = 0.0

    te = max(0.0, float(tail_e))
    s_tot = s_peak + float(tail_weight) * te
    return {
        "u_max": round(u, 4),
        "n_resel": round(n_resel, 3),
        "p_ec": p_clamped,
        "s_ec_peak": round(s_peak, 4),
        "tail_e": round(te, 4),
        "s_ec": round(s_tot, 4),
    }


def rfactor_nat_gain(
    rfree_base: float,
    rfree_cand: float,
    n_free: int,
    rwork_base: float | None = None,
    rwork_cand: float | None = None,
    alpha_eff: float = 0.15,
    work_weight: float = 0.25,
) -> float:
    """
    Convert a change in `R-free` (and optional `R-work`) across `n_free` free reflections
    into dimensionless log-likelihood nats (`> 0` favors candidate):

        dS_R = (2 * alpha_eff * N_free / R_free,base) * ((Rf_base - Rf_cand) + w * (Rw_base - Rw_cand))
    """
    rf0 = max(0.01, float(rfree_base))
    nf = max(1, int(n_free))
    rf_g = float(rfree_base) - float(rfree_cand)
    rw_g = 0.0
    if rwork_base is not None and rwork_cand is not None:
        rw_g = float(rwork_base) - float(rwork_cand)
    return (2.0 * float(alpha_eff) * nf / rf0) * (rf_g + float(work_weight) * rw_g)


def geometry_nat_gain(
    we_v2_base: float,
    we_v2_cand: float,
    nb_phys_base: float = 0.0,
    nb_phys_cand: float = 0.0,
    we_weight: float = 0.50,
    nb_weight: float = 0.25,
) -> float:
    """
    Convert quadratic geometry outlier sum (`wE_v2 ~ sum z^2`) and physical ensemble
    nonbonded contact strain (`NB_phys`) into Gaussian log-prior nats (`(1/2) z^2`):

        dS_geom = 0.50 * (wE_v2_base - wE_v2_cand) + 0.25 * (NB_base - NB_cand)
    """
    return float(we_weight) * (float(we_v2_base) - float(we_v2_cand)) + float(nb_weight) * (
        float(nb_phys_base) - float(nb_phys_cand)
    )


def _unpack_geom_dict(g: dict[str, Any]) -> tuple[float, float]:
    """Extract `(wE_like, nb_like)` from either a `wE_v2` summary dict or `EnergyEvaluator` breakdown."""
    if "wE" in g:
        we_val = float(g["wE"])
        nb_raw = g.get("nb_phys", 0.0)
        if isinstance(nb_raw, (list, tuple)):
            nb_val = float(nb_raw[0]) if nb_raw else 0.0
        else:
            nb_val = float(nb_raw or 0.0)
        return we_val, nb_val
    if "geom_plus_clash" in g:
        cov_only = (
            float(g.get("bond_z2", 0.0))
            + float(g.get("angle_z2", 0.0))
            + float(g.get("omega_z2", 0.0))
            + float(g.get("chiral_z2", 0.0))
            + float(g.get("plane_z2", 0.0))
            + float(g.get("ss_z2", 0.0))
        )
        return cov_only, float(g.get("clash", 0.0))
    raise KeyError("Expected geometry dict with 'wE' or 'geom_plus_clash'")


def same_mmtbx_topology(base_geom: dict[str, Any], cand_geom: dict[str, Any]) -> bool:
    """
    Verify identical covalent/Ramachandran/chirality restraint counts when `mmtbx`
    term dictionaries are present so no candidate move ever silently drops restraints.
    """
    bt = base_geom.get("terms")
    ct = cand_geom.get("terms")
    if not bt or not ct:
        # Built-in evaluator fallback: ensure skip-link vetoes do not increase
        return int(cand_geom.get("skip_link_vetoes", 0)) <= int(base_geom.get("skip_link_vetoes", 0))
    for k in ("BOND", "ANGLE", "OMEGA", "RAMA", "CHIR"):
        if bt.get(k, {}).get("N") != ct.get(k, {}).get("N"):
            return False
    return True


def joint_nat_gain(
    base_r: dict[str, Any],
    base_geom: dict[str, Any],
    base_ec: dict[str, Any] | None,
    cand_r: dict[str, Any],
    cand_geom: dict[str, Any],
    cand_ec: dict[str, Any] | None,
    alpha_eff: float = 0.15,
) -> dict[str, float]:
    """
    Compute dimensionless Common-Scale Nat surprisal reduction (`tot_nats > 0` favors candidate):

        tot_nats = dS_geom + dS_EC + dS_R
    """
    we_b, nb_b = _unpack_geom_dict(base_geom)
    we_c, nb_c = _unpack_geom_dict(cand_geom)
    we_g = we_b - we_c
    nb_g = nb_b - nb_c
    geom_nats = geometry_nat_gain(we_b, we_c, nb_b, nb_c)

    b_ec = base_ec or {}
    c_ec = cand_ec or {}
    if "s_ec_peak" in b_ec and "s_ec_peak" in c_ec:
        ec_g = (float(b_ec.get("s_ec", 0.0)) - float(c_ec.get("s_ec", 0.0)))
    else:
        ec_g = (float(b_ec.get("s_ec", 0.0)) - float(c_ec.get("s_ec", 0.0))) + 0.35 * (
            float(b_ec.get("tail_e", 0.0)) - float(c_ec.get("tail_e", 0.0))
        )

    rf_b = base_r.get("rfree_prec") if base_r.get("rfree_prec") is not None else base_r.get("rfree")
    rf_c = cand_r.get("rfree_prec") if cand_r.get("rfree_prec") is not None else cand_r.get("rfree")
    rw_b = base_r.get("rwork_prec") if base_r.get("rwork_prec") is not None else base_r.get("rwork")
    rw_c = cand_r.get("rwork_prec") if cand_r.get("rwork_prec") is not None else cand_r.get("rwork")

    if rf_b is not None and rf_c is not None:
        rf_g = float(rf_b) - float(rf_c)
        rw_g = (float(rw_b) - float(rw_c)) if (rw_b is not None and rw_c is not None) else 0.0
        n_free = max(500, int(base_r.get("n_free") or 1500))
        r_nats = rfactor_nat_gain(float(rf_b), float(rf_c), n_free, rw_b, rw_c, alpha_eff=alpha_eff)
    else:
        rf_g = 0.0
        rw_g = 0.0
        r_nats = 0.0

    tot_nats = geom_nats + ec_g + r_nats
    return {
        "tot_nats": tot_nats,
        "geom_nats": geom_nats,
        "we_g": we_g,
        "nb_g": nb_g,
        "ec_g": ec_g,
        "rf_g": rf_g,
        "rw_g": rw_g,
        "r_nats": r_nats,
    }


def is_candidate_acceptable(
    base_geom: dict[str, Any],
    cand_geom: dict[str, Any],
    metrics: dict[str, float],
    min_wev2_gain: float = 0.20,
    max_rfree_loss: float = 0.00022,
) -> bool:
    """
    Physical acceptance gate uniting geometry-driven and pinch-hinge X-ray / EC-driven moves:
      1. Exact topology conservation (`same_mmtbx_topology`).
      2. Never degrade shell-weighted `R-free` by more than `max_rfree_loss` (`+0.022%`).
      3. Either:
         a) Geometry-driven: `we_g >= min_wev2_gain`, `nb_g >= -2.0`, `tot_nats >= 0.25`; OR
         b) Pinch-hinge X-ray / EC / Nonbond-driven:
            `we_g >= -1.60`, `nb_g >= -0.15`, `tot_nats >= 0.85`, and
            `(rf_g >= 0.00014 or (rf_g >= 0.00007 and nb_g >= 0.80) or (ec_g >= 0.45 and rf_g >= 0.0))`.
    """
    if not same_mmtbx_topology(base_geom, cand_geom):
        return False
    if (-metrics["rf_g"]) > max_rfree_loss:
        return False

    we_g = metrics["we_g"]
    nb_g = metrics["nb_g"]
    rf_g = metrics["rf_g"]
    ec_g = metrics["ec_g"]
    tot = metrics["tot_nats"]

    if we_g >= min_wev2_gain and nb_g >= -2.0 and tot >= 0.25:
        return True
    if we_g >= -1.60 and nb_g >= -0.15 and tot >= 0.85:
        if rf_g >= 0.00014:
            return True
        if rf_g >= 0.00007 and nb_g >= 0.80:
            return True
        if ec_g >= 0.45 and rf_g >= 0.0:
            return True
    return False


# ---------------------------------------------------------------------------
# 2. MTZ `mFo-DFc` Euler-Characteristic Map Evaluation (In-Process or Subprocess)
# ---------------------------------------------------------------------------


def compute_fofc_euler_nats_mtz(
    mtz_path: str,
    d_min: float = 0.96,
    sample_rate: float = 3.0,
    tail_sigma: float = 3.5,
    tail_weight: float = 0.35,
) -> dict[str, float]:
    """
    Transform `FOFCWT/PHFOFCWT` (or `DELFWT/PHDELWT`) from `mtz_path` onto a 3D sigma-normalized
    grid using `gemmi` + `numpy` and return `euler_char_surprisal_3d(...)`.
    """
    import gemmi  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    mtz = gemmi.read_mtz_file(mtz_path)
    lbls = set(mtz.column_labels())
    if "FOFCWT" in lbls and "PHFOFCWT" in lbls:
        fc, pc = "FOFCWT", "PHFOFCWT"
    elif "DELFWT" in lbls and "PHDELWT" in lbls:
        fc, pc = "DELFWT", "PHDELWT"
    else:
        return {"u_max": 0.0, "n_resel": 1.0, "p_ec": 1.0, "s_ec_peak": 0.0, "tail_e": 0.0, "s_ec": 0.0}

    grid = mtz.transform_f_phi_to_map(fc, pc, sample_rate=float(sample_rate))
    grid.normalize()
    arr = np.abs(np.array(grid, copy=False))
    u_max = float(np.max(arr))
    n_ops = max(1, len(mtz.spacegroup.operations()))
    v_asu = float(mtz.cell.volume) / float(n_ops)

    ell = 0.50 * max(0.25, float(d_min))
    denom = ((2.0 * math.pi) ** 2) * (ell ** 3)
    n_resel = max(1.0, v_asu / denom)
    vox_per_resel = max(1.0, float(arr.size) / float(n_ops * n_resel))
    mask = arr > float(tail_sigma)
    tail_e = float(np.sum((arr[mask] - float(tail_sigma)) ** 2)) / vox_per_resel if np.any(mask) else 0.0

    return euler_char_surprisal_3d(u_max=u_max, v_asu=v_asu, d_min=d_min, tail_e=tail_e, tail_weight=tail_weight)


def compute_euler_char_fofc_batch(
    mtz_paths: list[str],
    work_dir: str | None = None,
    d_min: float = 0.96,
    settings: ComputeSettings | None = None,
    workers: int | None = None,
) -> dict[str, dict[str, float]]:
    """
    Evaluate `FOFCWT` Euler-characteristic surprisal across a batch of `.mtz` files.
    Uses `gemmi` + `numpy` directly in-process if available, or dispatches through
    `ComputeSettings.phenix_python`.
    """
    valid = [p for p in mtz_paths if p and os.path.isfile(p)]
    if not valid:
        return {}

    cfg = settings or ComputeSettings.load()
    n_workers = max(1, min(int(workers or cfg.max_workers), len(valid)))

    try:
        import gemmi as _g  # noqa: F401
        import numpy as _np  # noqa: F401

        out: dict[str, dict[str, float]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(compute_fofc_euler_nats_mtz, mp, d_min): mp for mp in valid}
            for fut in concurrent.futures.as_completed(futs):
                out[futs[fut]] = fut.result()
        return out
    except ImportError:
        pass

    tmp_ctx = tempfile.TemporaryDirectory(prefix="auto_ginn_ec_") if work_dir is None else None
    wdir = work_dir if work_dir is not None else tmp_ctx.name  # type: ignore[union-attr]
    os.makedirs(wdir, exist_ok=True)
    try:
        helper = os.path.join(wdir, "_ec_fofc_helper.py")
        in_json = os.path.join(wdir, "_ec_fofc_in.json")
        out_json = os.path.join(wdir, "_ec_fofc_out.json")
        with open(in_json, "w", encoding="utf-8") as jf:
            json.dump({"mtz_paths": valid, "d_min": float(d_min), "workers": n_workers}, jf)

        with open(helper, "w", encoding="utf-8") as hf:
            hf.write(
                "import concurrent.futures, json, math, sys\n"
                "import gemmi, numpy as np\n"
                "cfg = json.load(open(sys.argv[1], 'r', encoding='utf-8'))\n"
                "d_min = max(0.25, float(cfg['d_min']))\n"
                "ell = 0.50 * d_min\n"
                "denom = ((2.0 * math.pi) ** 2) * (ell ** 3)\n"
                "def score_one(mp):\n"
                "    mtz = gemmi.read_mtz_file(mp)\n"
                "    lbls = set(mtz.column_labels())\n"
                "    if 'FOFCWT' in lbls and 'PHFOFCWT' in lbls:\n"
                "        fc, pc = 'FOFCWT', 'PHFOFCWT'\n"
                "    elif 'DELFWT' in lbls and 'PHDELWT' in lbls:\n"
                "        fc, pc = 'DELFWT', 'PHDELWT'\n"
                "    else:\n"
                "        return mp, {'u_max': 0.0, 's_ec_peak': 0.0, 'tail_e': 0.0, 's_ec': 0.0}\n"
                "    grid = mtz.transform_f_phi_to_map(fc, pc, sample_rate=3.0)\n"
                "    grid.normalize()\n"
                "    arr = np.abs(np.array(grid, copy=False))\n"
                "    u_max = float(np.max(arr))\n"
                "    n_ops = max(1, len(mtz.spacegroup.operations()))\n"
                "    v_asu = float(mtz.cell.volume) / float(n_ops)\n"
                "    n_resel = max(1.0, v_asu / denom)\n"
                "    if u_max > 1.2:\n"
                "        p_ec = 2.0 * n_resel * ((u_max * u_max) - 1.0) * math.exp(-0.5 * u_max * u_max)\n"
                "        s_peak = max(0.0, -math.log(max(1e-30, min(1.0, p_ec))))\n"
                "    else:\n"
                "        s_peak = 0.0\n"
                "    vox_per_resel = max(1.0, float(arr.size) / float(n_ops * n_resel))\n"
                "    mask = arr > 3.5\n"
                "    tail_e = float(np.sum((arr[mask] - 3.5) ** 2)) / vox_per_resel if np.any(mask) else 0.0\n"
                "    s_ec = s_peak + 0.35 * tail_e\n"
                "    return mp, {'u_max': round(u_max, 4), 's_ec_peak': round(s_peak, 4), 'tail_e': round(tail_e, 4), 's_ec': round(s_ec, 4)}\n"
                "res = {}\n"
                "with concurrent.futures.ThreadPoolExecutor(max_workers=int(cfg['workers'])) as ex:\n"
                "    for k, v in ex.map(score_one, cfg['mtz_paths']):\n"
                "        res[k] = v\n"
                "json.dump(res, open(sys.argv[2], 'w', encoding='utf-8'))\n"
            )

        cmd = shlex.split(cfg.phenix_python) + [helper, in_json, out_json]
        subprocess.run(cmd, env=cfg.build_env(), check=True)
        with open(out_json, "r", encoding="utf-8") as rf:
            return json.load(rf)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def score_pdbs_geometry_batch(
    pdb_paths: list[str],
    work_dir: str,
    settings: ComputeSettings | None = None,
    wev2_script: str | None = None,
    workers: int | None = None,
    cdl: bool = True,
    skip_cutoff: float = 3.05,
) -> dict[str, dict[str, Any]]:
    """
    Score a batch of PDBs with external `wE_v2.py` (when `wev2_script` or `cfg.wev2_script`
    is configured), falling back seamlessly to built-in pure-Python `EnergyEvaluator`
    quadratic restraint + nonbonded breakdowns when no external `wE_v2` script is configured.
    """
    if not pdb_paths:
        return {}
    cfg = settings or ComputeSettings.load()
    script = (wev2_script or cfg.wev2_script or "").strip()

    if not script:
        out: dict[str, dict[str, Any]] = {}
        for p in pdb_paths:
            mdl = StructureModel.from_pdb(p)
            ev = EnergyEvaluator(mdl, skip_link_cutoff=skip_cutoff)
            out[p] = ev.total_energy_breakdown()
        return out

    os.makedirs(work_dir, exist_ok=True)
    n_workers = max(1, min(int(workers or cfg.max_workers), len(pdb_paths)))
    chunks: list[list[str]] = [[] for _ in range(n_workers)]
    for i, p in enumerate(pdb_paths):
        chunks[i % n_workers].append(p)
    chunks = [c for c in chunks if c]

    def run_chunk(idx_chunk: tuple[int, list[str]]) -> dict[str, dict[str, Any]]:
        c_idx, c_pdbs = idx_chunk
        j_out = os.path.join(work_dir, f"wev2_batch_{c_idx:02d}.json")
        l_out = os.path.join(work_dir, f"wev2_batch_{c_idx:02d}.log")
        cmd = shlex.split(cfg.phenix_python) + [
            script,
            *c_pdbs,
            f"cdl={'True' if cdl else 'False'}",
            "round=0",
            f"json={j_out}",
        ]
        with open(l_out, "w", encoding="utf-8") as lf:
            subprocess.run(cmd, env=cfg.build_env(), stdout=lf, stderr=subprocess.STDOUT, check=True)
        with open(j_out, "r", encoding="utf-8") as jf:
            data = json.load(jf)
        if isinstance(data, dict):
            return {c_pdbs[0]: data}
        return {item["pdb"]: item for item in data}

    res: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        futs = [pool.submit(run_chunk, (i, ch)) for i, ch in enumerate(chunks)]
        for fut in concurrent.futures.as_completed(futs):
            res.update(fut.result())
    return res


def score_pair_nats(
    base_pdb: str,
    cand_pdb: str,
    base_mtz: str | None = None,
    cand_mtz: str | None = None,
    settings: ComputeSettings | None = None,
    wev2_script: str | None = None,
    alpha_eff: float = 0.15,
    skip_cutoff: float = 3.05,
    work_dir: str | None = None,
) -> dict[str, Any]:
    """
    Compare a `(base_pdb, cand_pdb)` pair (and optional `FOFCWT` `.mtz` files) on the
    dimensionless Common-Scale Nat ruler and evaluate `is_candidate_acceptable`.
    """
    cfg = settings or ComputeSettings.load()
    base_r = parse_pdb_precise_rfactors(base_pdb)
    cand_r = parse_pdb_precise_rfactors(cand_pdb)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="auto_ginn_pair_") if work_dir is None else None
    wdir = work_dir if work_dir is not None else tmp_ctx.name  # type: ignore[union-attr]
    try:
        gmap = score_pdbs_geometry_batch(
            [base_pdb, cand_pdb],
            work_dir=os.path.join(wdir, "geom"),
            settings=cfg,
            wev2_script=wev2_script,
            workers=2,
            skip_cutoff=skip_cutoff,
        )
        mtzs = [m for m in (base_mtz, cand_mtz) if m and os.path.isfile(m)]
        ec_map = (
            compute_euler_char_fofc_batch(
                mtzs,
                work_dir=os.path.join(wdir, "ec"),
                d_min=float(base_r.get("d_min") or 0.96),
                settings=cfg,
                workers=2,
            )
            if mtzs
            else {}
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    b_geom = gmap[base_pdb]
    c_geom = gmap[cand_pdb]
    b_ec = ec_map.get(base_mtz or "", {"u_max": 0.0, "s_ec_peak": 0.0, "tail_e": 0.0, "s_ec": 0.0})
    c_ec = ec_map.get(cand_mtz or "", {"u_max": 0.0, "s_ec_peak": 0.0, "tail_e": 0.0, "s_ec": 0.0})
    metrics = joint_nat_gain(base_r, b_geom, b_ec, cand_r, c_geom, c_ec, alpha_eff=alpha_eff)
    acceptable = is_candidate_acceptable(b_geom, c_geom, metrics)
    return {
        "acceptable": acceptable,
        "metrics": metrics,
        "base_r": base_r,
        "cand_r": cand_r,
        "base_ec": b_ec,
        "cand_ec": c_ec,
    }


# ---------------------------------------------------------------------------
# 3. Complete Pinch-Hinge, Sidechain, Carbonyl & 2-Interval Super-Domain Moves
# ---------------------------------------------------------------------------


def _residue_max_sep(rg: Any, L1: str, L2: str) -> float:
    if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
        return 0.0
    k1 = rg.slot_letters.index(L1)
    k2 = rg.slot_letters.index(L2)
    mx = 0.0
    for an in rg.heavy_names:
        p1 = rg.get_heavy_xyz(an, k1)
        p2 = rg.get_heavy_xyz(an, k2)
        if p1 is not None and p2 is not None:
            d = dist3(p1, p2)
            if d > mx:
                mx = d
    return mx


def _atom_sep(rg: Any, an: str, L1: str, L2: str) -> float:
    if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
        return 999.0
    k1 = rg.slot_letters.index(L1)
    k2 = rg.slot_letters.index(L2)
    p1 = rg.get_heavy_xyz(an, k1)
    p2 = rg.get_heavy_xyz(an, k2)
    if p1 is None or p2 is None:
        return 999.0
    return dist3(p1, p2)


def _junction_min_bb_sep(pres: list[Any], j: int, L1: str, L2: str) -> float:
    if j <= 0 or j >= len(pres):
        return 0.0
    r_prev, r_cur = pres[j - 1], pres[j]
    return min(
        _atom_sep(r_prev, "CA", L1, L2),
        _atom_sep(r_prev, "C", L1, L2),
        _atom_sep(r_cur, "N", L1, L2),
        _atom_sep(r_cur, "CA", L1, L2),
    )


def compute_junction_couplings(mdl: StructureModel, ev: EnergyEvaluator, L1: str, L2: str) -> dict[int, dict[str, Any]]:
    """
    Compute exact local covalent crossover strain `J_j` across the 3 candidate cut bonds
    (`CA_C` on `j-1`, `C_N` between `j-1` and `j`, `N_CA` on `j`) plus spatial backbone
    pinch separation `bb_sep` at every chain junction `j = 1..N-1`.
    """
    pres = mdl.protein_residues
    n_res = len(pres)
    info: dict[int, dict[str, Any]] = {
        0: {"J": 0.0, "modes": {"C_N": 0.0}, "bb_sep": 0.0},
        n_res: {"J": 0.0, "modes": {"C_N": 0.0}, "bb_sep": 0.0},
    }

    def pair_cov(j_idx: int) -> float:
        tot = 0.0
        for r_i in (j_idx - 1, j_idx):
            rg = pres[r_i]
            for k in range(rg.K):
                eb, ea, ec, ep = ev.residue_intra_slot_energy(r_i, k)
                tot += eb + ea + ec + ep
        r1, r2 = pres[j_idx - 1], pres[j_idx]
        for k1, let in enumerate(r1.slot_letters):
            if let in r2.slot_letters:
                k2 = r2.slot_letters.index(let)
                _, eb, ea, ew, ep, _ = ev.peptide_pair_energy(j_idx - 1, k1, j_idx, k2)
                tot += eb + ea + ew + ep
        return tot

    for j in range(1, n_res):
        r1, r2 = pres[j - 1], pres[j]
        if r1.chain != r2.chain or (r2.resseq - r1.resseq) != 1:
            info[j] = {"J": 0.0, "modes": {"C_N": 0.0}, "bb_sep": 0.0}
            continue
        if (
            L1 not in r1.slot_letters
            or L2 not in r1.slot_letters
            or L1 not in r2.slot_letters
            or L2 not in r2.slot_letters
        ):
            info[j] = {"J": 0.0, "modes": {"C_N": 0.0}, "bb_sep": _junction_min_bb_sep(pres, j, L1, L2)}
            continue

        base_c = pair_cov(j)
        s1_let, s2_let = list(r1.slot_letters), list(r2.slot_letters)
        s1_nd = {nk: list(v) for nk, v in r1.nodes.items()}
        s2_nd = {nk: list(v) for nk, v in r2.nodes.items()}
        k1a, k1b = r1.slot_letters.index(L1), r1.slot_letters.index(L2)
        k2a, k2b = r2.slot_letters.index(L1), r2.slot_letters.index(L2)
        p1 = list(range(r1.K))
        p1[k1a], p1[k1b] = k1b, k1a
        p2 = list(range(r2.K))
        p2[k2a], p2[k2b] = k2b, k2a

        modes: dict[str, float] = {}
        for m in ("C_N", "CA_C", "N_CA"):
            if m == "N_CA" and r2.resname == "PRO":
                continue
            if m == "C_N":
                r2.slot_letters[k2a], r2.slot_letters[k2b] = L2, L1
            elif m == "CA_C":
                r1.permute_nodes([nk for nk in ("C", "O", "OXT") if nk in r1.nodes], p1)
                r2.slot_letters[k2a], r2.slot_letters[k2b] = L2, L1
            elif m == "N_CA":
                r2.permute_nodes([nk for nk in r2.nodes if nk != "N"], p2)
            dc = pair_cov(j) - base_c
            modes[m] = dc + (0.0 if m == "C_N" else 0.4)
            r1.slot_letters = list(s1_let)
            r2.slot_letters = list(s2_let)
            r1.nodes = {nk: list(v) for nk, v in s1_nd.items()}
            r2.nodes = {nk: list(v) for nk, v in s2_nd.items()}

        info[j] = {
            "J": min(modes.values()),
            "modes": modes,
            "bb_sep": _junction_min_bb_sep(pres, j, L1, L2),
        }
    return info


def _apply_cut_segment(
    mdl: StructureModel,
    L1: str,
    L2: str,
    j_left: int,
    left_cut_mode: str,
    j_right: int,
    right_cut_mode: str,
    ss_mode: str = "pull",
) -> set[tuple[int, str]] | None:
    pres = mdl.protein_residues
    n_res = len(pres)
    touched: set[tuple[int, str]] = set()

    if left_cut_mode == "CA_C" and j_left == 0:
        return None
    if left_cut_mode == "N_CA" and pres[j_left].resname == "PRO":
        return None
    if right_cut_mode == "N_CA":
        if j_right >= n_res or pres[j_right].resname == "PRO":
            return None

    def swap_nodes_in_res(r_idx: int, node_keys: list[str]) -> bool:
        rg = pres[r_idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
            return False
        k1 = rg.slot_letters.index(L1)
        k2 = rg.slot_letters.index(L2)
        valid = [nk for nk in node_keys if nk in rg.nodes]
        if not valid:
            return False
        perm = list(range(rg.K))
        perm[k1], perm[k2] = k2, k1
        rg.permute_nodes(valid, perm)
        for nk in valid:
            touched.add((r_idx, nk))
        return True

    def swap_whole_res(r_idx: int) -> bool:
        rg = pres[r_idx]
        has1 = L1 in rg.slot_letters
        has2 = L2 in rg.slot_letters
        if has1 and has2:
            k1 = rg.slot_letters.index(L1)
            k2 = rg.slot_letters.index(L2)
            rg.slot_letters[k1], rg.slot_letters[k2] = L2, L1
            for nk in rg.nodes:
                touched.add((r_idx, nk))
            return True
        if has1:
            rg.slot_letters[rg.slot_letters.index(L1)] = L2
            for nk in rg.nodes:
                touched.add((r_idx, nk))
            return True
        if has2:
            rg.slot_letters[rg.slot_letters.index(L2)] = L1
            for nk in rg.nodes:
                touched.add((r_idx, nk))
            return True
        return False

    if left_cut_mode == "CA_C":
        swap_nodes_in_res(j_left - 1, ["C", "O", "OXT"])

    for i in range(j_left, j_right):
        rg = pres[i]
        all_nds = list(rg.nodes.keys())
        exclude: set[str] = set()
        if i == j_left and left_cut_mode == "N_CA":
            exclude.add("N")
        if i == j_right - 1 and right_cut_mode == "CA_C":
            exclude.update(("C", "O", "OXT"))
        if not exclude:
            swap_whole_res(i)
        else:
            swap_nodes_in_res(i, [nk for nk in all_nds if nk not in exclude])

    if right_cut_mode == "N_CA":
        swap_nodes_in_res(j_right, ["N"])

    if ss_mode in ("pull", "keep"):
        inside = set(range(j_left, j_right))
        for i1, i2 in mdl.disulfide_pairs:
            in1 = i1 in inside
            in2 = i2 in inside
            if in1 == in2:
                continue
            c_in = i1 if in1 else i2
            c_out = i2 if in1 else i1
            if ss_mode == "pull":
                swap_nodes_in_res(c_out, ["CB", "SG"])
            elif ss_mode == "keep":
                rg_in = pres[c_in]
                if L1 in rg_in.slot_letters and L2 in rg_in.slot_letters:
                    k1 = rg_in.slot_letters.index(L1)
                    k2 = rg_in.slot_letters.index(L2)
                    perm = list(range(rg_in.K))
                    perm[k1], perm[k2] = k2, k1
                    valid = [nk for nk in ("CB", "SG") if nk in rg_in.nodes]
                    rg_in.permute_nodes(valid, perm)
                    for nk in valid:
                        touched.discard((c_in, nk))

    return touched


def apply_candidate_spec(mdl: StructureModel, spec: tuple[Any, ...]) -> set[tuple[int, str]] | None:
    """
    Apply a candidate swap specification onto `mdl` in-place and return touched `(res_idx, node_key)` pairs.
    Supported kinds: `'ss'`, `'sc'`, `'sc_cg'`, `'nh'`, `'co'`, `'res_let'`, `'seg1'`, `'seg2'`.
    """
    kind = spec[0]
    pres = mdl.protein_residues

    if kind == "sc":
        _, L1, L2, r_idx = spec
        rg = pres[r_idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
            return None
        k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
        sc_nodes = [nk for nk in rg.nodes if nk not in ("N", "CA", "C", "O", "OXT")]
        if not sc_nodes:
            return None
        perm = list(range(rg.K))
        perm[k1], perm[k2] = k2, k1
        rg.permute_nodes(sc_nodes, perm)
        return {(r_idx, nk) for nk in sc_nodes}

    if kind == "sc_cg":
        _, L1, L2, r_idx = spec
        rg = pres[r_idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
            return None
        k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
        cg_nodes = [nk for nk in rg.nodes if nk not in ("N", "CA", "C", "O", "OXT", "CB")]
        if not cg_nodes:
            return None
        perm = list(range(rg.K))
        perm[k1], perm[k2] = k2, k1
        rg.permute_nodes(cg_nodes, perm)
        return {(r_idx, nk) for nk in cg_nodes}

    if kind == "nh":
        _, L1, L2, r_idx = spec
        rg = pres[r_idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters or "N" not in rg.nodes:
            return None
        k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
        perm = list(range(rg.K))
        perm[k1], perm[k2] = k2, k1
        rg.permute_nodes(["N"], perm)
        return {(r_idx, "N")}

    if kind == "co":
        _, L1, L2, r_idx = spec
        rg = pres[r_idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
            return None
        k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
        co_nodes = [nk for nk in ("C", "O", "OXT") if nk in rg.nodes]
        if not co_nodes:
            return None
        perm = list(range(rg.K))
        perm[k1], perm[k2] = k2, k1
        rg.permute_nodes(co_nodes, perm)
        return {(r_idx, nk) for nk in co_nodes}

    if kind == "res_let":
        _, L1, L2, r_idx = spec
        rg = pres[r_idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
            return None
        k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
        rg.slot_letters[k1], rg.slot_letters[k2] = L2, L1
        return {(r_idx, nk) for nk in rg.nodes}

    if kind == "ss":
        _, L1, L2, i1, i2 = spec
        tset: set[tuple[int, str]] = set()
        for idx in (i1, i2):
            rg = pres[idx]
            if L1 in rg.slot_letters and L2 in rg.slot_letters:
                k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
                perm = list(range(rg.K))
                perm[k1], perm[k2] = k2, k1
                valid = [nk for nk in ("CB", "SG") if nk in rg.nodes]
                rg.permute_nodes(valid, perm)
                for nk in valid:
                    tset.add((idx, nk))
        return tset

    if kind == "seg1":
        _, L1, L2, jl, lm, jr, rm, ssm = spec
        return _apply_cut_segment(mdl, L1, L2, jl, lm, jr, rm, ss_mode=ssm)

    if kind == "seg2":
        _, L1, L2, jla, lma, jra, rma, jlb, lmb, jrb, rmb, ssm = spec
        t1 = _apply_cut_segment(mdl, L1, L2, jla, lma, jra, rma, ss_mode="none")
        t2 = _apply_cut_segment(mdl, L1, L2, jlb, lmb, jrb, rmb, ss_mode="none")
        if not t1 or not t2:
            return None
        tset = set(t1) | set(t2)
        if ssm in ("pull", "keep"):
            inside = set(range(jla, jra)) | set(range(jlb, jrb))
            for x, y in mdl.disulfide_pairs:
                if (x in inside) == (y in inside):
                    continue
                cin = x if x in inside else y
                cout = y if x in inside else x
                t_idx = cout if ssm == "pull" else cin
                rg = pres[t_idx]
                if L1 in rg.slot_letters and L2 in rg.slot_letters:
                    k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
                    perm = list(range(rg.K))
                    perm[k1], perm[k2] = k2, k1
                    valid = [nk for nk in ("CB", "SG") if nk in rg.nodes]
                    rg.permute_nodes(valid, perm)
                    for nk in valid:
                        if ssm == "pull":
                            tset.add((t_idx, nk))
                        else:
                            tset.discard((t_idx, nk))
        return tset

    raise ValueError(f"Unknown candidate spec kind: {kind!r}")


def conflict_residues_for_touched(
    touched: set[tuple[int, str]],
    n_res: int,
    ss_partners: dict[int, list[int]],
    margin: int = 1,
) -> set[int]:
    """Return residue indices touched expanded by `+-margin` sequence neighbors and disulfide partners."""
    base_r = {r_idx for (r_idx, _) in touched}
    out: set[int] = set()
    for r in base_r:
        for d in range(-margin, margin + 1):
            if 0 <= r + d < n_res:
                out.add(r + d)
        for p in ss_partners.get(r, ()):
            out.add(p)
    return out


def enumerate_pinch_and_superdomain_candidates(
    pdb_path: str,
    geo_path: str | None = None,
    j_wall: float = 28.0,
    max_dcov: float = 50.0,
    skip_cutoff: float = 3.05,
    max_candidates: int = 185,
    max_seg_len: int = 0,
    max_letter_rank: int = 3,
) -> tuple[list[dict[str, Any]], StructureModel, EnergyEvaluator]:
    """
    Blind candidate enumeration capturing sub-`0.16 A` pinch-bounded 1-interval segments,
    2-interval disulfide-bridged 3D super-domains (`seg2`, `pull` & `keep` SS modes),
    standalone disulfides (`[CB, SG]`), peptide carbonyls (`[C, O]`), and split sidechains.
    """
    base_mdl = StructureModel.from_pdb(pdb_path)
    base_ev = EnergyEvaluator(base_mdl, geo_path=geo_path, skip_link_cutoff=skip_cutoff)
    base_bd = base_ev.total_energy_breakdown()
    base_cov_total = (
        base_bd["bond_z2"]
        + base_bd["angle_z2"]
        + base_bd["omega_z2"]
        + base_bd["chiral_z2"]
        + base_bd["plane_z2"]
        + base_bd["ss_z2"]
    )
    pres = base_mdl.protein_residues
    n_res = len(pres)
    alphabet = base_mdl.protein_alphabet
    if len(alphabet) < 2:
        return [], base_mdl, base_ev

    is_two_state = len(alphabet) == 2
    lim = min(max_letter_rank, len(alphabet))
    letter_pairs = (
        [(alphabet[0], alphabet[1])]
        if is_two_state
        else [(alphabet[a], alphabet[b]) for a in range(lim) for b in range(a + 1, lim)]
    )

    ss_partners: dict[int, list[int]] = {}
    for i1, i2 in base_mdl.disulfide_pairs:
        ss_partners.setdefault(i1, []).append(i2)
        ss_partners.setdefault(i2, []).append(i1)

    cands_sc_ss: list[dict[str, Any]] = []
    cands_dom: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str, frozenset[tuple[int, str]]]] = set()

    for L1, L2 in letter_pairs:
        all_pair_nodes = frozenset(
            (i, nk)
            for i, rg in enumerate(pres)
            if L1 in rg.slot_letters and L2 in rg.slot_letters
            for nk in rg.nodes
        )
        if not all_pair_nodes:
            continue

        def make_entry(name: str, desc: str, spec: tuple[Any, ...], bucket: list[dict[str, Any]]) -> None:
            cm = base_mdl.clone()
            tset = apply_candidate_spec(cm, spec)
            if not tset:
                return
            fs = frozenset(tset)
            sig = (L1, L2, fs)
            comp_sig = (L1, L2, all_pair_nodes - fs)
            if sig in seen_sigs or (is_two_state and comp_sig in seen_sigs):
                return
            ev_c = EnergyEvaluator(cm, geo_path=geo_path, skip_link_cutoff=skip_cutoff, reuse_from=base_ev)
            bd_c = ev_c.total_energy_breakdown()
            if bd_c["skip_link_vetoes"] > base_bd["skip_link_vetoes"]:
                return
            dcov = (
                bd_c["bond_z2"]
                + bd_c["angle_z2"]
                + bd_c["omega_z2"]
                + bd_c["chiral_z2"]
                + bd_c["plane_z2"]
                + bd_c["ss_z2"]
                - base_cov_total
            )
            if spec[0] not in ("ss", "sc", "sc_cg", "co", "nh") and dcov > max_dcov:
                return
            if spec[0] in ("sc", "sc_cg", "co", "nh") and dcov > 95.0:
                return
            if cm.water_residues:
                AutoGinnOptimizer(cm, ev_c, verbose=False).optimize_waters()
            seen_sigs.add(sig)
            bucket.append({
                "name": name,
                "desc": desc,
                "kind": spec[0],
                "L1": L1,
                "L2": L2,
                "touched": set(tset),
                "conflict_res": conflict_residues_for_touched(tset, n_res, ss_partners, margin=1),
                "spec": spec,
                "d_cov": dcov,
                "d_geom_unrelaxed": bd_c["geom_plus_clash"] - base_bd["geom_plus_clash"],
                "d_clash_unrelaxed": bd_c["clash"] - base_bd["clash"],
                "model": cm,
            })

        # 1. Standalone disulfide [CB, SG] flips
        for i1, i2 in base_mdl.disulfide_pairs:
            r1, r2 = pres[i1], pres[i2]
            if all(let in r.slot_letters for r in (r1, r2) for let in (L1, L2)):
                max_ss_sep = max(
                    _atom_sep(r1, "CB", L1, L2),
                    _atom_sep(r1, "SG", L1, L2),
                    _atom_sep(r2, "CB", L1, L2),
                    _atom_sep(r2, "SG", L1, L2),
                )
                if max_ss_sep >= 0.05:
                    make_entry(
                        f"ss_{r1.chain}{r1.resseq}_{r2.chain}{r2.resseq}_{L1}{L2}",
                        f"Disulfide {r1.chain}:{r1.resseq}-{r2.chain}:{r2.resseq} [CB,SG] {L1}<->{L2}",
                        ("ss", L1, L2, i1, i2),
                        cands_sc_ss,
                    )

        # 2. Split sidechains (`sc_`, `sccg_`) and peptide carbonyls (`co_`)
        for i, rg in enumerate(pres):
            if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
                continue
            ca_s = _atom_sep(rg, "CA", L1, L2)
            o_s = _atom_sep(rg, "O", L1, L2)
            if 0.20 <= o_s < 90.0 and ca_s <= 0.45:
                make_entry(
                    f"co_{rg.chain}{rg.resseq}_{L1}{L2}",
                    f"Carbonyl {rg.chain}:{rg.resname}{rg.resseq} [C,O] {L1}<->{L2}",
                    ("co", L1, L2, i),
                    cands_sc_ss,
                )
            if rg.resname in ("GLY", "ALA", "PRO", "CYS"):
                continue
            sc_s = _residue_max_sep(rg, L1, L2)
            if ca_s <= 0.42 and sc_s >= 0.18 and (sc_s - ca_s) >= 0.06:
                make_entry(
                    f"sc_{rg.chain}{rg.resseq}_{L1}{L2}",
                    f"Sidechain {rg.chain}:{rg.resname}{rg.resseq} [CB..tip] {L1}<->{L2}",
                    ("sc", L1, L2, i),
                    cands_sc_ss,
                )
                if rg.resname not in ("SER", "VAL", "THR") and sc_s >= 0.28:
                    make_entry(
                        f"sccg_{rg.chain}{rg.resseq}_{L1}{L2}",
                        f"Sidechain {rg.chain}:{rg.resname}{rg.resseq} [CG..tip] {L1}<->{L2}",
                        ("sc_cg", L1, L2, i),
                        cands_sc_ss,
                    )

        # 3. Pinch-valley cuts (`J <= j_wall`, including tight spatial pinches `bb_sep <= 0.16 A`)
        j_info = compute_junction_couplings(base_mdl, base_ev, L1, L2)
        low_js = [j for j in range(0, n_res + 1) if j_info[j]["J"] <= j_wall]
        valleys: list[list[int]] = []
        for j in low_js:
            if not valleys or j > valleys[-1][-1] + 1:
                valleys.append([j])
            else:
                valleys[-1].append(j)

        valley_reps: list[list[int]] = []
        for v in valleys:
            reps: set[int] = set()
            if 0 in v:
                reps.add(0)
            if n_res in v:
                reps.add(n_res)
            nt = [j for j in v if 0 < j < n_res]
            if nt:
                reps.add(min(nt, key=lambda x: j_info[x]["J"]))
                reps.add(nt[0])
                reps.add(nt[-1])
                for j in nt:
                    if j_info[j]["bb_sep"] <= 0.16 or j_info[j]["J"] <= 8.0:
                        reps.add(j)
            valley_reps.append(sorted(reps))

        intervals: set[tuple[int, int]] = set()
        for va in range(len(valley_reps)):
            for vb in range(va + 1, len(valley_reps)):
                for jl in valley_reps[va]:
                    for jr in valley_reps[vb]:
                        if 1 <= (jr - jl) and not (jl == 0 and jr == n_res):
                            if pres[jl].chain == pres[jr - 1].chain:
                                intervals.add((jl, jr))

        for v in valleys:
            for a_i in range(len(v)):
                for b_i in range(a_i + 1, len(v)):
                    jl, jr = v[a_i], v[b_i]
                    if 1 <= (jr - jl) <= 10 and not (jl == 0 and jr == n_res):
                        if pres[jl].chain != pres[jr - 1].chain:
                            continue
                        msep = max(_residue_max_sep(pres[i], L1, L2) for i in range(jl, jr))
                        if msep >= 0.15 and j_info[jl]["J"] <= 18.0 and j_info[jr]["J"] <= 18.0:
                            intervals.add((jl, jr))

        for jl, jr in sorted(intervals):
            if max_seg_len > 0 and (jr - jl) > max_seg_len:
                continue
            if max(_residue_max_sep(pres[i], L1, L2) for i in range(jl, jr)) < 0.15:
                continue
            lm = min(j_info[jl]["modes"].items(), key=lambda kv: kv[1])[0]
            rm = min(j_info[jr]["modes"].items(), key=lambda kv: kv[1])[0]
            inside = set(range(jl, jr))
            has_ext_ss = any((x in inside) != (y in inside) for (x, y) in base_mdl.disulfide_pairs)
            ss_modes = ["pull", "keep"] if has_ext_ss else ["none"]
            ch = pres[jl].chain
            r_start, r_end = pres[jl].resseq, pres[jr - 1].resseq
            for ssm in ss_modes:
                ss_tag = f"_{ssm}SS" if has_ext_ss else ""
                make_entry(
                    f"seg_{ch}{r_start}_{r_end}{ss_tag}_{L1}{L2}",
                    f"Seg {ch}:[{r_start}..{r_end}] ({lm}..{rm}{ss_tag}) {L1}<->{L2}",
                    ("seg1", L1, L2, jl, lm, jr, rm, ssm),
                    cands_dom,
                )

        # 4. Disulfide-bridged 2-interval 3D super-domains (`seg2`)
        all_rep_cuts = sorted({j for reps in valley_reps for j in reps})

        def local_cys_ivs(cys_idx: int, top_k: int = 4) -> list[tuple[int, int]]:
            ch_c = pres[cys_idx].chain
            lefts = [j for j in all_rep_cuts if j <= cys_idx and pres[j].chain == ch_c]
            rights = [j for j in all_rep_cuts if j >= cys_idx + 1 and pres[j - 1].chain == ch_c]
            scored: list[tuple[float, int, int, int]] = []
            for jl in lefts:
                for jr in rights:
                    if 1 <= (jr - jl) <= 15:
                        scored.append((j_info[jl]["J"] + j_info[jr]["J"], jr - jl, jl, jr))
            scored.sort()
            return [(jl, jr) for _, _, jl, jr in scored[:top_k]]

        for c1, c2 in ([] if max_seg_len > 0 else base_mdl.disulfide_pairs):
            ia_list = local_cys_ivs(c1, top_k=4)
            ib_list = local_cys_ivs(c2, top_k=4)
            for jla, jra in ia_list:
                for jlb, jrb in ib_list:
                    if pres[jla].chain == pres[jlb].chain and jra > jlb:
                        continue
                    lma = min(j_info[jla]["modes"].items(), key=lambda kv: kv[1])[0]
                    rma = min(j_info[jra]["modes"].items(), key=lambda kv: kv[1])[0]
                    lmb = min(j_info[jlb]["modes"].items(), key=lambda kv: kv[1])[0]
                    rmb = min(j_info[jrb]["modes"].items(), key=lambda kv: kv[1])[0]
                    inside = set(range(jla, jra)) | set(range(jlb, jrb))
                    has_ext_ss = any((x in inside) != (y in inside) for (x, y) in base_mdl.disulfide_pairs)
                    ss_modes = ["pull", "keep"] if has_ext_ss else ["none"]
                    ca, cb = pres[jla].chain, pres[jlb].chain
                    ra1, ra2 = pres[jla].resseq, pres[jra - 1].resseq
                    rb1, rb2 = pres[jlb].resseq, pres[jrb - 1].resseq
                    for ssm in ss_modes:
                        stag = f"_{ssm}SS" if has_ext_ss else ""
                        make_entry(
                            f"ssdom_{ca}{ra1}_{ra2}_p_{cb}{rb1}_{rb2}{stag}_{L1}{L2}",
                            f"SSDom {ca}:[{ra1}..{ra2}]+{cb}:[{rb1}..{rb2}]{stag} {L1}<->{L2}",
                            ("seg2", L1, L2, jla, lma, jra, rma, jlb, lmb, jrb, rmb, ssm),
                            cands_dom,
                        )

    cands_dom.sort(key=lambda c: (max(0.0, c["d_cov"]) + 0.35 * max(-25.0, c["d_clash_unrelaxed"])))
    budget_dom = max(20, max_candidates - len(cands_sc_ss))
    return cands_sc_ss + cands_dom[:budget_dom], base_mdl, base_ev


# ---------------------------------------------------------------------------
# 4. Multi-Round Blind Common-Scale Nat Untangling Loop
# ---------------------------------------------------------------------------


def _refine_candidate_for_nats(
    work_dir: str,
    in_pdb: str,
    mtz_path: str,
    eff_files: list[str] | None,
    macrocycles: int,
    wxc_scale: float | None,
    seed: int,
    rfree_label: str | None,
    settings: ComputeSettings,
) -> dict[str, Any]:
    os.makedirs(work_dir, exist_ok=True)
    local_in = os.path.join(work_dir, "in.pdb")
    shutil.copy2(in_pdb, local_in)

    cmd_base = shlex.split(settings.phenix_refine)
    for ef in eff_files or []:
        cmd_base.append(os.path.abspath(ef))
    cmd_base.extend([
        "in.pdb",
        os.path.abspath(mtz_path),
        f"refinement.main.number_of_macro_cycles={int(macrocycles)}",
        f"refinement.main.random_seed={int(seed)}",
        "write_maps=False",
        "write_map_coefficients=True",
        "write_geo_file=False",
        "write_def_file=False",
        "write_eff_file=False",
        "write_model_cif_file=False",
        "prefix=eval",
        "--overwrite",
    ])
    if rfree_label:
        cmd_base.append(f"refinement.input.xray_data.r_free_flags.label={rfree_label}")
    if wxc_scale is not None:
        cmd_base.append(f"refinement.target_weights.wxc_scale={float(wxc_scale)}")

    cmd = settings.build_command(cmd_base, use_srun=True)
    scr_dir = tempfile.mkdtemp(prefix="auto_ginn_nat_", dir=settings.resolve_scratch_root())
    env = settings.build_env(scratch_subdir=scr_dir)
    try:
        with open(os.path.join(work_dir, "refine.log"), "w", encoding="utf-8") as lf:
            subprocess.run(cmd, cwd=work_dir, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
    finally:
        shutil.rmtree(scr_dir, ignore_errors=True)

    out_pdb = os.path.join(work_dir, "eval_001.pdb")
    out_mtz = os.path.join(work_dir, "eval_001.mtz")
    r_info = parse_pdb_precise_rfactors(out_pdb)
    r_info["out_pdb"] = out_pdb
    r_info["out_mtz"] = out_mtz if os.path.isfile(out_mtz) else ""
    return r_info


def run_nat_untangle(
    input_pdb: str,
    mtz_path: str,
    output_pdb: str,
    work_dir: str,
    eff_files: list[str] | None = None,
    wev2_script: str | None = None,
    settings: ComputeSettings | None = None,
    stage1_first: bool = True,
    refine_rounds: int = 8,
    macrocycles: int = 6,
    wxc_scale: float | None = None,
    seed: int = 2679941,
    rfree_label: str | None = None,
    workers: int | None = None,
    j_wall: float = 28.0,
    max_dcov: float = 50.0,
    max_candidates: int = 185,
    max_seg_len: int = 0,
    skip_cutoff: float = 3.05,
    alpha_eff: float = 0.15,
    cdl: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    Execute the multi-round blind pinch-hinge & disulfide super-domain untangling loop
    guided by the Common-Scale Nat Objective (`dS_geom + dS_EC + dS_R`).
    """
    cfg = settings or ComputeSettings.load()
    n_workers = max(1, int(workers or cfg.max_workers))
    os.makedirs(work_dir, exist_ok=True)
    cur_pdb = os.path.join(work_dir, "nat_untangle_cur.pdb")
    shutil.copy2(input_pdb, cur_pdb)

    stage1_moves = 0
    if stage1_first:
        m0 = StructureModel.from_pdb(cur_pdb)
        ev0 = EnergyEvaluator(m0, skip_link_cutoff=skip_cutoff)
        opt0 = AutoGinnOptimizer(m0, ev0, verbose=not quiet)
        opt0.run(max_sweeps=8, optimize_waters=True)
        stage1_moves = len(opt0.moves_log)
        m0.write_pdb(cur_pdb)

    ref_hist: list[dict[str, Any]] = []
    cached_nats: dict[str, float] = {}

    for rnd in range(1, int(refine_rounds) + 1):
        t0 = time.time()
        rdir = os.path.join(work_dir, f"nat_round_{rnd}")
        os.makedirs(rdir, exist_ok=True)

        all_cands, base_mdl, base_ev = enumerate_pinch_and_superdomain_candidates(
            cur_pdb,
            j_wall=j_wall,
            max_dcov=max_dcov,
            skip_cutoff=skip_cutoff,
            max_candidates=max_candidates,
            max_seg_len=max_seg_len,
        )
        if not all_cands:
            break

        cands = [
            c
            for c in all_cands
            if c["kind"] in ("ss", "sc", "sc_cg", "co", "nh")
            or c["name"] not in cached_nats
            or cached_nats[c["name"]] >= -4.0
        ]
        if not cands:
            break

        if not quiet:
            print(
                f"[auto_ginn nats r={rnd}] Refining & scoring {len(cands)}/{len(all_cands)} candidates "
                f"({macrocycles}-mc + FOFCWT EC + geometry) across {n_workers} workers...",
                flush=True,
            )

        tasks: list[tuple[str, str, str, dict[str, Any] | None]] = [
            ("000_baseline", "Baseline (no swap)", cur_pdb, None)
        ]
        for idx, c in enumerate(cands, 1):
            cin = os.path.join(rdir, f"cand_{idx:03d}_{c['name']}_in.pdb")
            c["model"].write_pdb(cin)
            tasks.append((f"{idx:03d}_{c['name']}", c["desc"], cin, c))

        ref_results: dict[str, tuple[dict[str, Any], str, dict[str, Any] | None]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            fmap = {
                pool.submit(
                    _refine_candidate_for_nats,
                    os.path.join(rdir, f"eval_{tag}"),
                    cin,
                    mtz_path,
                    eff_files,
                    macrocycles,
                    wxc_scale,
                    seed,
                    rfree_label,
                    cfg,
                ): (tag, desc, c_obj)
                for tag, desc, cin, c_obj in tasks
            }
            for fut in concurrent.futures.as_completed(fmap):
                tag, desc, c_obj = fmap[fut]
                try:
                    ref_results[tag] = (fut.result(), desc, c_obj)
                except Exception as exc:
                    if not quiet:
                        print(f"  [WARN] Refinement {tag} failed: {exc}", flush=True)

        if "000_baseline" not in ref_results:
            raise RuntimeError("Baseline refinement failed in run_nat_untangle")

        sorted_tags = sorted(ref_results.keys())
        out_pdbs = [ref_results[t][0]["out_pdb"] for t in sorted_tags]
        out_mtzs = [ref_results[t][0]["out_mtz"] for t in sorted_tags if ref_results[t][0]["out_mtz"]]

        smap = score_pdbs_geometry_batch(
            out_pdbs,
            work_dir=os.path.join(rdir, "geom_scores"),
            settings=cfg,
            wev2_script=wev2_script,
            workers=n_workers,
            cdl=cdl,
            skip_cutoff=skip_cutoff,
        )
        b_r = ref_results["000_baseline"][0]
        ec_map = compute_euler_char_fofc_batch(
            out_mtzs,
            work_dir=os.path.join(rdir, "ec_scores"),
            d_min=float(b_r.get("d_min") or 0.96),
            settings=cfg,
            workers=n_workers,
        )

        b_sc = smap[b_r["out_pdb"]]
        b_ec = ec_map.get(b_r["out_mtz"], {"u_max": 0.0, "s_ec_peak": 0.0, "tail_e": 0.0, "s_ec": 0.0})
        b_we, b_nb = _unpack_geom_dict(b_sc)

        if not quiet:
            print(
                f"[auto_ginn nats r={rnd}] Baseline: geom={b_we:.4f} nb={b_nb:.2f} "
                f"R_prec={b_r['rwork_prec']:.5f}/{b_r['rfree_prec']:.5f} "
                f"FOFC_max={b_ec['u_max']:.2f}sig S_EC={b_ec['s_ec']:.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        improving: list[tuple[float, dict[str, float], str, dict[str, Any], dict[str, Any], dict[str, float], str, dict[str, Any]]] = []
        for tag in sorted_tags:
            if tag == "000_baseline":
                continue
            rinfo, desc, c_obj = ref_results[tag]
            assert c_obj is not None
            sc = smap.get(rinfo["out_pdb"])
            if sc is None or rinfo.get("rfree_prec") is None:
                continue
            ec = ec_map.get(rinfo["out_mtz"], {"u_max": 0.0, "s_ec_peak": 0.0, "tail_e": 0.0, "s_ec": 0.0})
            m = joint_nat_gain(b_r, b_sc, b_ec, rinfo, sc, ec, alpha_eff=alpha_eff)
            cached_nats[c_obj["name"]] = m["tot_nats"]

            if is_candidate_acceptable(b_sc, sc, m):
                improving.append((m["tot_nats"], m, tag, rinfo, sc, ec, desc, c_obj))

        if not improving:
            if not quiet:
                print(f"[auto_ginn nats r={rnd}] Converged cleanly (no further nat-improving moves).", flush=True)
            break

        improving.sort(reverse=True, key=lambda x: x[0])
        non_conf = []
        occ_res: set[int] = set()
        for item in improving:
            c_obj = item[7]
            if not (c_obj["conflict_res"] & occ_res):
                non_conf.append(item)
                occ_res |= c_obj["conflict_res"]

        best_nats, _, best_tag, best_rinfo, best_sc, _, _, best_cobj = non_conf[0]
        accepted_objs = [best_cobj]
        accepted_tags = [best_tag]
        cur_best_r = best_rinfo
        cur_best_sc = best_sc
        cur_best_nats = best_nats

        # Greedily test combining up to 4 disjoint improving moves
        for _, _, tag_k, _, _, _, _, cobj_k in non_conf[1:5]:
            trial_objs = accepted_objs + [cobj_k]
            comb_mdl = StructureModel.from_pdb(cur_pdb)
            for co in trial_objs:
                apply_candidate_spec(comb_mdl, co["spec"])
            ev_comb = EnergyEvaluator(comb_mdl, skip_link_cutoff=skip_cutoff, reuse_from=base_ev)
            if ev_comb.count_skip_link_vetoes() > 0:
                continue
            if comb_mdl.water_residues:
                AutoGinnOptimizer(comb_mdl, ev_comb, verbose=False).optimize_waters()
            cname = f"comb_{len(trial_objs)}_{cobj_k['name']}"
            cin = os.path.join(rdir, f"{cname}_in.pdb")
            comb_mdl.write_pdb(cin)
            cr = _refine_candidate_for_nats(
                os.path.join(rdir, f"eval_{cname}"),
                cin,
                mtz_path,
                eff_files,
                macrocycles,
                wxc_scale,
                seed,
                rfree_label,
                cfg,
            )
            csc = score_pdbs_geometry_batch(
                [cr["out_pdb"]],
                work_dir=os.path.join(rdir, f"sc_{cname}"),
                settings=cfg,
                wev2_script=wev2_script,
                workers=1,
                cdl=cdl,
                skip_cutoff=skip_cutoff,
            )[cr["out_pdb"]]
            cec = compute_euler_char_fofc_batch(
                [cr["out_mtz"]] if cr["out_mtz"] else [],
                work_dir=os.path.join(rdir, f"ec_{cname}"),
                d_min=float(b_r.get("d_min") or 0.96),
                settings=cfg,
                workers=1,
            ).get(cr["out_mtz"], {"u_max": 0.0, "s_ec_peak": 0.0, "tail_e": 0.0, "s_ec": 0.0})

            cm = joint_nat_gain(b_r, b_sc, b_ec, cr, csc, cec, alpha_eff=alpha_eff)
            if is_candidate_acceptable(b_sc, csc, cm) and cm["tot_nats"] > cur_best_nats + 0.30:
                accepted_objs = trial_objs
                accepted_tags.append(tag_k)
                cur_best_r = cr
                cur_best_sc = csc
                cur_best_nats = cm["tot_nats"]

        shutil.copy2(cur_best_r["out_pdb"], cur_pdb)
        m_tmp = StructureModel.from_pdb(cur_pdb)
        if m_tmp.water_residues:
            ev_tmp = EnergyEvaluator(m_tmp, skip_link_cutoff=skip_cutoff)
            AutoGinnOptimizer(m_tmp, ev_tmp, verbose=False).optimize_waters()
            m_tmp.write_pdb(cur_pdb)

        # Invalidate cache for candidates overlapping moved residues or their 3D neighbors
        n_res = len(base_mdl.protein_residues)
        ss_partners_map: dict[int, list[int]] = {}
        for i1, i2 in base_mdl.disulfide_pairs:
            ss_partners_map.setdefault(i1, []).append(i2)
            ss_partners_map.setdefault(i2, []).append(i1)
        nb_adj: dict[int, set[int]] = defaultdict(set)
        for i1, _, i2, _, _, _ in base_ev.prot_nb_pairs:
            nb_adj[i1].add(i2)
            nb_adj[i2].add(i1)
        moved_res = {r_idx for co in accepted_objs for (r_idx, _) in co["touched"]}
        invalid_res: set[int] = set()
        for r in moved_res:
            for d in range(-3, 4):
                if 0 <= r + d < n_res:
                    invalid_res.add(r + d)
            invalid_res.update(ss_partners_map.get(r, ()))
            invalid_res.update(nb_adj.get(r, ()))
        for c in all_cands:
            if c["conflict_res"] & invalid_res:
                cached_nats.pop(c["name"], None)

        c_we, _ = _unpack_geom_dict(cur_best_sc)
        if not quiet:
            print(
                f"[auto_ginn nats r={rnd}] ACCEPTED {accepted_tags}: "
                f"dNats={cur_best_nats:+.2f}, geom {b_we:.3f} -> {c_we:.3f}, "
                f"Rfree_prec {b_r['rfree_prec']:.5f} -> {cur_best_r['rfree_prec']:.5f}",
                flush=True,
            )
        ref_hist.append({
            "round": rnd,
            "accepted": accepted_tags,
            "d_nats": round(cur_best_nats, 4),
            "base_geom": round(b_we, 4),
            "new_geom": round(c_we, 4),
            "base_rfree_prec": round(float(b_r["rfree_prec"]), 6),
            "new_rfree_prec": round(float(cur_best_r["rfree_prec"]), 6),
            "new_rfree_hdr": cur_best_r["rfree"],
        })

    os.makedirs(os.path.dirname(os.path.abspath(output_pdb)), exist_ok=True)
    shutil.copy2(cur_pdb, output_pdb)
    return {
        "input_pdb": input_pdb,
        "output_pdb": output_pdb,
        "stage1_moves": stage1_moves,
        "refine_history": ref_hist,
    }
