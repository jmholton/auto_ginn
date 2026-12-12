"""
ringer.py — Multi-Conformer Electron-Density Ringer Scan & Canonical Rotamer Search.

Generalizes the Ringer dihedral electron-density sampling method (Lang, Ng, Fraser, Corn,
Echols, Sales, Holton & Alber, Protein Sci. 2010) to arbitrary multi-conformer crystal
structures across all chains, residue numbers, and space groups:
  1. Loads `2mFo-DFc` (`2FOFCWT`/`FWT`) and `mFo-DFc` (`FOFCWT`/`DELFWT`) maps from any
     Phenix/Refmac MTZ via `gemmi`.
  2. Performs 5-deg `chi1` profiles from every conformer's own `[N, CA, C, CB]` stem.
  3. Searches canonical multi-`chi` staggered rotamers (preserving exact covalent bond
     lengths, riding-H geometry, and rotated `ANISOU` tensors `U' = R U R^T`) to capture
     positive `mFo-DFc` peaks (such as omitted dummy-water sites) or rescue rotamer outliers.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .pdb_io import (
    CHI_LIBRARY,
    WATER_RESNAMES,
    apply_chi_angles_to_conformer,
    detect_disulfide_reskeys,
    mat3_vec,
    parse_pdb_conformer_blocks,
    rotation_matrix_3d,
    write_pdb_with_updates,
)
from .symmetry import dihedral_deg, dist3, v_add, v_sub, wrap_deg_180


def load_sigma_maps_from_mtz(mtz_path: str, sample_rate: float = 4.0):
    """Load sigma-normalized `(2mFo-DFc, mFo-DFc)` `gemmi.FloatGrid` maps from an MTZ file."""
    import gemmi  # type: ignore

    mtz = gemmi.read_mtz_file(mtz_path)
    labels = set(mtz.column_labels())
    if "2FOFCWT" in labels and "PH2FOFCWT" in labels:
        f2, p2 = "2FOFCWT", "PH2FOFCWT"
    elif "FWT" in labels and "PHWT" in labels:
        f2, p2 = "FWT", "PHWT"
    else:
        raise RuntimeError(f"Could not find 2mFo-DFc columns in {mtz_path}: {sorted(labels)}")

    if "FOFCWT" in labels and "PHFOFCWT" in labels:
        f1, p1 = "FOFCWT", "PHFOFCWT"
    elif "DELFWT" in labels and "PHDELWT" in labels:
        f1, p1 = "DELFWT", "PHDELWT"
    else:
        raise RuntimeError(f"Could not find mFo-DFc columns in {mtz_path}: {sorted(labels)}")

    g_2fo = mtz.transform_f_phi_to_map(f2, p2, sample_rate=sample_rate)
    g_2fo.normalize()
    g_fo = mtz.transform_f_phi_to_map(f1, p1, sample_rate=sample_rate)
    g_fo.normalize()
    return g_2fo, g_fo


def ringer_chi1_scan(conf_entries: list[dict[str, Any]], resname: str, g_2fo, g_fo, step_deg: int = 5) -> dict[str, Any] | None:
    """Sample `2mFo-DFc` and `mFo-DFc` (in sigma) around the `CA -> CB` `chi1` circle."""
    import gemmi  # type: ignore

    if resname not in CHI_LIBRARY:
        return None
    a0, a1, a2, a3, _, _ = CHI_LIBRARY[resname][0]
    heavy = {e["name"]: e["xyz"] for e in conf_entries if e["el"] not in ("H", "D")}
    if not all(k in heavy for k in (a0, a1, a2, a3)):
        return None

    cur_chi1 = dihedral_deg(heavy[a0], heavy[a1], heavy[a2], heavy[a3])
    p_ca, p_cb, p_cg0 = heavy[a1], heavy[a2], heavy[a3]
    axis = v_sub(p_cb, p_ca)

    angs = list(range(-180, 180, step_deg))
    prof_2fo: list[float] = []
    prof_fo: list[float] = []
    for ang in angs:
        R = rotation_matrix_3d(axis, wrap_deg_180(float(ang) - cur_chi1))
        pt = v_add(p_ca, mat3_vec(R, v_sub(p_cg0, p_ca)))
        pos = gemmi.Position(pt[0], pt[1], pt[2])
        prof_2fo.append(float(g_2fo.interpolate_value(pos)))
        prof_fo.append(float(g_fo.interpolate_value(pos)))

    peaks_2fo = []
    peaks_fo = []
    n = len(angs)
    for idx in range(n):
        v = prof_2fo[idx]
        if v >= prof_2fo[(idx - 1) % n] and v > prof_2fo[(idx + 1) % n] and v > 0.30:
            peaks_2fo.append((round(v, 2), angs[idx]))
        vf = prof_fo[idx]
        if vf >= prof_fo[(idx - 1) % n] and vf > prof_fo[(idx + 1) % n] and vf > 1.80:
            peaks_fo.append((round(vf, 2), angs[idx]))
    peaks_2fo.sort(reverse=True)
    peaks_fo.sort(reverse=True)

    cur_pos = gemmi.Position(p_cg0[0], p_cg0[1], p_cg0[2])
    return {
        "cur_chi1": round(cur_chi1, 1),
        "cur_2fo": round(float(g_2fo.interpolate_value(cur_pos)), 2),
        "cur_fo": round(float(g_fo.interpolate_value(cur_pos)), 2),
        "peaks_2fo": peaks_2fo[:4],
        "peaks_fo": peaks_fo[:4],
    }


def scan_pdb_rotamer_candidates(
    pdb_path: str,
    mtz_path: str,
    target_peaks_xyz: list[tuple[str, tuple[float, float, float]]] | None = None,
    min_2fo_sigma: float = 0.45,
    min_fofc_sigma: float = 1.50,
    top_per_conformer: int = 3,
) -> list[dict[str, Any]]:
    """
    Scan all rotameric multi-conformer residues in `pdb_path` against `(2mFo-DFc, mFo-DFc)`
    from `mtz_path` (excluding disulfide-bonded cysteines automatically), returning ranked
    canonical rotamer placements with density support and optional target-peak hit distances.
    """
    import gemmi  # type: ignore

    target_peaks_xyz = target_peaks_xyz or []
    g_2fo, g_fo = load_sigma_maps_from_mtz(mtz_path)
    entries = parse_pdb_conformer_blocks(pdb_path)
    ss_keys = detect_disulfide_reskeys(entries)

    by_conf: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        if e["kind"] == "atom" and e["resname"] not in WATER_RESNAMES and e["resname"] != "NH2":
            by_conf[(e["chain"], e["resseq"], e["icode"], e["alt"].strip())].append(e)

    proposals: list[dict[str, Any]] = []
    for (ch, rsq, icd, alt), clist in sorted(by_conf.items()):
        if (ch, rsq, icd) in ss_keys:
            continue
        rnm = clist[0]["resname"]
        if rnm not in CHI_LIBRARY:
            continue
        cdefs = CHI_LIBRARY[rnm]
        mov_heavy = set(cdefs[0][4])
        heavy = {e["name"]: e for e in clist if e["el"] not in ("H", "D")}
        if not all(k in heavy for k in ("N", "CA", "C", "CB")) or not mov_heavy.issubset(heavy.keys()):
            continue

        cur_chis = [dihedral_deg(heavy[a0]["xyz"], heavy[a1]["xyz"], heavy[a2]["xyz"], heavy[a3]["xyz"]) for a0, a1, a2, a3, _, _ in cdefs]
        cur_2fo = sum(float(g_2fo.interpolate_value(gemmi.Position(*heavy[nm]["xyz"]))) for nm in mov_heavy) / len(mov_heavy)

        grids = [()]
        for _, _, _, _, _, ang_tup in cdefs:
            grids = [g + (a,) for g in grids for a in ang_tup]

        conf_hits = []
        for cand_chis in grids:
            if max(abs(wrap_deg_180(a - b)) for a, b in zip(cand_chis, cur_chis)) < 22.0:
                continue
            upd = apply_chi_angles_to_conformer(clist, rnm, cand_chis)
            s_2fo = 0.0
            max_fo = -99.0
            best_pk = None
            best_pk_d = 99.0
            for nm in mov_heavy:
                pt = upd[id(heavy[nm])][0]
                pos = gemmi.Position(pt[0], pt[1], pt[2])
                s_2fo += float(g_2fo.interpolate_value(pos))
                v_fo = float(g_fo.interpolate_value(pos))
                if v_fo > max_fo:
                    max_fo = v_fo
                for pk_lbl, pk_xyz in target_peaks_xyz:
                    dp = dist3(pt, pk_xyz)
                    if dp < best_pk_d:
                        best_pk_d = dp
                        best_pk = pk_lbl

            mean_2fo = s_2fo / len(mov_heavy)
            d_gain = (mean_2fo - cur_2fo) + 0.35 * max(0.0, max_fo)
            if best_pk_d <= 0.90:
                d_gain += 2.5 * (1.0 - best_pk_d)
            if mean_2fo >= min_2fo_sigma or max_fo >= min_fofc_sigma or best_pk_d <= 0.85:
                conf_hits.append((
                    d_gain,
                    {
                        "chain": ch,
                        "resseq": rsq,
                        "icode": icd,
                        "alt": alt,
                        "resname": rnm,
                        "orig_chis": [round(x, 1) for x in cur_chis],
                        "target_chis": [round(float(x), 1) for x in cand_chis],
                        "mean_2fo_sigma": round(mean_2fo, 2),
                        "max_fofc_sigma": round(max_fo, 2),
                        "peak_hit": best_pk if best_pk_d <= 0.90 else None,
                        "peak_dist_A": round(best_pk_d, 3) if best_pk_d <= 0.90 else None,
                        "score": round(d_gain, 3),
                    },
                ))

        conf_hits.sort(key=lambda t: t[0], reverse=True)
        proposals.extend(item for _, item in conf_hits[:top_per_conformer])

    proposals.sort(key=lambda d: d["score"], reverse=True)
    return proposals


def apply_rotamer_proposals_to_pdb(in_pdb: str, proposals: list[dict[str, Any]], out_pdb: str) -> None:
    """Write `out_pdb` with a list of disjoint rotamer proposals applied (`ANISOU` + riding H rotated)."""
    entries = parse_pdb_conformer_blocks(in_pdb)
    by_conf: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        if e["kind"] == "atom" and e["resname"] not in WATER_RESNAMES:
            by_conf[(e["chain"], e["resseq"], e["icode"], e["alt"].strip())].append(e)

    all_updates = {}
    for p in proposals:
        key = (p["chain"], int(p["resseq"]), p.get("icode", " "), p["alt"].strip())
        clist = by_conf.get(key)
        if not clist:
            continue
        all_updates.update(apply_chi_angles_to_conformer(clist, p["resname"], tuple(p["target_chis"])))
    write_pdb_with_updates(entries, all_updates, out_pdb)
