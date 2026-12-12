"""
waters.py — Generalized Disguised-Bouquet Energy Voter, Neighbor-Altloc Tether Verifier,
and Refmac `< 1.0` Groupwise Occupancy Enforcer across ALL Crystallographic Space Groups.

Pure Python 3 stdlib (uses `CrystalSymmetry`, supporting all 230 space groups when `gemmi`
is installed and common macromolecular space groups in bare Python stdlib).

Implements:
  1. Disguised-Bouquet Principle:
     If a macromolecular residue bouquet `r` sums to ~100% occupancy (`sum_M q_{r,M} >= 0.95`)
     and lacks candidate altloc letter `L`, then one of `r`'s existing conformers MUST be `L`
     in disguise, contributing `max(0, min_M e_{w,r}(M))` ("least-offensive" clash penalty if
     every conformer clashes, or `0.0` if at least one open-pocket conformer avoids clashing).
  2. Orphan Baseline (`0.000 kcal/mol`):
     Any real conformer `L` making net favorable H-bond / dispersion contacts (`E_w(L) < e_cut`,
     default `e_cut = -1.0 kcal/mol`) beats an uncontacted orphan automatically, while interior
     or dispersion-only fan dummy `O` atoms (`E* > e_cut`) are cleanly discriminated.
  3. Neighbor-Altloc Tether + Refmac `< 1.0` Groupwise Occupancy Cap:
     Every active water (`occ > 0`) carries an altloc present on a neighboring protein atom
     (or tethered water chain) within `d_repel + margin` and satisfies
     `q_{w,tot} + sum_{M in clashing_not_L} q_{r,M} < 0.995`.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from .pdb_io import WATER_RESNAMES, parse_cryst1_line, renumber_pdb_serials_inplace
from .symmetry import CrystalSymmetry, dist3

PAIR_PARAMS = {
    "O":     (2.44, 2.82, 2.50, 4.35, 1.00),
    "N":     (2.47, 2.85, 2.50, 4.35, 1.00),
    "HPOL":  (1.55, 1.95, 0.60, 3.05, 0.55),
    "C":     (3.05, 3.42, 0.18, 4.35, 1.00),
    "S":     (3.12, 3.50, 0.25, 4.35, 1.00),
    "HAPOL": (2.45, 2.75, 0.04, 3.55, 0.55),
}

REFMAC_CLASH_CUT = {
    "O": 2.38,
    "N": 2.38,
    "C": 2.80,
    "S": 2.85,
    "HPOL": 1.48,
    "HAPOL": 2.02,
}

TETHER_BASE_CUT = {
    "O": 3.04,
    "N": 3.07,
    "C": 3.22,
    "S": 3.32,
    "H": 2.72,
    "D": 2.72,
}


def pair_energy_kcal(d: float, kind: str) -> float:
    sigma, r_min, eps, r_cut, rep_scale = PAIR_PARAMS.get(kind, PAIR_PARAMS["C"])
    if d >= r_cut:
        return 0.0
    if d < sigma:
        ov = sigma - d
        return rep_scale * (14.0 * ov + 340.0 * ov * ov + 140.0 * ov * ov * ov)
    if d <= r_min:
        t = (d - sigma) / (r_min - sigma)
        return -eps * math.sin(0.5 * math.pi * t) ** 2
    u = r_min / d
    lj = eps * ((u ** 12) - 2.0 * (u ** 6))
    taper = 1.0 - ((d - r_min) / (r_cut - r_min)) ** 2
    return lj * max(0.0, taper)


def water_water_energy_kcal(d: float) -> float:
    if d >= 4.10:
        return 0.0
    sigma, r_min, eps = 2.38, 2.78, 2.00
    if d < sigma:
        ov = sigma - d
        return 14.0 * ov + 340.0 * ov * ov + 140.0 * ov * ov * ov
    if d <= r_min:
        t = (d - sigma) / (r_min - sigma)
        return -eps * math.sin(0.5 * math.pi * t) ** 2
    u = r_min / d
    lj = eps * ((u ** 12) - 2.0 * (u ** 6))
    taper = 1.0 - ((d - r_min) / (4.10 - r_min)) ** 2
    return lj * max(0.0, taper)


def parse_pdb_for_waters(pdb_path: str) -> dict[str, Any]:
    """Parse any crystallographic PDB (any space group & unit cell) into solute + water blocks."""
    cell_params = None
    sg_name = "P 1"
    prot: list[dict[str, Any]] = []
    wats: list[dict[str, Any]] = []
    wat_blocks: list[list[str]] = []
    non_wat_lines: list[str] = []
    seen_wat = False

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("CRYST1"):
            c_info = parse_cryst1_line(line)
            if c_info is not None:
                cell_params, sg_name = c_info
            non_wat_lines.append(line if line.endswith("\n") else line + "\n")
        elif line.startswith(("ATOM  ", "HETATM")):
            ln = line.ljust(80)
            resname = ln[17:20].strip()
            name = ln[12:16].strip()
            alt = ln[16]
            chain = ln[21]
            resseq = int(ln[22:26])
            icode = ln[26]
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            occ = float(ln[54:60])
            bfac = float(ln[60:66])
            el = ln[76:78].strip() or (name[0] if not name[0].isdigit() else name[1])

            if resname in WATER_RESNAMES:
                seen_wat = True
                if el not in ("H", "D"):
                    blk = [line if line.endswith("\n") else line + "\n"]
                    if i + 1 < n and lines[i + 1].startswith("ANISOU") and lines[i + 1][17:20].strip() in WATER_RESNAMES:
                        blk.append(lines[i + 1] if lines[i + 1].endswith("\n") else lines[i + 1] + "\n")
                        i += 1
                    wats.append({
                        "w_raw_idx": len(wat_blocks),
                        "name": name,
                        "alt": alt,
                        "resname": resname,
                        "chain": chain,
                        "resseq": resseq,
                        "icode": icode,
                        "xyz": xyz,
                        "occ": occ,
                        "b": bfac,
                        "el": el,
                    })
                    wat_blocks.append(blk)
                else:
                    if i + 1 < n and lines[i + 1].startswith("ANISOU"):
                        i += 1
            else:
                non_wat_lines.append(line if line.endswith("\n") else line + "\n")
                prot.append({
                    "name": name,
                    "alt": alt,
                    "resname": resname,
                    "chain": chain,
                    "resseq": resseq,
                    "icode": icode,
                    "xyz": xyz,
                    "occ": occ,
                    "b": bfac,
                    "el": el,
                })
        elif line.startswith("ANISOU"):
            if line[17:20].strip() not in WATER_RESNAMES:
                non_wat_lines.append(line if line.endswith("\n") else line + "\n")
        elif line.startswith("END"):
            pass
        elif line.startswith("TER") and seen_wat:
            pass
        else:
            non_wat_lines.append(line if line.endswith("\n") else line + "\n")
        i += 1

    by_res: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for pa in prot:
        if pa["el"] not in ("H", "D") and pa["occ"] > 0.0:
            by_res[(pa["chain"], pa["resseq"], pa["icode"])].append(pa)
    for pa in prot:
        if pa["el"] in ("H", "D"):
            best_d, best_el = 99.0, "C"
            for ha in by_res[(pa["chain"], pa["resseq"], pa["icode"])]:
                if ha["alt"] in (" ", pa["alt"]) or pa["alt"] == " ":
                    d = dist3(pa["xyz"], ha["xyz"])
                    if d < best_d:
                        best_d, best_el = d, ha["el"]
            pa["kind"] = "HPOL" if (best_d < 1.35 and best_el in ("N", "O", "S")) else "HAPOL"
        else:
            pa["kind"] = pa["el"] if pa["el"] in PAIR_PARAMS else "C"

    sym = CrystalSymmetry(cell_params, sg_name)
    return {
        "sym": sym,
        "prot": prot,
        "wats": wats,
        "wat_blocks": wat_blocks,
        "non_wat_lines": non_wat_lines,
    }


def _compute_residue_bouquets(prot: list[dict[str, Any]]) -> tuple[dict[Any, dict[str, float]], set[str]]:
    by_res_atom: dict[tuple[str, int, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    alphabet: set[str] = set()
    for pa in prot:
        if pa["el"] in ("H", "D") or pa["occ"] <= 0.0:
            continue
        alt = pa["alt"].strip()
        if alt:
            alphabet.add(alt)
        rkey = (pa["chain"], pa["resseq"], pa["icode"])
        by_res_atom[rkey][pa["name"]][alt] = pa["occ"]

    res_occ: dict[tuple[str, int, str], dict[str, float]] = {}
    for rkey, amap in by_res_atom.items():
        ref_nm = "CA" if "CA" in amap else next(iter(amap.keys()))
        res_occ[rkey] = dict(amap[ref_nm])
    return res_occ, alphabet


def remediate_pdb_waters_bouquet(
    in_pdb: str,
    out_pdb: str,
    drop_repulsive: bool = True,
    apply_refmac_cap: bool = True,
    e_cut: float = -1.0,
    tether_margin: float = 0.50,
) -> dict[str, Any]:
    """
    Assign water conformer `altloc` letters (and Refmac-safe occupancies) via the
    Disguised-Bouquet Energy Voter across any crystallographic space group.
    """
    parsed = parse_pdb_for_waters(in_pdb)
    sym: CrystalSymmetry = parsed["sym"]
    prot = [p for p in parsed["prot"] if p["occ"] > 0.0]
    active_wats = [w for w in parsed["wats"] if w["occ"] > 0.0]
    wat_blocks = parsed["wat_blocks"]
    res_occ, alphabet_set = _compute_residue_bouquets(prot)
    cand_letters = sorted(alphabet_set) if alphabet_set else [""]

    prot_by_res: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for pa in prot:
        prot_by_res[(pa["chain"], pa["resseq"], pa["icode"])].append(pa)

    decisions: list[dict[str, Any]] = []
    kept_records: list[tuple[int, str, float, float]] = []
    n_dropped = 0

    for w in active_wats:
        wxyz = w["xyz"]
        q_orig = w["occ"]

        near_res: dict[tuple[str, int, str], dict[str, float]] = {}
        clash_alts_by_res: dict[tuple[str, int, str], set[str]] = defaultdict(set)
        tether_letters: set[str] = set()

        for rkey, alist in prot_by_res.items():
            d0, _ = sym.min_sym_dist(wxyz, alist[0]["xyz"], allow_same_asu=True)
            if d0 > 15.0:
                continue

            alt_e: dict[str, float] = defaultdict(float)
            touched = False
            for pa in alist:
                d, _ = sym.min_sym_dist(wxyz, pa["xyz"], allow_same_asu=True)
                if d >= 4.50:
                    continue
                touched = True
                p_alt = pa["alt"].strip()
                en = pair_energy_kcal(d, pa["kind"])
                if p_alt == "":
                    for L in cand_letters:
                        alt_e[L] += en
                else:
                    alt_e[p_alt] += en

                tcut = TETHER_BASE_CUT.get(pa["el"], 3.20) + tether_margin
                if d <= tcut and p_alt:
                    tether_letters.add(p_alt)

                rcut = REFMAC_CLASH_CUT.get(pa["kind"], 2.80)
                if d < rcut:
                    if p_alt == "":
                        clash_alts_by_res[rkey].update(res_occ[rkey].keys())
                    else:
                        clash_alts_by_res[rkey].add(p_alt)

            if touched:
                for m_alt in res_occ[rkey]:
                    if m_alt != "":
                        alt_e.setdefault(m_alt, 0.0)
                near_res[rkey] = dict(alt_e)

        if cand_letters == [""]:
            e_blank = sum(amap.get("", 0.0) for amap in near_res.values())
            if drop_repulsive and e_blank > e_cut:
                n_dropped += 1
                decisions.append({"resseq": w["resseq"], "status": "dropped", "best_E": round(e_blank, 3)})
                continue
            kept_records.append((w["w_raw_idx"], " ", min(1.0, q_orig), e_blank))
            decisions.append({"resseq": w["resseq"], "status": "kept", "alt": " ", "occ": q_orig, "best_E": round(e_blank, 3)})
            continue

        letter_scores: list[tuple[float, str, float]] = []
        elig_pool = sorted(tether_letters) if tether_letters else list(cand_letters)

        must_intersect: set[str] | None = None
        for rkey, amap in near_res.items():
            q_sum = sum(res_occ[rkey].values())
            if q_sum >= 0.95 and amap:
                min_e = min(amap.values())
                if min_e > 0.0 and not drop_repulsive:
                    explicit_alts = {a for a in res_occ[rkey] if a}
                    if explicit_alts:
                        must_intersect = explicit_alts if must_intersect is None else (must_intersect & explicit_alts)
        if must_intersect:
            inter = [L for L in elig_pool if L in must_intersect]
            if inter:
                elig_pool = inter

        for L in elig_pool:
            e_tot = 0.0
            for rkey, amap in near_res.items():
                if L in res_occ[rkey]:
                    e_tot += amap.get(L, 0.0)
                else:
                    q_sum = sum(res_occ[rkey].values())
                    if q_sum >= 0.95 and amap:
                        e_tot += max(0.0, min(amap.values()))

            q_max = 1.00
            for rkey, c_alts in clash_alts_by_res.items():
                if L in c_alts:
                    if "" in c_alts:
                        q_max = 0.0
                    continue
                q_clash = sum(res_occ[rkey].get(m_alt, 0.0) for m_alt in c_alts)
                q_max = min(q_max, round(0.99 - q_clash, 2))
            letter_scores.append((e_tot, L, q_max))

        viable = [it for it in letter_scores if it[2] >= 0.01] if apply_refmac_cap else letter_scores
        if not viable:
            if drop_repulsive:
                n_dropped += 1
                decisions.append({"resseq": w["resseq"], "status": "dropped_refmac_cap", "best_E": round(min(x[0] for x in letter_scores), 3) if letter_scores else 0.0})
                continue
            viable = letter_scores

        orig_L = w["alt"].strip()
        viable.sort(key=lambda t: (t[0] - (1e-4 if t[1] == orig_L else 0.0), t[1]))
        best_e, best_L, best_qcap = viable[0]

        if drop_repulsive and best_e > e_cut:
            n_dropped += 1
            decisions.append({"resseq": w["resseq"], "status": "dropped_energy", "alt": best_L, "best_E": round(best_e, 3)})
            continue

        q_fin = round(min(q_orig, best_qcap), 2) if apply_refmac_cap else q_orig
        if q_fin <= 0.0:
            n_dropped += 1
            continue
        kept_records.append((w["w_raw_idx"], best_L, q_fin, best_e))
        decisions.append({"resseq": w["resseq"], "status": "kept", "alt": best_L, "occ": q_fin, "best_E": round(best_e, 3)})

    final_kept: list[tuple[int, str, float, float]] = []
    raw_xyz = {w["w_raw_idx"]: w["xyz"] for w in parsed["wats"]}
    for rec in kept_records:
        w_id, alt_L, q_w, e_w = rec
        p1 = raw_xyz[w_id]
        conflict = False
        for w2_id, alt_2, q_2, _ in final_kept:
            d_ww, _ = sym.min_sym_dist(p1, raw_xyz[w2_id], allow_same_asu=True)
            if d_ww < 2.38:
                if alt_L == alt_2 or alt_L == " " or alt_2 == " ":
                    conflict = True
                    break
                if apply_refmac_cap and (q_w + q_2 >= 0.995):
                    q_w = round(max(0.0, 0.99 - q_2), 2)
        if not conflict and q_w >= 0.01:
            final_kept.append((w_id, alt_L, q_w, e_w))
        else:
            n_dropped += 1

    out_lines = list(parsed["non_wat_lines"])
    if out_lines and not out_lines[-1].startswith("TER"):
        out_lines.append("TER\n")
    for w_id, alt_L, q_w, _ in final_kept:
        alt_ch = alt_L[0] if alt_L else " "
        blk = wat_blocks[w_id]
        aln = blk[0].rstrip("\r\n").ljust(80)
        out_lines.append(f"{aln[:16]}{alt_ch}{aln[17:54]}{q_w:6.2f}{aln[60:]}\n")
        if len(blk) > 1:
            uln = blk[1].rstrip("\r\n").ljust(80)
            out_lines.append(f"{uln[:16]}{alt_ch}{uln[17:]}\n")
    out_lines.append("END\n")

    with open(out_pdb, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(out_lines)
    renumber_pdb_serials_inplace(out_pdb)

    return {
        "n_input_active": len(active_wats),
        "n_kept": len(final_kept),
        "n_repulsive_dropped": n_dropped,
        "e_cut": e_cut,
        "decisions": decisions,
    }


def verify_water_tether_and_occ(pdb_path: str, margin: float = 0.50, allow_blank_single_conf: bool = True) -> dict[str, Any]:
    """
    Audit a crystallographic PDB for:
      1. Neighbor-altloc tether compliance (BFS from solute heavy/H atoms across crystal symmetry),
      2. Refmac `< 0.995` cross-altloc steric occupancy compliance (`q_w + sum_clash q_prot < 0.995`).
    """
    parsed = parse_pdb_for_waters(pdb_path)
    sym: CrystalSymmetry = parsed["sym"]
    prot = [p for p in parsed["prot"] if p["occ"] > 0.0]
    wats = [w for w in parsed["wats"] if w["occ"] > 0.0]
    res_occ, alphabet = _compute_residue_bouquets(prot)

    if allow_blank_single_conf and not alphabet:
        return {"n_waters": len(wats), "tether_violations": [], "refmac_violations": [], "n_violations": 0}

    direct_ok: set[int] = set()
    prot_by_res: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for pa in prot:
        prot_by_res[(pa["chain"], pa["resseq"], pa["icode"])].append(pa)

    refmac_viols = []
    for wi, w in enumerate(wats):
        walt = w["alt"].strip()
        wxyz = w["xyz"]
        qw = w["occ"]
        for rkey, alist in prot_by_res.items():
            d0, _ = sym.min_sym_dist(wxyz, alist[0]["xyz"], allow_same_asu=True)
            if d0 > 15.0:
                continue
            clash_other_alts: set[str] = set()
            for pa in alist:
                d, _ = sym.min_sym_dist(wxyz, pa["xyz"], allow_same_asu=True)
                palt = pa["alt"].strip()
                tcut = TETHER_BASE_CUT.get(pa["el"], 3.20) + margin
                if d <= tcut and (palt == walt or palt == ""):
                    if walt != "":
                        direct_ok.add(wi)
                rcut = REFMAC_CLASH_CUT.get(pa["kind"], 2.80)
                if d < rcut and palt != walt:
                    if palt == "":
                        clash_other_alts.update(res_occ[rkey].keys())
                    else:
                        clash_other_alts.add(palt)
            if clash_other_alts:
                q_clash = sum(res_occ[rkey].get(a, 0.0) for a in clash_other_alts if a != walt)
                if qw + q_clash >= 0.995:
                    refmac_viols.append({
                        "water": f"{w['chain']}:{w['resname']}{w['resseq']}({walt})",
                        "residue": f"{rkey[0]}:{rkey[1]}",
                        "q_sum": round(qw + q_clash, 3),
                    })

    tether_ok = set(direct_ok)
    queue = list(direct_ok)
    while queue:
        u = queue.pop()
        ua = wats[u]["alt"].strip()
        ux = wats[u]["xyz"]
        for v_i, vw in enumerate(wats):
            if v_i in tether_ok or vw["alt"].strip() != ua or ua == "":
                continue
            d_ww, _ = sym.min_sym_dist(ux, vw["xyz"], allow_same_asu=True)
            if d_ww <= 3.04 + margin:
                tether_ok.add(v_i)
                queue.append(v_i)

    tether_viols = [
        f"{w['chain']}:{w['resname']}{w['resseq']}({w['alt'].strip() or '_'})"
        for wi, w in enumerate(wats)
        if wi not in tether_ok
    ]
    return {
        "n_waters": len(wats),
        "tether_violations": tether_viols,
        "refmac_violations": refmac_viols,
        "n_violations": len(tether_viols) + len(refmac_viols),
    }
