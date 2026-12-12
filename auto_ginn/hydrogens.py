"""
hydrogens.py — General macromolecular riding-hydrogen constellation reconciliation,
histidine ring flip (`P <-> M` with exact `ANISOU` rotation) & tautomer (`HID`/`HIE`/`HIP`)
setup, and C-terminal `NH2` amidation.

Operates on arbitrary chains, arbitrary starting/ending residue numbers, and multi-conformer
`altloc` ensembles in pure Python 3 stdlib.
"""

from __future__ import annotations

from collections import defaultdict
import math
import os
from typing import Any

from .pdb_io import (
    WATER_RESNAMES,
    mat3_vec,
    parse_pdb_conformer_blocks,
    renumber_pdb_serials_inplace,
    rotate_umat,
    rotation_matrix_3d,
)
from .symmetry import dihedral_deg, dist3, v_add, v_cross, v_dot, v_scale, v_sub, v_unit
from .waters import remediate_pdb_waters_bouquet

EXCLUDED_LABILE_H = {
    ("SER", "HG"),
    ("THR", "HG1"),
    ("TYR", "HH"),
    ("CYS", "HG"),
    ("HIS", "HD1"),
    ("HIS", "HE2"),
}

HIS_RING_ATOMS = ("ND1", "CD2", "CE1", "NE2", "HD1", "HD2", "HE1", "HE2")


def _is_h_line(line: str) -> bool:
    an = line[12:16].strip()
    el = line[76:78].strip() if len(line) >= 78 else ""
    if not el:
        el = an[0] if not an[0].isdigit() else an[1]
    return el in ("H", "D")


def _line_xyz(line: str) -> tuple[float, float, float]:
    return (float(line[30:38]), float(line[38:46]), float(line[46:54]))


def _format_h_line(template_line: str, h_name: str, alt: str, xyz: tuple[float, float, float]) -> str:
    hs = h_name.strip()
    afield = hs if len(hs) == 4 else f" {hs:<3s}"
    prefix = template_line[:12] + afield + (alt if alt else " ") + template_line[17:30]
    coords = f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
    occ_b = template_line[54:66]
    return f"{prefix}{coords}{occ_b}           H\n"


def reconcile_riding_hydrogens(
    in_pdb: str,
    out_pdb: str,
    strip_anisou: bool = False,
    strip_labile_h: bool = True,
    nterm_h1: bool = False,
) -> dict[str, int]:
    """
    Verify and complete backbone amide (`H`, `0.860 A`) and N-terminal ammonium (`H1/H2/H3`,
    `0.890 A`) riding hydrogens across all chains and conformers from local covalent geometry.
    """
    with open(in_pdb, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    chain_min_res: dict[str, int] = {}
    for raw in lines:
        if raw.startswith(("ATOM  ", "HETATM")) and raw[17:20].strip() not in WATER_RESNAMES:
            if raw[12:16].strip() == "N":
                ch = raw[21]
                rsq = int(raw[22:26])
                if ch not in chain_min_res or rsq < chain_min_res[ch]:
                    chain_min_res[ch] = rsq

    kept: list[str] = []
    removed_h = 0
    renamed_h1 = 0
    for raw in lines:
        if strip_anisou and raw.startswith("ANISOU"):
            continue
        if raw.startswith(("ATOM  ", "HETATM")):
            resn = raw[17:20].strip()
            if resn not in WATER_RESNAMES and _is_h_line(raw):
                an = raw[12:16].strip()
                ch = raw[21]
                rsq = int(raw[22:26])
                if strip_labile_h and (resn, an) in EXCLUDED_LABILE_H:
                    removed_h += 1
                    continue
                if nterm_h1 and rsq == chain_min_res.get(ch) and an == "H":
                    raw = raw[:12] + " H1 " + raw[16:]
                    renamed_h1 += 1
        elif not strip_anisou and raw.startswith("ANISOU"):
            resn = raw[17:20].strip()
            an = raw[12:16].strip()
            ch = raw[21]
            rsq = int(raw[22:26])
            if strip_labile_h and (resn, an) in EXCLUDED_LABILE_H:
                continue
            if nterm_h1 and rsq == chain_min_res.get(ch) and an == "H":
                raw = raw[:12] + " H1 " + raw[16:]
        kept.append(raw)

    atom_map: dict[tuple[str, int, str, str], str] = {}
    res_alts_n: dict[tuple[str, int], list[str]] = defaultdict(list)
    res_info: dict[tuple[str, int], str] = {}
    last_line_idx: dict[tuple[str, int], int] = {}

    for idx, ln in enumerate(kept):
        if not ln.startswith(("ATOM  ", "HETATM")):
            continue
        resn = ln[17:20].strip()
        if resn in WATER_RESNAMES:
            continue
        ch = ln[21]
        r = int(ln[22:26])
        alt = ln[16]
        an = ln[12:16].strip()
        atom_map[(ch, r, alt, an)] = ln
        res_info[(ch, r)] = resn
        last_line_idx[(ch, r)] = idx
        if an == "N" and alt not in res_alts_n[(ch, r)]:
            res_alts_n[(ch, r)].append(alt)

    for key, idx in list(last_line_idx.items()):
        if idx + 1 < len(kept) and kept[idx + 1].startswith("ANISOU"):
            last_line_idx[key] = idx + 1

    def get_atom(ch: str, r: int, alt: str, an: str) -> str | None:
        if (ch, r, alt, an) in atom_map:
            return atom_map[(ch, r, alt, an)]
        if alt != " " and (ch, r, " ", an) in atom_map:
            return atom_map[(ch, r, " ", an)]
        for a2 in res_alts_n.get((ch, r), []) + [" "]:
            if (ch, r, a2, an) in atom_map:
                return atom_map[(ch, r, a2, an)]
        return None

    insertions: dict[int, list[str]] = defaultdict(list)
    added_h = 0

    for (ch, r), resn in sorted(res_info.items()):
        if resn == "NH2":
            continue
        n_alts = res_alts_n.get((ch, r), [])
        if not n_alts:
            continue

        c_prev_any = get_atom(ch, r - 1, n_alts[0], "C")
        is_nterm = (r == chain_min_res.get(ch)) or (
            c_prev_any is None or dist3(_line_xyz(c_prev_any), _line_xyz(atom_map[(ch, r, n_alts[0], "N")])) > 2.50
        )

        if is_nterm:
            target_h1 = "H1" if nterm_h1 else "H"
            req_names = (target_h1, "H2", "H3")
            for alt in n_alts:
                n_line = atom_map[(ch, r, alt, "N")]
                ca_line = get_atom(ch, r, alt, "CA")
                if ca_line is None:
                    continue
                p_n, p_ca = _line_xyz(n_line), _line_xyz(ca_line)
                u_axis = v_unit(v_sub(p_n, p_ca))
                present = {}
                for hn in ("H", "H1", "H2", "H3"):
                    hl = atom_map.get((ch, r, alt, hn)) or (atom_map.get((ch, r, " ", hn)) if alt != " " else None)
                    if hl is not None:
                        canon = target_h1 if hn in ("H", "H1") else hn
                        present[canon] = _line_xyz(hl)
                missing = [hn for hn in req_names if hn not in present]
                if not missing:
                    continue

                ref = (0.0, 0.0, 1.0) if abs(u_axis[2]) < 0.8 else (1.0, 0.0, 0.0)
                e1 = v_unit(v_cross(u_axis, ref))
                e2 = v_cross(u_axis, e1)
                d_nh = 0.890
                cos_t, sin_t = 1.0 / 3.0, math.sqrt(8.0 / 9.0)

                if len(present) == 2:
                    vsum = (0.0, 0.0, 0.0)
                    for ph in present.values():
                        vsum = v_add(vsum, v_unit(v_sub(ph, p_n)))
                    u3 = v_unit(v_sub(u_axis, vsum))
                    insertions[last_line_idx[(ch, r)]].append(_format_h_line(n_line, missing[0], alt, v_add(p_n, v_scale(u3, d_nh))))
                    added_h += 1
                else:
                    base_phi = 0.0
                    if present:
                        d0 = v_sub(next(iter(present.values())), p_n)
                        base_phi = math.atan2(
                            d0[0] * e2[0] + d0[1] * e2[1] + d0[2] * e2[2],
                            d0[0] * e1[0] + d0[1] * e1[1] + d0[2] * e1[2],
                        )
                    for k_m, hn in enumerate(missing):
                        phi = base_phi + 2.0 * math.pi * (k_m + 1) / 3.0
                        radial = v_add(v_scale(e1, math.cos(phi)), v_scale(e2, math.sin(phi)))
                        uh = v_unit(v_add(v_scale(u_axis, cos_t), v_scale(radial, sin_t)))
                        insertions[last_line_idx[(ch, r)]].append(_format_h_line(n_line, hn, alt, v_add(p_n, v_scale(uh, d_nh))))
                        added_h += 1
        elif resn != "PRO":
            for alt in n_alts:
                if (ch, r, alt, "H") in atom_map or (ch, r, " ", "H") in atom_map:
                    continue
                n_line = atom_map[(ch, r, alt, "N")]
                ca_line = get_atom(ch, r, alt, "CA")
                c_prev = get_atom(ch, r - 1, alt, "C")
                if ca_line is None or c_prev is None:
                    continue
                p_n = _line_xyz(n_line)
                u_nc = v_unit(v_sub(_line_xyz(c_prev), p_n))
                u_nca = v_unit(v_sub(_line_xyz(ca_line), p_n))
                uh = v_scale(v_unit(v_add(u_nc, u_nca)), -1.0)
                insertions[last_line_idx[(ch, r)]].append(_format_h_line(n_line, "H", alt, v_add(p_n, v_scale(uh, 0.860))))
                added_h += 1

    out: list[str] = []
    for idx, ln in enumerate(kept):
        out.append(ln if ln.endswith("\n") else ln + "\n")
        if idx in insertions:
            out.extend(insertions[idx])

    os.makedirs(os.path.dirname(os.path.abspath(out_pdb)), exist_ok=True)
    with open(out_pdb, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(out)
    renumber_pdb_serials_inplace(out_pdb)
    return {"removed_h": removed_h, "renamed_h1": renamed_h1, "added_h": added_h}


def configure_histidines_and_cterm(
    in_pdb: str,
    out_pdb: str,
    his_states: dict[tuple[str, int], str] | None = None,
    force_orientations: dict[tuple[str, int], str] | None = None,
    amidate_chains: set[str] | None = None,
    remediate_waters: bool = False,
    water_e_cut: float = -1.0,
    nh_len: float = 0.860,
) -> dict[str, Any]:
    """
    General histidine & C-terminus protonation tool:
      - `force_orientations`: `{(chain, resseq): "M" | "P"}` where `"M"` forces `chi2 < 0`
        and `"P"` forces `chi2 > 0` by rotating `ND1/CD2/CE1/NE2/HD2/HE1` + `ANISOU` by `180 deg`
        around `CB -> CG`.
      - `his_states`: `{(chain, resseq): "HID" | "HIE" | "HIP" | "NONE"}` placing `HD1` (`0.860 A`)
        and/or `HE2` (`0.860 A`) along the imidazole external bisectors across all conformers.
      - `amidate_chains`: optional set of chain IDs whose C-terminal `OXT` (and `OXT` `ANISOU`) is
        converted into a linked `HETATM ... NH2 <chain> <resseq+1>` amide cap across all altlocs.
    """
    his_states = his_states or {}
    force_orientations = force_orientations or {}
    amidate_chains = amidate_chains or set()

    entries = parse_pdb_conformer_blocks(in_pdb)
    res_groups: dict[tuple[str, int, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    chain_max_res: dict[str, int] = {}

    for idx, e in enumerate(entries):
        if e["kind"] == "atom" and e["resname"] not in WATER_RESNAMES and e["resname"] != "NH2":
            res_groups[(e["chain"], e["resseq"], e["alt"])].append((idx, e))
            if e["chain"] not in chain_max_res or e["resseq"] > chain_max_res[e["chain"]]:
                chain_max_res[e["chain"]] = e["resseq"]

    flipped_alts: list[tuple[str, int, str, float]] = []
    updates: dict[int, tuple[tuple[float, float, float], Any]] = {}
    drop_indices: set[int] = set()
    insert_after_idx: dict[int, list[str]] = defaultdict(list)

    for (ch, rsq, alt), items in sorted(res_groups.items()):
        target_ori = force_orientations.get((ch, rsq), "").upper()
        if not target_ori or items[0][1]["resname"] != "HIS":
            continue
        by_nm = {e["name"]: e for _, e in items}
        if not all(k in by_nm for k in ("CA", "CB", "CG", "ND1")):
            continue
        chi2 = dihedral_deg(by_nm["CA"]["xyz"], by_nm["CB"]["xyz"], by_nm["CG"]["xyz"], by_nm["ND1"]["xyz"])
        need_flip = (target_ori == "M" and chi2 > 0.0) or (target_ori == "P" and chi2 < 0.0)
        if need_flip:
            flipped_alts.append((ch, rsq, alt.strip() or "_", round(chi2, 1)))
            cg = by_nm["CG"]["xyz"]
            R = rotation_matrix_3d(v_sub(cg, by_nm["CB"]["xyz"]), 180.0)
            for _, e in items:
                if e["name"] in HIS_RING_ATOMS:
                    nxyz = v_add(cg, mat3_vec(R, v_sub(e["xyz"], cg)))
                    nu = rotate_umat(e["u_mat"], R) if e["u_mat"] is not None else None
                    updates[id(e)] = (nxyz, nu)

    def _cur_xyz(e: dict[str, Any]) -> tuple[float, float, float]:
        return updates[id(e)][0] if id(e) in updates else e["xyz"]

    for (ch, rsq, alt), items in sorted(res_groups.items()):
        if (ch, rsq) not in his_states or items[0][1]["resname"] != "HIS":
            continue
        st = his_states[(ch, rsq)].upper()
        want_hd1 = st in ("HID", "HIP")
        want_he2 = st in ("HIE", "HIP")
        by_nm = {e["name"]: (idx, e) for idx, e in items}

        for hnm, want in (("HD1", want_hd1), ("HE2", want_he2)):
            if not want and hnm in by_nm:
                drop_indices.add(by_nm[hnm][0])

        _, tmpl_e = by_nm.get("HD2") or by_nm.get("HE1") or by_nm["ND1"]
        last_idx = items[-1][0]
        t_ln = tmpl_e["atom_line"].rstrip("\r\n").ljust(80)

        if want_hd1 and "HD1" not in by_nm:
            nd1, cg, ce1 = _cur_xyz(by_nm["ND1"][1]), _cur_xyz(by_nm["CG"][1]), _cur_xyz(by_nm["CE1"][1])
            bis = v_unit(v_add(v_unit(v_sub(nd1, cg)), v_unit(v_sub(nd1, ce1))))
            hp = v_add(nd1, v_scale(bis, nh_len))
            insert_after_idx[last_idx].append(f"ATOM  {0:5d}  HD1{alt}HIS {ch}{rsq:4d}    {hp[0]:8.3f}{hp[1]:8.3f}{hp[2]:8.3f}{t_ln[54:66]}           H  \n")

        if want_he2 and "HE2" not in by_nm:
            ne2, cd2, ce1 = _cur_xyz(by_nm["NE2"][1]), _cur_xyz(by_nm["CD2"][1]), _cur_xyz(by_nm["CE1"][1])
            bis = v_unit(v_add(v_unit(v_sub(ne2, cd2)), v_unit(v_sub(ne2, ce1))))
            hp = v_add(ne2, v_scale(bis, nh_len))
            insert_after_idx[last_idx].append(f"ATOM  {0:5d}  HE2{alt}HIS {ch}{rsq:4d}    {hp[0]:8.3f}{hp[1]:8.3f}{hp[2]:8.3f}{t_ln[54:66]}           H  \n")

    nh2_by_last_idx: dict[int, list[str]] = defaultdict(list)
    for ch in sorted(amidate_chains):
        if ch not in chain_max_res:
            continue
        ct_rsq = chain_max_res[ch]
        last_ct_idx = max(
            idx for idx, e in enumerate(entries) if e["kind"] == "atom" and e["chain"] == ch and e["resseq"] == ct_rsq
        )
        for (c_i, r_i, alt), items in sorted(res_groups.items()):
            if c_i != ch or r_i != ct_rsq:
                continue
            by_nm = {e["name"]: (idx, e) for idx, e in items}
            if "HXT" in by_nm:
                drop_indices.add(by_nm["HXT"][0])
            if "OXT" not in by_nm:
                continue
            ox_idx, ox_e = by_nm["OXT"]
            drop_indices.add(ox_idx)
            c_xyz, o_xyz, ox_xyz = _cur_xyz(by_nm["C"][1]), _cur_xyz(by_nm["O"][1]), _cur_xyz(ox_e)
            u = v_unit(v_sub(ox_xyz, c_xyz))
            w_raw = v_sub(o_xyz, c_xyz)
            w = v_unit(v_sub(w_raw, v_scale(u, v_dot(w_raw, u))))
            npos = v_add(c_xyz, v_scale(u, 1.330))
            ang = math.radians(60.0)
            h1 = v_add(npos, v_scale(v_add(v_scale(u, math.cos(ang)), v_scale(w, math.sin(ang))), nh_len))
            h2 = v_add(npos, v_scale(v_sub(v_scale(u, math.cos(ang)), v_scale(w, math.sin(ang))), nh_len))
            occ_b = ox_e["atom_line"].rstrip("\r\n").ljust(80)[54:66]
            for nm4, pt, el2 in ((" N  ", npos, " N"), (" HN1", h1, " H"), (" HN2", h2, " H")):
                nh2_by_last_idx[last_ct_idx].append(
                    f"HETATM{0:5d} {nm4}{alt}NH2 {ch}{ct_rsq + 1:4d}    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}{occ_b}          {el2}  \n"
                )

    os.makedirs(os.path.dirname(os.path.abspath(out_pdb)), exist_ok=True)
    target_path = out_pdb + ".pre_wat.pdb" if remediate_waters else out_pdb
    with open(target_path, "w", encoding="utf-8", newline="\n") as out:
        for idx, e in enumerate(entries):
            if idx in drop_indices:
                for extra_ln in insert_after_idx.get(idx, ()):
                    out.write(extra_ln)
                for nh_ln in nh2_by_last_idx.get(idx, ()):
                    out.write(nh_ln)
                continue
            if e["kind"] == "other":
                out.write(e["line"] if e["line"].endswith("\n") else e["line"] + "\n")
                continue
            if id(e) in updates:
                nxyz, nu = updates[id(e)]
                aln = e["atom_line"].rstrip("\r\n").ljust(80)
                out.write(f"{aln[:30]}{nxyz[0]:8.3f}{nxyz[1]:8.3f}{nxyz[2]:8.3f}{aln[54:]}\n")
                if e["anisou_line"] is not None and nu is not None:
                    uln = e["anisou_line"].rstrip("\r\n").ljust(80)
                    u11, u22, u33 = int(round(nu[0][0])), int(round(nu[1][1])), int(round(nu[2][2]))
                    u12, u13, u23 = int(round(nu[0][1])), int(round(nu[0][2])), int(round(nu[1][2]))
                    out.write(f"{uln[:28]}{u11:7d}{u22:7d}{u33:7d}{u12:7d}{u13:7d}{u23:7d}{uln[70:]}\n")
            else:
                out.write(e["atom_line"] if e["atom_line"].endswith("\n") else e["atom_line"] + "\n")
                if e["anisou_line"] is not None:
                    out.write(e["anisou_line"] if e["anisou_line"].endswith("\n") else e["anisou_line"] + "\n")

            for extra_ln in insert_after_idx.get(idx, ()):
                out.write(extra_ln)
            for nh_ln in nh2_by_last_idx.get(idx, ()):
                out.write(nh_ln)

    renumber_pdb_serials_inplace(target_path)
    wat_stats = None
    if remediate_waters:
        wat_stats = remediate_pdb_waters_bouquet(target_path, out_pdb, drop_repulsive=True, apply_refmac_cap=True, e_cut=water_e_cut)
        os.remove(target_path)

    return {"flipped_alts": flipped_alts, "water_stats": wat_stats}
