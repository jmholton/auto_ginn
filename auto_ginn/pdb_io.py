"""
pdb_io.py — Lossless PDB + ANISOU block I/O, 3D axis-angle coordinate & U_cart rotation
(`U' = R U R^T`), serial renumbering, and geometric disulfide detection across arbitrary chains.

Pure Python 3 stdlib (no NumPy required).
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from .symmetry import dihedral_deg, dist3, v_add, v_cross, v_dot, v_norm, v_scale, v_sub, wrap_deg_180

WATER_RESNAMES = {"HOH", "WAT", "DOD"}


def mat3_eye() -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def mat3_mul(A, B):
    return tuple(
        tuple(A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c] for c in range(3))
        for r in range(3)
    )


def mat3_transpose(A):
    return tuple(tuple(A[r][c] for r in range(3)) for c in range(3))


def mat3_vec(A, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    )


def rotation_matrix_3d(axis_vec: tuple[float, float, float], delta_deg: float):
    """Exact Rodrigues 3x3 rotation matrix around `axis_vec` by `delta_deg` degrees."""
    n = v_norm(axis_vec)
    if n < 1e-12 or abs(delta_deg) < 1e-9:
        return mat3_eye()
    ux, uy, uz = axis_vec[0] / n, axis_vec[1] / n, axis_vec[2] / n
    th = math.radians(delta_deg)
    c, s = math.cos(th), math.sin(th)
    mc = 1.0 - c
    return (
        (c + ux * ux * mc, ux * uy * mc - uz * s, ux * uz * mc + uy * s),
        (uy * ux * mc + uz * s, c + uy * uy * mc, uy * uz * mc - ux * s),
        (uz * ux * mc - uy * s, uz * uy * mc + ux * s, c + uz * uz * mc),
    )


def rotate_umat(u_mat, R):
    """Transform symmetric 3x3 ANISOU tensor via `U' = R U R^T`."""
    return mat3_mul(mat3_mul(R, u_mat), mat3_transpose(R))


def parse_cryst1_line(line: str) -> tuple[tuple[float, float, float, float, float, float], str] | None:
    if not line.startswith("CRYST1") or len(line) < 54:
        return None
    cell = (
        float(line[6:15]),
        float(line[15:24]),
        float(line[24:33]),
        float(line[33:40]),
        float(line[40:47]),
        float(line[47:54]),
    )
    sg = line[55:66].strip() if len(line) >= 56 else "P 1"
    return cell, (sg or "P 1")


def parse_pdb_conformer_blocks(pdb_path: str) -> list[dict[str, Any]]:
    """
    Lossless PDB + ANISOU block parser.
    Returns list of entries (`{"kind": "other", "line": ...}` or `{"kind": "atom", ...}`)
    preserving every column, header, TER, insertion code, and ANISOU tensor.
    """
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    entries: list[dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith(("ATOM  ", "HETATM")):
            s = ln.ljust(80)
            name = s[12:16].strip()
            alt = s[16]
            resname = s[17:20].strip()
            chain = s[21]
            resseq = int(s[22:26])
            icode = s[26]
            xyz = (float(s[30:38]), float(s[38:46]), float(s[46:54]))
            occ = float(s[54:60])
            bfac = float(s[60:66])
            el = s[76:78].strip()
            if not el:
                el = name[0] if not name[0].isdigit() else name[1]

            anisou_ln = None
            u_mat = None
            if i + 1 < n and lines[i + 1].startswith("ANISOU") and lines[i + 1][12:27] == ln[12:27]:
                anisou_ln = lines[i + 1]
                us = anisou_ln.ljust(72)
                u11 = int(us[28:35])
                u22 = int(us[35:42])
                u33 = int(us[42:49])
                u12 = int(us[49:56])
                u13 = int(us[56:63])
                u23 = int(us[63:70])
                u_mat = (
                    (float(u11), float(u12), float(u13)),
                    (float(u12), float(u22), float(u23)),
                    (float(u13), float(u23), float(u33)),
                )
                i += 1

            entries.append({
                "kind": "atom",
                "atom_line": ln,
                "anisou_line": anisou_ln,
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
                "u_mat": u_mat,
            })
        else:
            entries.append({"kind": "other", "line": ln})
        i += 1
    return entries


def write_pdb_with_updates(entries: list[dict[str, Any]], updates: dict[int, tuple[tuple[float, float, float], Any]], out_pdb: str) -> None:
    """Write `entries` to `out_pdb`, replacing `(xyz, u_mat)` for any `id(entry)` in `updates`."""
    with open(out_pdb, "w", encoding="utf-8", newline="\n") as out:
        for e in entries:
            if e["kind"] == "other":
                out.write(e["line"] if e["line"].endswith("\n") else e["line"] + "\n")
                continue
            if id(e) not in updates:
                out.write(e["atom_line"] if e["atom_line"].endswith("\n") else e["atom_line"] + "\n")
                if e["anisou_line"] is not None:
                    out.write(e["anisou_line"] if e["anisou_line"].endswith("\n") else e["anisou_line"] + "\n")
                continue
            nxyz, nu = updates[id(e)]
            aln = e["atom_line"].rstrip("\r\n").ljust(80)
            out.write(f"{aln[:30]}{nxyz[0]:8.3f}{nxyz[1]:8.3f}{nxyz[2]:8.3f}{aln[54:]}\n")
            if e["anisou_line"] is not None and nu is not None:
                uln = e["anisou_line"].rstrip("\r\n").ljust(80)
                u11, u22, u33 = int(round(nu[0][0])), int(round(nu[1][1])), int(round(nu[2][2]))
                u12, u13, u23 = int(round(nu[0][1])), int(round(nu[0][2])), int(round(nu[1][2]))
                out.write(f"{uln[:28]}{u11:7d}{u22:7d}{u33:7d}{u12:7d}{u13:7d}{u23:7d}{uln[70:]}\n")


def renumber_pdb_serials_inplace(pdb_path: str) -> None:
    """Renumber `ATOM`/`HETATM` (and paired `ANISOU`) serial columns `7..11` cleanly."""
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    out = []
    serial = 0
    last_serial = 0
    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")):
            serial += 1
            last_serial = serial % 100000
            out.append(f"{ln[:6]}{last_serial:5d}{ln[11:]}")
        elif ln.startswith("ANISOU"):
            out.append(f"{ln[:6]}{last_serial:5d}{ln[11:]}")
        else:
            out.append(ln)
    with open(pdb_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(out)


def detect_disulfide_reskeys(entries: list[dict[str, Any]], sg_cutoff: float = 2.65) -> set[tuple[str, int, str]]:
    """
    Geometrically detect disulfide-bonded `(chain, resseq, icode)` `CYS` residues
    across intra- or inter-chain `SG..SG` pairs within `sg_cutoff` Angstroms.
    """
    cys_sg: dict[tuple[str, int, str], list[tuple[float, float, float]]] = defaultdict(list)
    for e in entries:
        if e["kind"] == "atom" and e["resname"] == "CYS" and e["name"] == "SG":
            cys_sg[(e["chain"], e["resseq"], e["icode"])].append(e["xyz"])

    keys = sorted(cys_sg.keys())
    ss_keys: set[tuple[str, int, str]] = set()
    for i in range(len(keys)):
        k1 = keys[i]
        for j in range(i + 1, len(keys)):
            k2 = keys[j]
            if k1[0] == k2[0] and abs(k1[1] - k2[1]) <= 1:
                continue
            dmin = min(dist3(p1, p2) for p1 in cys_sg[k1] for p2 in cys_sg[k2])
            if dmin <= sg_cutoff:
                ss_keys.add(k1)
                ss_keys.add(k2)
    return ss_keys


STAG_FINE = (-75.0, -62.0, -50.0, 52.0, 65.0, 78.0, 168.0, 180.0, -168.0)
STAG_STD = (-65.0, 65.0, 180.0)
CARBOX_ANGLES = (-120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
AROM_ANGLES = (-95.0, -75.0, -55.0, 55.0, 75.0, 95.0)
GUAN_ANGLES = (-105.0, -82.0, 82.0, 105.0, 175.0)

CHI_LIBRARY: dict[str, list[tuple[str, str, str, str, set[str], tuple[float, ...]]]] = {
    "SER": [("N", "CA", "CB", "OG", {"OG"}, STAG_FINE)],
    "CYS": [("N", "CA", "CB", "SG", {"SG"}, STAG_FINE)],
    "THR": [("N", "CA", "CB", "OG1", {"OG1", "CG2"}, STAG_FINE)],
    "VAL": [("N", "CA", "CB", "CG1", {"CG1", "CG2"}, STAG_FINE)],
    "ILE": [
        ("N", "CA", "CB", "CG1", {"CG1", "CG2", "CD1"}, STAG_FINE),
        ("CA", "CB", "CG1", "CD1", {"CD1"}, STAG_STD),
    ],
    "LEU": [
        ("N", "CA", "CB", "CG", {"CG", "CD1", "CD2"}, STAG_FINE),
        ("CA", "CB", "CG", "CD1", {"CD1", "CD2"}, STAG_FINE),
    ],
    "ASP": [
        ("N", "CA", "CB", "CG", {"CG", "OD1", "OD2"}, STAG_FINE),
        ("CA", "CB", "CG", "OD1", {"OD1", "OD2"}, CARBOX_ANGLES),
    ],
    "ASN": [
        ("N", "CA", "CB", "CG", {"CG", "OD1", "ND2"}, STAG_FINE),
        ("CA", "CB", "CG", "OD1", {"OD1", "ND2"}, CARBOX_ANGLES),
    ],
    "HIS": [
        ("N", "CA", "CB", "CG", {"CG", "ND1", "CD2", "CE1", "NE2"}, STAG_FINE),
        ("CA", "CB", "CG", "ND1", {"ND1", "CD2", "CE1", "NE2"}, AROM_ANGLES),
    ],
    "PHE": [
        ("N", "CA", "CB", "CG", {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}, STAG_FINE),
        ("CA", "CB", "CG", "CD1", {"CD1", "CD2", "CE1", "CE2", "CZ"}, AROM_ANGLES),
    ],
    "TYR": [
        ("N", "CA", "CB", "CG", {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"}, STAG_FINE),
        ("CA", "CB", "CG", "CD1", {"CD1", "CD2", "CE1", "CE2", "CZ", "OH"}, AROM_ANGLES),
    ],
    "TRP": [
        ("N", "CA", "CB", "CG", {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"}, STAG_FINE),
        ("CA", "CB", "CG", "CD1", {"CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"}, AROM_ANGLES),
    ],
    "MET": [
        ("N", "CA", "CB", "CG", {"CG", "SD", "CE"}, STAG_STD),
        ("CA", "CB", "CG", "SD", {"SD", "CE"}, STAG_STD),
        ("CB", "CG", "SD", "CE", {"CE"}, STAG_STD),
    ],
    "GLU": [
        ("N", "CA", "CB", "CG", {"CG", "CD", "OE1", "OE2"}, STAG_FINE),
        ("CA", "CB", "CG", "CD", {"CD", "OE1", "OE2"}, STAG_STD),
        ("CB", "CG", "CD", "OE1", {"OE1", "OE2"}, CARBOX_ANGLES),
    ],
    "GLN": [
        ("N", "CA", "CB", "CG", {"CG", "CD", "OE1", "NE2"}, STAG_STD),
        ("CA", "CB", "CG", "CD", {"CD", "OE1", "NE2"}, STAG_STD),
        ("CB", "CG", "CD", "OE1", {"OE1", "NE2"}, CARBOX_ANGLES),
    ],
    "LYS": [
        ("N", "CA", "CB", "CG", {"CG", "CD", "CE", "NZ"}, STAG_STD),
        ("CA", "CB", "CG", "CD", {"CD", "CE", "NZ"}, STAG_STD),
        ("CB", "CG", "CD", "CE", {"CE", "NZ"}, STAG_STD),
        ("CG", "CD", "CE", "NZ", {"NZ"}, STAG_STD),
    ],
    "ARG": [
        ("N", "CA", "CB", "CG", {"CG", "CD", "NE", "CZ", "NH1", "NH2"}, STAG_STD),
        ("CA", "CB", "CG", "CD", {"CD", "NE", "CZ", "NH1", "NH2"}, STAG_STD),
        ("CB", "CG", "CD", "NE", {"NE", "CZ", "NH1", "NH2"}, STAG_STD),
        ("CG", "CD", "NE", "CZ", {"CZ", "NH1", "NH2"}, GUAN_ANGLES),
    ],
}

TERMINUS_SPEC: dict[str, tuple[list[tuple[str, ...]], tuple[str, ...]]] = {
    "ALA": ([("CB",)], ("CB",)),
    "SER": ([("OG",)], ("OG",)),
    "CYS": ([("SG",)], ("SG",)),
    "THR": ([("OG1", "CG2")], ("OG1", "CG2")),
    "VAL": ([("CG1", "CG2"), ("CG2", "CG1")], ("CG1", "CG2")),
    "ILE": ([("CD1", "CG2")], ("CD1", "CG2")),
    "LEU": ([("CG", "CD1", "CD2"), ("CG", "CD2", "CD1")], ("CD1", "CD2")),
    "ASP": ([("CG", "OD1", "OD2"), ("CG", "OD2", "OD1")], ("OD1", "OD2")),
    "ASN": ([("CG", "OD1", "ND2")], ("OD1", "ND2")),
    "GLU": ([("CD", "OE1", "OE2"), ("CD", "OE2", "OE1")], ("OE1", "OE2")),
    "GLN": ([("CD", "OE1", "NE2")], ("OE1", "NE2")),
    "MET": ([("SD", "CE")], ("SD", "CE")),
    "HIS": ([("ND1", "CD2", "CE1", "NE2")], ("CE1", "NE2")),
    "PHE": ([("CZ", "CE1", "CE2"), ("CZ", "CE2", "CE1")], ("CZ", "CE1", "CE2")),
    "TYR": ([("CZ", "OH", "CE1", "CE2"), ("CZ", "OH", "CE2", "CE1")], ("CZ", "OH")),
    "TRP": ([("NE1", "CZ2", "CZ3", "CH2")], ("CZ2", "CH2")),
    "LYS": ([("CE", "NZ")], ("CE", "NZ")),
    "ARG": ([("CZ", "NH1", "NH2"), ("CZ", "NH2", "NH1")], ("CZ", "NH1", "NH2")),
}


def apply_chi_angles_to_conformer(conf_entries: list[dict[str, Any]], resname: str, target_chis: tuple[float, ...] | list[float]) -> dict[int, tuple[tuple[float, float, float], Any]]:
    """
    Pure-Python forward kinematics rotating both heavy sidechain atoms AND all bonded riding H
    atoms (including H atoms bonded to the `a2` axis end-point, preserving all covalent bond lengths
    and 1-3 angles to machine precision `~1e-15 A`) and transforming `ANISOU` via `U' = R U R^T`.
    """
    cdefs = CHI_LIBRARY[resname]
    heavy = {e["name"]: e for e in conf_entries if e["el"] not in ("H", "D")}
    h_children: dict[str, list[str]] = defaultdict(list)
    for e in conf_entries:
        if e["el"] in ("H", "D"):
            best_d, best_h = 99.0, None
            for hnm, he in heavy.items():
                d = dist3(e["xyz"], he["xyz"])
                if d < best_d:
                    best_d, best_h = d, hnm
            if best_h is not None and best_d < 1.35:
                h_children[best_h].append(e["name"])

    by_name = {e["name"]: e for e in conf_entries}
    cur_xyz = {e["name"]: e["xyz"] for e in conf_entries}
    cur_R = {e["name"]: mat3_eye() for e in conf_entries}

    for level, target_ang in enumerate(target_chis):
        a0, a1, a2, a3, mov_heavy, _ = cdefs[level]
        cur_ang = dihedral_deg(cur_xyz[a0], cur_xyz[a1], cur_xyz[a2], cur_xyz[a3])
        delta = wrap_deg_180(float(target_ang) - cur_ang)
        if abs(delta) < 1e-6:
            continue
        R = rotation_matrix_3d(v_sub(cur_xyz[a2], cur_xyz[a1]), delta)
        anchor = cur_xyz[a1]
        mov_all = set(mov_heavy) | set(h_children.get(a2, ()))
        for hn in mov_heavy:
            mov_all.update(h_children.get(hn, ()))
        for nm in mov_all:
            if nm in cur_xyz:
                cur_xyz[nm] = v_add(anchor, mat3_vec(R, v_sub(cur_xyz[nm], anchor)))
                cur_R[nm] = mat3_mul(R, cur_R[nm])

    updates: dict[int, tuple[tuple[float, float, float], Any]] = {}
    for nm, e in by_name.items():
        new_u = rotate_umat(e["u_mat"], cur_R[nm]) if e["u_mat"] is not None else None
        updates[id(e)] = (cur_xyz[nm], new_u)
    return updates
