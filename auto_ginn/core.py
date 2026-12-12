"""
core.py — Stage-1 Mode-A Heterogeneous Multi-Conformer Untangler.

Named in honor of Helen Ginn's discovery of topological conformer-label entanglement
in macromolecular crystal ensembles, generalized to arbitrary heterogeneous conformer
multiplicities (`K_r >= 1` per residue across arbitrary chains and space groups) in
Cartesian PDB space:
  - Pure altloc-letter reassignment (Mode A): preserves exact `(x, y, z, occ, B, ANISOU)`
    with zero conformer cloning. Riding H atoms move rigidly with their heavy parent.
  - Hard residue-skipping peptide-bond veto (`skip_link_cutoff = 3.05 A` vs Phenix `3.00 A`).
  - Optional Phenix `.geo` restraint loader + general crystal-symmetry VDW clash grid +
    Refmac `occ_i + occ_j >= 1.0` nonbond floor.
  - Pure Python 3 stdlib (zero external dependencies required).
"""

from __future__ import annotations

from collections import defaultdict
import math
import os
from typing import Any

from .pdb_io import WATER_RESNAMES
from .symmetry import (
    CrystalSymmetry,
    angle_deg,
    chiral_vol,
    dihedral_deg,
    dist3,
    out_of_plane_dist,
    wrap_deg_180,
)


def linear_sum_assignment_pure(cost_matrix: list[list[float]]) -> tuple[list[int], list[int]]:
    """Exact O(n^2 m) Kuhn-Munkres rectangular min-cost assignment in pure Python."""
    n = len(cost_matrix)
    if n == 0:
        return [], []
    m = len(cost_matrix[0])
    if m == 0:
        return [], []

    transposed = False
    if n > m:
        cost = [[cost_matrix[i][j] for i in range(n)] for j in range(m)]
        n, m = m, n
        transposed = True
    else:
        cost = [row[:] for row in cost_matrix]

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = 1e100

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            u_i0 = u[i0]
            rc = cost[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = rc[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1

    if not transposed:
        return list(range(n)), col_for_row
    pairs = sorted((col_for_row[r], r) for r in range(n))
    return [pr[0] for pr in pairs], [pr[1] for pr in pairs]


COMMON_BB_BONDS = [
    ("N", "CA", 1.458, 0.019),
    ("CA", "C", 1.525, 0.020),
    ("C", "O", 1.231, 0.020),
    ("C", "OXT", 1.249, 0.020),
]

SIDECHAIN_BONDS = {
    "GLY": [],
    "ALA": [("CA", "CB", 1.521, 0.020)],
    "SER": [("CA", "CB", 1.530, 0.020), ("CB", "OG", 1.417, 0.020)],
    "CYS": [("CA", "CB", 1.530, 0.020), ("CB", "SG", 1.808, 0.020)],
    "VAL": [("CA", "CB", 1.540, 0.020), ("CB", "CG1", 1.521, 0.020), ("CB", "CG2", 1.521, 0.020)],
    "THR": [("CA", "CB", 1.540, 0.020), ("CB", "OG1", 1.433, 0.020), ("CB", "CG2", 1.521, 0.020)],
    "ILE": [("CA", "CB", 1.540, 0.020), ("CB", "CG1", 1.530, 0.020), ("CB", "CG2", 1.521, 0.020), ("CG1", "CD1", 1.513, 0.020)],
    "PRO": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.492, 0.025), ("CG", "CD", 1.503, 0.025), ("CD", "N", 1.473, 0.020)],
    "LEU": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.530, 0.020), ("CG", "CD1", 1.521, 0.020), ("CG", "CD2", 1.521, 0.020)],
    "ASP": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.516, 0.020), ("CG", "OD1", 1.249, 0.020), ("CG", "OD2", 1.249, 0.020)],
    "ASN": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.516, 0.020), ("CG", "OD1", 1.231, 0.020), ("CG", "ND2", 1.328, 0.020)],
    "GLU": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.520, 0.020), ("CG", "CD", 1.516, 0.020), ("CD", "OE1", 1.249, 0.020), ("CD", "OE2", 1.249, 0.020)],
    "GLN": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.520, 0.020), ("CG", "CD", 1.516, 0.020), ("CD", "OE1", 1.231, 0.020), ("CD", "NE2", 1.328, 0.020)],
    "MET": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.520, 0.020), ("CG", "SD", 1.803, 0.020), ("SD", "CE", 1.791, 0.025)],
    "LYS": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.520, 0.020), ("CG", "CD", 1.520, 0.020), ("CD", "CE", 1.520, 0.020), ("CE", "NZ", 1.489, 0.020)],
    "ARG": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.520, 0.020), ("CG", "CD", 1.520, 0.020), ("CD", "NE", 1.460, 0.020), ("NE", "CZ", 1.329, 0.020), ("CZ", "NH1", 1.326, 0.020), ("CZ", "NH2", 1.326, 0.020)],
    "HIS": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.497, 0.020), ("CG", "ND1", 1.378, 0.020), ("CG", "CD2", 1.354, 0.020), ("ND1", "CE1", 1.321, 0.020), ("CD2", "NE2", 1.374, 0.020), ("CE1", "NE2", 1.320, 0.020)],
    "PHE": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.502, 0.020), ("CG", "CD1", 1.384, 0.020), ("CG", "CD2", 1.384, 0.020), ("CD1", "CE1", 1.382, 0.020), ("CD2", "CE2", 1.382, 0.020), ("CE1", "CZ", 1.380, 0.020), ("CE2", "CZ", 1.380, 0.020)],
    "TYR": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.512, 0.020), ("CG", "CD1", 1.389, 0.020), ("CG", "CD2", 1.389, 0.020), ("CD1", "CE1", 1.382, 0.020), ("CD2", "CE2", 1.382, 0.020), ("CE1", "CZ", 1.378, 0.020), ("CE2", "CZ", 1.378, 0.020), ("CZ", "OH", 1.376, 0.020)],
    "TRP": [("CA", "CB", 1.530, 0.020), ("CB", "CG", 1.498, 0.020), ("CG", "CD1", 1.365, 0.020), ("CG", "CD2", 1.433, 0.020), ("CD1", "NE1", 1.374, 0.020), ("NE1", "CE2", 1.370, 0.020), ("CD2", "CE2", 1.409, 0.020), ("CD2", "CE3", 1.400, 0.020), ("CE2", "CZ2", 1.394, 0.020), ("CE3", "CZ3", 1.382, 0.020), ("CZ2", "CH2", 1.368, 0.020), ("CZ3", "CH2", 1.400, 0.020)],
}

COMMON_BB_ANGLES = [
    ("N", "CA", "C", 111.2, 2.5),
    ("CA", "C", "O", 120.8, 1.8),
    ("CA", "C", "OXT", 117.0, 2.0),
    ("O", "C", "OXT", 122.0, 2.0),
]

SIDECHAIN_ANGLES = {
    "GLY": [("N", "CA", "C", 112.5, 2.5)],
    "ALA": [("N", "CA", "CB", 110.4, 2.0), ("C", "CA", "CB", 110.1, 2.0)],
    "SER": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "OG", 111.1, 2.0)],
    "CYS": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "SG", 114.4, 2.2)],
    "VAL": [("N", "CA", "CB", 111.5, 2.0), ("C", "CA", "CB", 110.5, 2.0), ("CA", "CB", "CG1", 110.5, 2.0), ("CA", "CB", "CG2", 110.5, 2.0), ("CG1", "CB", "CG2", 110.5, 2.0)],
    "THR": [("N", "CA", "CB", 111.5, 2.0), ("C", "CA", "CB", 110.5, 2.0), ("CA", "CB", "OG1", 109.6, 2.0), ("CA", "CB", "CG2", 110.5, 2.0), ("OG1", "CB", "CG2", 110.0, 2.0)],
    "ILE": [("N", "CA", "CB", 111.5, 2.0), ("C", "CA", "CB", 110.5, 2.0), ("CA", "CB", "CG1", 110.4, 2.0), ("CA", "CB", "CG2", 110.5, 2.0), ("CG1", "CB", "CG2", 110.5, 2.0), ("CB", "CG1", "CD1", 113.8, 2.2)],
    "PRO": [("N", "CA", "CB", 103.3, 2.0), ("C", "CA", "CB", 111.1, 2.0), ("CA", "CB", "CG", 104.5, 2.5), ("CB", "CG", "CD", 106.1, 2.5), ("CG", "CD", "N", 103.2, 2.2), ("CD", "N", "CA", 112.0, 2.2)],
    "LEU": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 116.3, 2.2), ("CB", "CG", "CD1", 110.7, 2.0), ("CB", "CG", "CD2", 110.7, 2.0), ("CD1", "CG", "CD2", 110.5, 2.0)],
    "ASP": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 112.6, 2.0), ("CB", "CG", "OD1", 118.4, 2.0), ("CB", "CG", "OD2", 118.4, 2.0), ("OD1", "CG", "OD2", 123.0, 2.0)],
    "ASN": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 112.6, 2.0), ("CB", "CG", "OD1", 120.8, 2.0), ("CB", "CG", "ND2", 116.4, 2.0), ("OD1", "CG", "ND2", 122.8, 2.0)],
    "GLU": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 114.1, 2.0), ("CB", "CG", "CD", 112.6, 2.0), ("CG", "CD", "OE1", 118.4, 2.0), ("CG", "CD", "OE2", 118.4, 2.0), ("OE1", "CD", "OE2", 123.0, 2.0)],
    "GLN": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 114.1, 2.0), ("CB", "CG", "CD", 112.6, 2.0), ("CG", "CD", "OE1", 120.8, 2.0), ("CG", "CD", "NE2", 116.4, 2.0), ("OE1", "CD", "NE2", 122.8, 2.0)],
    "MET": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 114.1, 2.0), ("CB", "CG", "SD", 112.7, 2.2), ("CG", "SD", "CE", 100.9, 2.2)],
    "LYS": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 114.1, 2.0), ("CB", "CG", "CD", 111.3, 2.0), ("CG", "CD", "CE", 111.3, 2.0), ("CD", "CE", "NZ", 111.9, 2.0)],
    "ARG": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 114.1, 2.0), ("CB", "CG", "CD", 111.3, 2.0), ("CG", "CD", "NE", 112.0, 2.0), ("CD", "NE", "CZ", 124.2, 2.0), ("NE", "CZ", "NH1", 120.0, 2.0), ("NE", "CZ", "NH2", 120.0, 2.0), ("NH1", "CZ", "NH2", 120.0, 2.0)],
    "HIS": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 113.8, 2.0), ("CB", "CG", "ND1", 122.7, 2.0), ("CB", "CG", "CD2", 131.2, 2.0)],
    "PHE": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 113.8, 2.0), ("CB", "CG", "CD1", 120.7, 2.0), ("CB", "CG", "CD2", 120.7, 2.0)],
    "TYR": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 113.8, 2.0), ("CB", "CG", "CD1", 120.7, 2.0), ("CB", "CG", "CD2", 120.7, 2.0)],
    "TRP": [("N", "CA", "CB", 110.5, 2.0), ("C", "CA", "CB", 110.1, 2.0), ("CA", "CB", "CG", 113.8, 2.0), ("CB", "CG", "CD1", 126.9, 2.0), ("CB", "CG", "CD2", 126.8, 2.0)],
}

AROMATIC_RING_ATOMS = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
}

SIDECHAIN_SUBTREES = {
    "ALA": [["CB"]],
    "SER": [["CB", "OG"], ["OG"]],
    "CYS": [["CB", "SG"]],
    "VAL": [["CB", "CG1", "CG2"]],
    "THR": [["CB", "OG1", "CG2"], ["OG1"], ["CG2"]],
    "ILE": [["CB", "CG1", "CG2", "CD1"], ["CG1", "CD1"], ["CD1"]],
    "PRO": [["CB", "CG", "CD"], ["CG"], ["CD"], ["CB"]],
    "LEU": [["CB", "CG", "CD1", "CD2"], ["CG", "CD1", "CD2"]],
    "ASP": [["CB", "CG", "OD1", "OD2"], ["CG", "OD1", "OD2"], ["CG", "OD1"], ["CG", "OD2"], ["OD1"], ["OD2"]],
    "ASN": [["CB", "CG", "OD1", "ND2"], ["CG", "OD1", "ND2"], ["CG", "OD1"], ["CG", "ND2"], ["OD1"], ["ND2"]],
    "GLU": [["CB", "CG", "CD", "OE1", "OE2"], ["CG", "CD", "OE1", "OE2"], ["CD", "OE1", "OE2"], ["CD", "OE1"], ["CD", "OE2"], ["OE1"], ["OE2"]],
    "GLN": [["CB", "CG", "CD", "OE1", "NE2"], ["CG", "CD", "OE1", "NE2"], ["CD", "OE1", "NE2"], ["CD", "OE1"], ["CD", "NE2"], ["OE1"], ["NE2"]],
    "MET": [["CB", "CG", "SD", "CE"], ["CG", "SD", "CE"], ["SD", "CE"], ["CE"]],
    "LYS": [["CB", "CG", "CD", "CE", "NZ"], ["CG", "CD", "CE", "NZ"], ["CD", "CE", "NZ"], ["CE", "NZ"], ["NZ"]],
    "ARG": [["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"], ["CG", "CD", "NE", "CZ", "NH1", "NH2"], ["CD", "NE", "CZ", "NH1", "NH2"], ["NE", "CZ", "NH1", "NH2"], ["CZ", "NH1", "NH2"], ["CZ", "NH1"], ["CZ", "NH2"], ["NH1"], ["NH2"]],
    "HIS": [["CB", "RING"], ["RING"]],
    "PHE": [["CB", "RING"], ["RING"]],
    "TYR": [["CB", "RING"], ["RING"]],
    "TRP": [["CB", "RING"], ["RING"]],
    "GLY": [],
}


class AtomPlacement:
    __slots__ = ("atom_line", "anisou_line", "xyz", "occ", "b", "elem", "orig_alt", "orig_k")

    def __init__(self, atom_line, anisou_line, xyz, occ, b, elem, orig_alt):
        self.atom_line = atom_line
        self.anisou_line = anisou_line
        self.xyz = xyz
        self.occ = occ
        self.b = b
        self.elem = elem
        self.orig_alt = orig_alt
        self.orig_k = 0

    def with_alt(self, new_alt: str, serial: int) -> list[str]:
        alt_ch = new_alt if new_alt else " "
        s_str = f"{serial % 100000:5d}"
        aline = self.atom_line[:6] + s_str + self.atom_line[11:16] + alt_ch + self.atom_line[17:]
        if not aline.endswith("\n"):
            aline += "\n"
        if self.anisou_line is not None:
            uline = self.anisou_line[:6] + s_str + self.anisou_line[11:16] + alt_ch + self.anisou_line[17:]
            if not uline.endswith("\n"):
                uline += "\n"
            return [aline, uline]
        return [aline]


class ResidueGroup:
    """Represents a macromolecular or water residue with K conformer slots."""

    def __init__(self, chain: str, resseq: int, icode: str, resname: str, is_water: bool):
        self.chain = chain
        self.resseq = resseq
        self.icode = icode
        self.resname = resname
        self.is_water = is_water
        self.atom_order: list[str] = []
        self.raw_alts: dict[str, dict[str, AtomPlacement]] = defaultdict(dict)
        self.heavy_names: list[str] = []
        self.h_names: list[str] = []
        self.h_parent: dict[str, str] = {}
        self.K = 0
        self.slot_letters: list[str] = []
        self.nodes: dict[str, list[dict[str, AtomPlacement]]] = {}
        self.atom_to_node: dict[str, str] = {}

    def finalize(self) -> None:
        for an in self.atom_order:
            sample = next(iter(self.raw_alts[an].values()))
            if sample.elem in ("H", "D"):
                self.h_names.append(an)
            else:
                self.heavy_names.append(an)

        if self.is_water:
            ref_an = self.heavy_names[0] if self.heavy_names else self.atom_order[0]
            alts = sorted(self.raw_alts[ref_an].keys())
            self.K = len(alts)
            self.slot_letters = list(alts)
            self.nodes["O"] = []
            for k_idx, a in enumerate(alts):
                d = {}
                for an in self.atom_order:
                    if a in self.raw_alts[an]:
                        pl = self.raw_alts[an][a]
                        pl.orig_k = k_idx
                        d[an] = pl
                self.nodes["O"].append(d)
            for hn in self.heavy_names:
                self.atom_to_node[hn] = "O"
            return

        for hn in self.h_names:
            votes: dict[str, int] = defaultdict(int)
            for alt, h_pl in self.raw_alts[hn].items():
                best_d = 99.0
                best_p = None
                for pn in self.heavy_names:
                    if alt in self.raw_alts[pn]:
                        d = dist3(h_pl.xyz, self.raw_alts[pn][alt].xyz)
                        if d < best_d:
                            best_d = d
                            best_p = pn
                if best_p is not None and best_d < 1.50:
                    votes[best_p] += 1
            if votes:
                self.h_parent[hn] = max(votes.items(), key=lambda kv: kv[1])[0]
            elif self.heavy_names:
                hs = hn.strip()
                if hs in ("H", "H1", "H2", "H3", "HT1", "HT2", "HT3") and "N" in self.heavy_names:
                    self.h_parent[hn] = "N"
                elif hs.startswith("HA") and "CA" in self.heavy_names:
                    self.h_parent[hn] = "CA"
                elif hs.startswith("HB") and "CB" in self.heavy_names:
                    self.h_parent[hn] = "CB"
                else:
                    self.h_parent[hn] = self.heavy_names[0]

        ref_an = "CA" if "CA" in self.raw_alts else (self.heavy_names[0] if self.heavy_names else self.atom_order[0])
        alts = sorted(self.raw_alts[ref_an].keys())
        self.K = len(alts)
        self.slot_letters = list(alts)

        ring_set = AROMATIC_RING_ATOMS.get(self.resname, set())
        node_heavy_lists: dict[str, list[str]] = defaultdict(list)
        for hn in self.heavy_names:
            nd = "RING" if hn in ring_set else hn
            node_heavy_lists[nd].append(hn)
            self.atom_to_node[hn] = nd

        children_h: dict[str, list[str]] = defaultdict(list)
        for hn, pn in self.h_parent.items():
            nd = self.atom_to_node[pn]
            children_h[nd].append(hn)
            self.atom_to_node[hn] = nd

        for nd, hlist in node_heavy_lists.items():
            slot_dicts = []
            for k_idx, a in enumerate(alts):
                d = {}
                for an in hlist + children_h[nd]:
                    if a in self.raw_alts[an]:
                        pl = self.raw_alts[an][a]
                        pl.orig_k = k_idx
                        d[an] = pl
                slot_dicts.append(d)
            self.nodes[nd] = slot_dicts

    def get_orig_k(self, atom_name: str, slot_k: int) -> int | None:
        nd = self.atom_to_node.get(atom_name)
        if nd is None:
            return None
        pl = self.nodes[nd][slot_k].get(atom_name)
        return pl.orig_k if pl is not None else None

    def get_occ(self, atom_name: str, slot_k: int) -> float:
        nd = self.atom_to_node.get(atom_name)
        if nd is None:
            return 0.0
        pl = self.nodes[nd][slot_k].get(atom_name)
        return pl.occ if pl is not None else 0.0

    def get_heavy_xyz(self, atom_name: str, slot_k: int) -> tuple[float, float, float] | None:
        nd = self.atom_to_node.get(atom_name)
        if nd is None:
            return None
        pl = self.nodes[nd][slot_k].get(atom_name)
        return pl.xyz if pl is not None else None

    def get_heavy_xyz_by_letter(self, atom_name: str, letter: str) -> tuple[float, float, float] | None:
        try:
            k = self.slot_letters.index(letter)
        except ValueError:
            return None
        return self.get_heavy_xyz(atom_name, k)

    def permute_nodes(self, node_names: list[str], perm: list[int]) -> None:
        for nd in node_names:
            if nd in self.nodes:
                old = self.nodes[nd]
                self.nodes[nd] = [old[perm[k]] for k in range(self.K)]

    def clone(self) -> "ResidueGroup":
        rg = ResidueGroup.__new__(ResidueGroup)
        rg.chain = self.chain
        rg.resseq = self.resseq
        rg.icode = self.icode
        rg.resname = self.resname
        rg.is_water = self.is_water
        rg.atom_order = self.atom_order
        rg.raw_alts = self.raw_alts
        rg.K = self.K
        rg.slot_letters = list(self.slot_letters)
        rg.heavy_names = self.heavy_names
        rg.h_names = self.h_names
        rg.h_parent = self.h_parent
        rg.nodes = {nd: list(slots) for nd, slots in self.nodes.items()}
        rg.atom_to_node = self.atom_to_node
        return rg


class StructureModel:
    """Lossless multi-conformer crystal structure model supporting arbitrary chains & space groups."""

    def __init__(self, pdb_path: str):
        self.pdb_path = pdb_path
        self.header_lines: list[str] = []
        self.footer_lines: list[str] = []
        self.blocks: list[tuple[str, Any]] = []
        self.protein_residues: list[ResidueGroup] = []
        self.water_residues: list[ResidueGroup] = []
        self.cell_params = None
        self.sg_name = "P 1"
        self._parse(pdb_path)
        self.sym = CrystalSymmetry(self.cell_params, self.sg_name)
        self.protein_alphabet = sorted({L for r in self.protein_residues for L in r.slot_letters})
        self.disulfide_pairs = self._detect_disulfides()

    @classmethod
    def from_pdb(cls, pdb_path: str) -> "StructureModel":
        """Load a `StructureModel` from a crystallographic PDB file."""
        return cls(pdb_path)

    def clone(self) -> "StructureModel":
        m = StructureModel.__new__(StructureModel)
        m.pdb_path = self.pdb_path
        m.header_lines = self.header_lines
        m.footer_lines = self.footer_lines
        m.cell_params = self.cell_params
        m.sg_name = self.sg_name
        m.sym = self.sym
        m.protein_alphabet = list(self.protein_alphabet)
        m.disulfide_pairs = list(self.disulfide_pairs)
        m.blocks = []
        m.protein_residues = []
        m.water_residues = []
        for kind, obj in self.blocks:
            if kind == "TER":
                m.blocks.append(("TER", obj))
            else:
                rc = obj.clone()
                m.blocks.append(("RES", rc))
                if rc.is_water:
                    m.water_residues.append(rc)
                else:
                    m.protein_residues.append(rc)
        return m

    def _parse(self, pdb_path: str) -> None:
        with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()

        seen_atoms = False
        cur_map: dict[tuple[str, int, str, str], ResidueGroup] = {}
        last_placement: AtomPlacement | None = None

        for line in lines:
            if line.startswith("CRYST1") and len(line) >= 54:
                self.cell_params = (
                    float(line[6:15]),
                    float(line[15:24]),
                    float(line[24:33]),
                    float(line[33:40]),
                    float(line[40:47]),
                    float(line[47:54]),
                )
                self.sg_name = line[55:66].strip() or "P 1"

            if line.startswith(("ATOM  ", "HETATM")):
                seen_atoms = True
                aname = line[12:16].strip()
                alt = line[16].strip()
                resname = line[17:20].strip()
                chain = line[21]
                resseq = int(line[22:26])
                icode = line[26]
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                occ = float(line[54:60])
                b = float(line[60:66])
                elem = line[76:78].strip() if len(line) >= 78 else ""
                if not elem:
                    elem = aname[0] if not aname[0].isdigit() else aname[1]
                is_wat = resname in WATER_RESNAMES
                key = (chain, resseq, icode, resname)
                if key not in cur_map:
                    rg = ResidueGroup(chain, resseq, icode, resname, is_wat)
                    cur_map[key] = rg
                    self.blocks.append(("RES", rg))
                    if is_wat:
                        self.water_residues.append(rg)
                    else:
                        self.protein_residues.append(rg)
                else:
                    rg = cur_map[key]
                if aname not in rg.raw_alts:
                    rg.atom_order.append(aname)
                pl = AtomPlacement(line, None, xyz, occ, b, elem, alt)
                rg.raw_alts[aname][alt] = pl
                last_placement = pl
            elif line.startswith("ANISOU") and last_placement is not None:
                last_placement.anisou_line = line
            elif line.startswith("TER") and seen_atoms:
                self.blocks.append(("TER", line))
                last_placement = None
            else:
                last_placement = None
                if not seen_atoms:
                    self.header_lines.append(line)
                else:
                    self.footer_lines.append(line)

        for rg in self.protein_residues:
            rg.finalize()
        for rg in self.water_residues:
            rg.finalize()

    def _detect_disulfides(self) -> list[tuple[int, int]]:
        cys_list = [(i, r) for i, r in enumerate(self.protein_residues) if r.resname == "CYS" and "SG" in r.atom_to_node]
        pairs = []
        for idx1 in range(len(cys_list)):
            i1, r1 = cys_list[idx1]
            for idx2 in range(idx1 + 1, len(cys_list)):
                i2, r2 = cys_list[idx2]
                if r1.chain == r2.chain and abs(r1.resseq - r2.resseq) <= 1:
                    continue
                pts1 = [r1.get_heavy_xyz("SG", k1) for k1 in range(r1.K)]
                pts2 = [r2.get_heavy_xyz("SG", k2) for k2 in range(r2.K)]
                dists = [dist3(p1, p2) for p1 in pts1 if p1 is not None for p2 in pts2 if p2 is not None]
                if dists and min(dists) < 3.2:
                    pairs.append((i1, i2))
        return pairs

    def write_pdb(self, out_path: str) -> None:
        out_lines = list(self.header_lines)
        serial = 1
        for kind, obj in self.blocks:
            if kind == "TER":
                out_lines.append(obj if obj.endswith("\n") else obj + "\n")
                serial += 1
                continue
            rg = obj
            slot_order = sorted(range(rg.K), key=lambda k: rg.slot_letters[k])
            if rg.K == 1 and rg.slot_letters[0] == "":
                for an in rg.atom_order:
                    for nd_slots in rg.nodes.values():
                        if an in nd_slots[0]:
                            out_lines.extend(nd_slots[0][an].with_alt("", serial))
                            serial += 1
                            break
            else:
                for an in rg.atom_order:
                    for k in slot_order:
                        L = rg.slot_letters[k]
                        for nd_slots in rg.nodes.values():
                            if an in nd_slots[k]:
                                out_lines.extend(nd_slots[k][an].with_alt(L, serial))
                                serial += 1
                                break
        out_lines.extend(ln if ln.endswith("\n") else ln + "\n" for ln in self.footer_lines)
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(out_lines)


class EnergyEvaluator:
    """Covalent + steric + skip-link veto evaluator across arbitrary chains & crystal symmetry."""

    def __init__(
        self,
        model: StructureModel,
        geo_path: str | None = None,
        w_clash: float = 2.0,
        pep_link_bonus: float = 60.0,
        ss_link_bonus: float = 80.0,
        skip_link_cutoff: float = 3.05,
        reuse_from: "EnergyEvaluator | None" = None,
    ):
        self.model = model
        self.w_clash = w_clash
        self.pep_link_bonus = pep_link_bonus
        self.ss_link_bonus = ss_link_bonus
        self.skip_link_cutoff = skip_link_cutoff

        if reuse_from is not None:
            self.geo_bonds = reuse_from.geo_bonds
            self.geo_angles = reuse_from.geo_angles
            self.prot_nb_pairs = reuse_from.prot_nb_pairs
            self.wat_prot_pairs = reuse_from.wat_prot_pairs
            self.wat_wat_pairs = reuse_from.wat_wat_pairs
            return

        self.geo_bonds: dict[Any, tuple[float, float]] = {}
        self.geo_angles: dict[Any, tuple[float, float]] = {}
        if geo_path and os.path.exists(geo_path):
            self._load_geo(geo_path)

        self.prot_nb_pairs: list[Any] = []
        self.wat_prot_pairs: list[Any] = []
        self.wat_wat_pairs: list[Any] = []
        self._build_nonbond_candidates()

    @staticmethod
    def _parse_geo_atom_str(s: str) -> tuple[str, int, str]:
        aname = s[0:4].strip()
        chain = s[9] if len(s) > 9 else "A"
        resseq = int(s[10:14])
        return (chain, resseq, aname)

    def _load_geo(self, geo_path: str) -> None:
        with open(geo_path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        n = len(lines)
        i = 0
        while i < n:
            line = lines[i]
            if line.startswith("bond ") and '"' in line and i + 3 < n:
                try:
                    p1 = self._parse_geo_atom_str(lines[i].split('"')[1])
                    p2 = self._parse_geo_atom_str(lines[i + 1].split('"')[1])
                    vals = lines[i + 3].split()
                    ideal, sigma = float(vals[0]), float(vals[3])
                    if sigma > 0:
                        self.geo_bonds[(p1, p2)] = (ideal, sigma)
                        self.geo_bonds[(p2, p1)] = (ideal, sigma)
                except Exception:
                    pass
                i += 4
            elif line.startswith("angle ") and '"' in line and i + 4 < n:
                try:
                    p1 = self._parse_geo_atom_str(lines[i].split('"')[1])
                    p2 = self._parse_geo_atom_str(lines[i + 1].split('"')[1])
                    p3 = self._parse_geo_atom_str(lines[i + 2].split('"')[1])
                    vals = lines[i + 4].split()
                    ideal, sigma = float(vals[0]), float(vals[3])
                    if sigma > 0:
                        self.geo_angles[(p1, p2, p3)] = (ideal, sigma)
                        self.geo_angles[(p3, p2, p1)] = (ideal, sigma)
                except Exception:
                    pass
                i += 5
            else:
                i += 1

    @staticmethod
    def _prot_dcut(el1: str, el2: str) -> float:
        if el1 == "HC" and el2 == "HC":
            return 2.08
        if el1 == "HC" or el2 == "HC":
            other = el2 if el1 == "HC" else el1
            return 2.48 if other == "C" else 2.30
        if el1 == "S" or el2 == "S":
            return 2.90
        if el1 == "C" and el2 == "C":
            return 3.05
        if el1 == "C" or el2 == "C":
            return 2.82
        return 2.45

    def _build_nonbond_candidates(self) -> None:
        sym = self.model.sym
        pres = self.model.protein_residues
        ss_set = set()
        for i1, i2 in self.model.disulfide_pairs:
            ss_set.add((i1, i2))
            ss_set.add((i2, i1))

        nterm_indices: set[int] = set()
        seen_chains: set[str] = set()
        for idx, rg in enumerate(pres):
            if rg.chain not in seen_chains:
                seen_chains.add(rg.chain)
                nterm_indices.add(idx)

        psites = []
        for idx, rg in enumerate(pres):
            for an in rg.heavy_names:
                coords = [c for c in (rg.get_heavy_xyz(an, k) for k in range(rg.K)) if c is not None]
                if coords:
                    el = rg.raw_alts[an][next(iter(rg.raw_alts[an]))].elem
                    psites.append((idx, an, el, coords))
            for hn in rg.h_names:
                pn = rg.h_parent.get(hn)
                if not pn or pn not in rg.raw_alts:
                    continue
                if rg.raw_alts[pn][next(iter(rg.raw_alts[pn]))].elem != "C":
                    continue
                coords = [c for c in (rg.get_heavy_xyz(hn, k) for k in range(rg.K)) if c is not None]
                if coords:
                    psites.append((idx, hn, "HC", coords))

        wres = self.model.water_residues
        wsites = []
        for w_idx, wr in enumerate(wres):
            if not wr.heavy_names:
                continue
            an = wr.heavy_names[0]
            coords = [c for c in (wr.get_heavy_xyz(an, k) for k in range(wr.K)) if c is not None]
            if coords:
                wsites.append((w_idx, an, coords))

        cell_sz = 3.2
        p_grid: dict[tuple[int, int, int], set[int]] = defaultdict(set)

        def add_site_to_grid(grid, site_id: int, coord_list) -> None:
            if not sym.enabled:
                for x, y, z in coord_list:
                    grid[(int(math.floor(x / cell_sz)), int(math.floor(y / cell_sz)), int(math.floor(z / cell_sz)))].add(site_id)
                return
            fa = min(0.45, 3.3 / max(3.5, sym.orth[0][0]))
            fb = min(0.45, 3.3 / max(3.5, sym.orth[1][1]))
            fc = min(0.45, 3.3 / max(3.5, sym.orth[2][2]))
            for xyz in coord_list:
                fx, fy, fz = sym.to_frac(xyz)
                for r0, r1_op, r2_op, t in sym.ops:
                    gx = (r0[0] * fx + r0[1] * fy + r0[2] * fz + t[0]) % 1.0
                    gy = (r1_op[0] * fx + r1_op[1] * fy + r1_op[2] * fz + t[1]) % 1.0
                    gz = (r2_op[0] * fx + r2_op[1] * fy + r2_op[2] * fz + t[2]) % 1.0
                    xs = [gx] + ([gx + 1.0] if gx < fa else ([gx - 1.0] if gx > 1.0 - fa else []))
                    ys = [gy] + ([gy + 1.0] if gy < fb else ([gy - 1.0] if gy > 1.0 - fb else []))
                    zs = [gz] + ([gz + 1.0] if gz < fc else ([gz - 1.0] if gz > 1.0 - fc else []))
                    for ux in xs:
                        for uy in ys:
                            for uz in zs:
                                cx, cy, cz = sym.to_cart((ux, uy, uz))
                                grid[(int(math.floor(cx / cell_sz)), int(math.floor(cy / cell_sz)), int(math.floor(cz / cell_sz)))].add(site_id)

        def query_grid(grid, coord_list) -> set[int]:
            cand: set[int] = set()
            for xyz in coord_list:
                if sym.enabled:
                    fx, fy, fz = sym.to_frac(xyz)
                    cx, cy, cz = sym.to_cart((fx % 1.0, fy % 1.0, fz % 1.0))
                else:
                    cx, cy, cz = xyz
                ix, iy, iz = int(math.floor(cx / cell_sz)), int(math.floor(cy / cell_sz)), int(math.floor(cz / cell_sz))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            s = grid.get((ix + dx, iy + dy, iz + dz))
                            if s:
                                cand.update(s)
            return cand

        for a_i, (_, _, _, c1_list) in enumerate(psites):
            add_site_to_grid(p_grid, a_i, c1_list)

        for a_i in range(len(psites)):
            i1, an1, el1, c1_list = psites[a_i]
            r1 = pres[i1]
            for b_i in sorted(query_grid(p_grid, c1_list)):
                if b_i < a_i:
                    continue
                i2, an2, el2, c2_list = psites[b_i]
                r2 = pres[i2]
                same_asu_allowed = True
                if i1 == i2:
                    same_asu_allowed = False
                elif r1.chain == r2.chain and abs(r1.resseq - r2.resseq) == 1:
                    if el1 == "HC" or el2 == "HC":
                        same_asu_allowed = False
                    else:
                        lo_an = an1 if r1.resseq < r2.resseq else an2
                        hi_an = an2 if r1.resseq < r2.resseq else an1
                        if lo_an in ("C", "O", "CA", "CB") and hi_an in ("N", "CA", "C", "CB", "CD", "CG"):
                            same_asu_allowed = False
                elif (i1, i2) in ss_set and (an1 in ("SG", "CB", "CA") or an1.startswith("HB")) and (an2 in ("SG", "CB", "CA") or an2.startswith("HB")):
                    same_asu_allowed = False

                d_cut = self._prot_dcut(el1, el2)
                if any(sym.min_sym_dist(p, q, allow_same_asu=same_asu_allowed)[0] < d_cut for p in c1_list for q in c2_list):
                    self.prot_nb_pairs.append((i1, an1, i2, an2, d_cut, same_asu_allowed))

        w_grid: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        for a_w, (_, _, wc_list) in enumerate(wsites):
            add_site_to_grid(w_grid, a_w, wc_list)

        for a_w, (w_idx, wan, wc_list) in enumerate(wsites):
            for b_i in sorted(query_grid(p_grid, wc_list)):
                i1, an1, el1, c1_list = psites[b_i]
                d_cut = 2.82 if el1 == "C" else (2.20 if el1 == "HC" else 2.41)
                r1 = pres[i1]
                sp2_nh_children = []
                if el1 == "N" and an1 not in ("NZ",) and not (i1 in nterm_indices and an1 == "N"):
                    sp2_nh_children = [hn for hn, pn in r1.h_parent.items() if pn == an1]
                scan_cut = 2.72 if sp2_nh_children else d_cut
                if any(sym.min_sym_dist(p, q, allow_same_asu=True)[0] < scan_cut for p in wc_list for q in c1_list):
                    self.wat_prot_pairs.append((w_idx, wan, i1, an1, d_cut, tuple(sp2_nh_children)))

            for b_w in sorted(query_grid(w_grid, wc_list)):
                if b_w <= a_w:
                    continue
                w2, wan2, wc2 = wsites[b_w]
                d_cut = 2.35
                if any(sym.min_sym_dist(p, q, allow_same_asu=True)[0] < d_cut for p in wc_list for q in wc2):
                    self.wat_wat_pairs.append((w_idx, wan, w2, wan2, d_cut))

    def residue_intra_slot_energy(self, r_idx: int, k: int) -> tuple[float, float, float, float]:
        rg = self.model.protein_residues[r_idx]
        rn, ch, rs = rg.resname, rg.chain, rg.resseq
        e_bond = e_ang = e_chir = e_plane = 0.0

        for a1, a2, idl, sig in COMMON_BB_BONDS + SIDECHAIN_BONDS.get(rn, []):
            p1, p2 = rg.get_heavy_xyz(a1, k), rg.get_heavy_xyz(a2, k)
            if p1 is None or p2 is None:
                continue
            ov = self.geo_bonds.get(((ch, rs, a1), (ch, rs, a2)))
            if ov is not None:
                idl, sig = ov
            z = (dist3(p1, p2) - idl) / sig
            e_bond += z * z

        ang_list = list(COMMON_BB_ANGLES) + list(SIDECHAIN_ANGLES.get(rn, []))
        if rn == "GLY":
            ang_list = [x for x in ang_list if not (x[0] == "N" and x[1] == "CA" and x[2] == "C" and x[3] == 111.2)]
        for a1, a2, a3, idl, sig in ang_list:
            p1, p2, p3 = rg.get_heavy_xyz(a1, k), rg.get_heavy_xyz(a2, k), rg.get_heavy_xyz(a3, k)
            if p1 is None or p2 is None or p3 is None:
                continue
            ov = self.geo_angles.get(((ch, rs, a1), (ch, rs, a2), (ch, rs, a3)))
            if ov is not None:
                idl, sig = ov
            z = (angle_deg(p1, p2, p3) - idl) / sig
            e_ang += z * z

        if rn != "GLY":
            ca, n, c, cb = rg.get_heavy_xyz("CA", k), rg.get_heavy_xyz("N", k), rg.get_heavy_xyz("C", k), rg.get_heavy_xyz("CB", k)
            if ca and n and c and cb:
                v_idl = 2.68 if rn == "PRO" else 2.52
                z = (chiral_vol(ca, n, c, cb) - v_idl) / 0.20
                e_chir += z * z
            if rn == "ILE" and cb:
                cg1, cg2 = rg.get_heavy_xyz("CG1", k), rg.get_heavy_xyz("CG2", k)
                if ca and cg1 and cg2:
                    e_chir += ((chiral_vol(cb, ca, cg1, cg2) - 2.61) / 0.20) ** 2
            elif rn == "THR" and cb:
                og1, cg2 = rg.get_heavy_xyz("OG1", k), rg.get_heavy_xyz("CG2", k)
                if ca and og1 and cg2:
                    e_chir += ((chiral_vol(cb, ca, og1, cg2) - 2.52) / 0.20) ** 2
            elif rn == "VAL" and cb:
                cg1, cg2 = rg.get_heavy_xyz("CG1", k), rg.get_heavy_xyz("CG2", k)
                if ca and cg1 and cg2:
                    e_chir += ((chiral_vol(cb, ca, cg1, cg2) - (-2.62)) / 0.20) ** 2
            elif rn == "LEU" and cb:
                cg, cd1, cd2 = rg.get_heavy_xyz("CG", k), rg.get_heavy_xyz("CD1", k), rg.get_heavy_xyz("CD2", k)
                if cg and cd1 and cd2:
                    e_chir += ((chiral_vol(cg, cb, cd1, cd2) - (-2.60)) / 0.20) ** 2

        if rn in ("ASP", "ASN"):
            cb, cg = rg.get_heavy_xyz("CB", k), rg.get_heavy_xyz("CG", k)
            o1, o2 = rg.get_heavy_xyz("OD1", k), rg.get_heavy_xyz("OD2" if rn == "ASP" else "ND2", k)
            if cb and cg and o1 and o2:
                e_plane += (out_of_plane_dist(cg, cb, o1, o2) / 0.025) ** 2
        elif rn in ("GLU", "GLN"):
            cg, cd = rg.get_heavy_xyz("CG", k), rg.get_heavy_xyz("CD", k)
            o1, o2 = rg.get_heavy_xyz("OE1", k), rg.get_heavy_xyz("OE2" if rn == "GLU" else "NE2", k)
            if cg and cd and o1 and o2:
                e_plane += (out_of_plane_dist(cd, cg, o1, o2) / 0.025) ** 2
        elif rn == "ARG":
            ne, cz = rg.get_heavy_xyz("NE", k), rg.get_heavy_xyz("CZ", k)
            nh1, nh2 = rg.get_heavy_xyz("NH1", k), rg.get_heavy_xyz("NH2", k)
            if ne and cz and nh1 and nh2:
                e_plane += (out_of_plane_dist(cz, ne, nh1, nh2) / 0.025) ** 2

        return e_bond, e_ang, e_chir, e_plane

    def peptide_pair_energy(self, r_idx1: int, k1: int, r_idx2: int, k2: int) -> tuple[float, float, float, float, float, int]:
        r1 = self.model.protein_residues[r_idx1]
        r2 = self.model.protein_residues[r_idx2]
        if r1.chain != r2.chain or r2.resseq != r1.resseq + 1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0
        c1, n2 = r1.get_heavy_xyz("C", k1), r2.get_heavy_xyz("N", k2)
        if c1 is None or n2 is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0
        d_cn = dist3(c1, n2)
        if d_cn > 3.00:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0

        rn2 = r2.resname
        cn_idl = 1.341 if rn2 == "PRO" else 1.329
        cn_sig = 0.016
        ov = self.geo_bonds.get(((r1.chain, r1.resseq, "C"), (r2.chain, r2.resseq, "N")))
        if ov is not None:
            cn_idl, cn_sig = ov
        e_bond = ((d_cn - cn_idl) / cn_sig) ** 2

        e_ang = 0.0
        ca1, o1, ca2 = r1.get_heavy_xyz("CA", k1), r1.get_heavy_xyz("O", k1), r2.get_heavy_xyz("CA", k2)
        if ca1 is not None:
            idl, sig = (116.9, 2.0) if rn2 == "PRO" else (116.2, 2.0)
            ov = self.geo_angles.get(((r1.chain, r1.resseq, "CA"), (r1.chain, r1.resseq, "C"), (r2.chain, r2.resseq, "N")))
            if ov is not None:
                idl, sig = ov
            e_ang += ((angle_deg(ca1, c1, n2) - idl) / sig) ** 2
        if o1 is not None:
            idl, sig = (122.0, 1.8) if rn2 == "PRO" else (123.0, 1.8)
            ov = self.geo_angles.get(((r1.chain, r1.resseq, "O"), (r1.chain, r1.resseq, "C"), (r2.chain, r2.resseq, "N")))
            if ov is not None:
                idl, sig = ov
            e_ang += ((angle_deg(o1, c1, n2) - idl) / sig) ** 2
        if ca2 is not None:
            idl, sig = (122.6, 2.0) if rn2 == "PRO" else ((120.6, 2.0) if rn2 == "GLY" else (121.7, 2.0))
            ov = self.geo_angles.get(((r1.chain, r1.resseq, "C"), (r2.chain, r2.resseq, "N"), (r2.chain, r2.resseq, "CA")))
            if ov is not None:
                idl, sig = ov
            e_ang += ((angle_deg(c1, n2, ca2) - idl) / sig) ** 2
        if rn2 == "PRO":
            cd2 = r2.get_heavy_xyz("CD", k2)
            if cd2 is not None:
                e_ang += ((angle_deg(c1, n2, cd2) - 125.0) / 2.2) ** 2

        e_omega = (wrap_deg_180(dihedral_deg(ca1, c1, n2, ca2) - 180.0) / 5.0) ** 2 if (ca1 is not None and ca2 is not None) else 0.0
        e_plane = (out_of_plane_dist(c1, ca1, o1, n2) / 0.025) ** 2 if (ca1 is not None and o1 is not None) else 0.0
        geom_sum = e_bond + e_ang + e_omega + e_plane
        return geom_sum - self.pep_link_bonus, e_bond, e_ang, e_omega, e_plane, 1

    def disulfide_pair_energy(self, i1: int, k1: int, i2: int, k2: int) -> tuple[float, float, int]:
        r1, r2 = self.model.protein_residues[i1], self.model.protein_residues[i2]
        sg1, sg2 = r1.get_heavy_xyz("SG", k1), r2.get_heavy_xyz("SG", k2)
        if sg1 is None or sg2 is None:
            return 0.0, 0.0, 0
        d = dist3(sg1, sg2)
        if d > 3.05:
            return 0.0, 0.0, 0
        e_ss = ((d - 2.038) / 0.020) ** 2
        cb1, cb2 = r1.get_heavy_xyz("CB", k1), r2.get_heavy_xyz("CB", k2)
        if cb1 is not None:
            e_ss += ((angle_deg(cb1, sg1, sg2) - 104.2) / 2.5) ** 2
        if cb2 is not None:
            e_ss += ((angle_deg(sg1, sg2, cb2) - 104.2) / 2.5) ** 2
        return e_ss - self.ss_link_bonus, e_ss, 1

    def count_skip_link_vetoes(self) -> int:
        pres = self.model.protein_residues
        vetoes = 0
        for L in self.model.protein_alphabet:
            prev_r = None
            for rg in pres:
                if L in rg.slot_letters:
                    if prev_r is not None and prev_r.chain == rg.chain and rg.resseq > prev_r.resseq + 1:
                        c1 = prev_r.get_heavy_xyz_by_letter("C", L)
                        n2 = rg.get_heavy_xyz_by_letter("N", L)
                        if c1 is not None and n2 is not None and dist3(c1, n2) < self.skip_link_cutoff:
                            vetoes += 1
                    prev_r = rg
        return vetoes

    def skip_link_penalty_for_letters(self, letters=None) -> float:
        pres = self.model.protein_residues
        lets = self.model.protein_alphabet if letters is None else letters
        hard_cut = self.skip_link_cutoff
        soft_cut = hard_cut + 0.20
        pen = 0.0
        for L in lets:
            prev_r = None
            for rg in pres:
                if L in rg.slot_letters:
                    if prev_r is not None and prev_r.chain == rg.chain and rg.resseq > prev_r.resseq + 1:
                        c1 = prev_r.get_heavy_xyz_by_letter("C", L)
                        n2 = rg.get_heavy_xyz_by_letter("N", L)
                        if c1 is not None and n2 is not None:
                            d = dist3(c1, n2)
                            if d < hard_cut:
                                pen += 50000.0 + 1000.0 * (hard_cut - d) ** 2
                            elif d < soft_cut:
                                pen += 25.0 * ((soft_cut - d) / 0.20) ** 2
                    prev_r = rg
        return pen

    def _wat_prot_clash_z2(self, p_wat, r1: ResidueGroup, an1: str, k1: int, d_cut: float, sp2_nh_children) -> float:
        q = r1.get_heavy_xyz(an1, k1)
        if not q:
            return 0.0
        d, op_flag = self.model.sym.min_sym_dist(p_wat, q, allow_same_asu=True)
        eff_cut = d_cut
        if sp2_nh_children and op_flag == 0 and d < 2.68 and dist3(p_wat, q) < 2.68:
            vx, vy, vz = p_wat[0] - q[0], p_wat[1] - q[1], p_wat[2] - q[2]
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vn > 1e-6:
                max_cos = -1.0
                has_h = False
                for hn in sp2_nh_children:
                    hp = r1.get_heavy_xyz(hn, k1)
                    if hp:
                        has_h = True
                        hx, hy, hz = hp[0] - q[0], hp[1] - q[1], hp[2] - q[2]
                        hn_len = math.sqrt(hx * hx + hy * hy + hz * hz)
                        if hn_len > 1e-6:
                            cs = (vx * hx + vy * hy + vz * hz) / (vn * hn_len)
                            if cs > max_cos:
                                max_cos = cs
                if has_h and max_cos < 0.68:
                    eff_cut = 2.68
        if d < eff_cut:
            return ((eff_cut - d) / 0.10) ** 2
        return 0.0

    def evaluate_protein_clashes(self, include_waters: bool = False) -> float:
        sym = self.model.sym
        pres = self.model.protein_residues
        e_clash = 0.0
        for i1, an1, i2, an2, d_cut, same_asu_ok in self.prot_nb_pairs:
            r1, r2 = pres[i1], pres[i2]
            allow_asu = False if i1 == i2 else same_asu_ok
            for k1, L1 in enumerate(r1.slot_letters):
                p = r1.get_heavy_xyz(an1, k1)
                if not p:
                    continue
                q1_occ = r1.get_occ(an1, k1)
                for k2, L2 in enumerate(r2.slot_letters):
                    if not (L1 == "" or L2 == "" or L1 == L2 or (q1_occ + r2.get_occ(an2, k2) >= 0.995)):
                        continue
                    q = r2.get_heavy_xyz(an2, k2)
                    if q:
                        d, _ = sym.min_sym_dist(p, q, allow_same_asu=allow_asu)
                        if d < d_cut:
                            e_clash += self.w_clash * ((d_cut - d) / 0.10) ** 2

        if include_waters:
            wres = self.model.water_residues
            for w_idx, wan, i1, an1, d_cut, sp2_nh in self.wat_prot_pairs:
                wr, r1 = wres[w_idx], pres[i1]
                for kw, Lw in enumerate(wr.slot_letters):
                    p = wr.get_heavy_xyz(wan, kw)
                    if not p:
                        continue
                    qw = wr.get_occ(wan, kw)
                    for k1, L1 in enumerate(r1.slot_letters):
                        if not (Lw == "" or L1 == "" or Lw == L1 or (qw + r1.get_occ(an1, k1) >= 0.995)):
                            continue
                        z2 = self._wat_prot_clash_z2(p, r1, an1, k1, d_cut, sp2_nh)
                        if z2 > 0.0:
                            e_clash += 0.5 * self.w_clash * z2
        return e_clash

    def total_energy_breakdown(self) -> dict[str, Any]:
        pres = self.model.protein_residues
        tot_bond = tot_ang = tot_chir = tot_plane = tot_omega = tot_ss = 0.0
        pep_links = ss_links = 0

        for idx, rg in enumerate(pres):
            for k in range(rg.K):
                eb, ea, ec, ep = self.residue_intra_slot_energy(idx, k)
                tot_bond += eb
                tot_ang += ea
                tot_chir += ec
                tot_plane += ep

        for idx in range(len(pres) - 1):
            r1, r2 = pres[idx], pres[idx + 1]
            if r1.chain != r2.chain or r2.resseq != r1.resseq + 1:
                continue
            for k1, L in enumerate(r1.slot_letters):
                if L in r2.slot_letters:
                    k2 = r2.slot_letters.index(L)
                    _, eb, ea, ew, ep, lnk = self.peptide_pair_energy(idx, k1, idx + 1, k2)
                    tot_bond += eb
                    tot_ang += ea
                    tot_omega += ew
                    tot_plane += ep
                    pep_links += lnk

        for i1, i2 in self.model.disulfide_pairs:
            r1, r2 = pres[i1], pres[i2]
            for k1, L in enumerate(r1.slot_letters):
                if L in r2.slot_letters:
                    k2 = r2.slot_letters.index(L)
                    _, ess, lnk = self.disulfide_pair_energy(i1, k1, i2, k2)
                    tot_ss += ess
                    ss_links += lnk

        e_clash = self.evaluate_protein_clashes(include_waters=False)
        vetoes = self.count_skip_link_vetoes()
        geom_plus_clash = tot_bond + tot_ang + tot_chir + tot_plane + tot_omega + tot_ss + e_clash
        total = geom_plus_clash - pep_links * self.pep_link_bonus - ss_links * self.ss_link_bonus + vetoes * 1e9
        return {
            "total": total,
            "geom_plus_clash": geom_plus_clash,
            "bond_z2": tot_bond,
            "angle_z2": tot_ang,
            "omega_z2": tot_omega,
            "chiral_z2": tot_chir,
            "plane_z2": tot_plane,
            "ss_z2": tot_ss,
            "clash": e_clash,
            "pep_links": pep_links,
            "ss_links": ss_links,
            "skip_link_vetoes": vetoes,
        }


class AutoGinnOptimizer:
    """Coordinate-descent combinatorial untangler over subtrees, disulfides, segments, and waters."""

    def __init__(self, model: StructureModel, evaluator: EnergyEvaluator, verbose: bool = True):
        self.model = model
        self.ev = evaluator
        self.verbose = verbose
        self.moves_log: list[str] = []
        self.uniform_K = all(
            len(rg.slot_letters) == len(self.model.protein_alphabet)
            for rg in self.model.protein_residues
        )
        self.res_nb_ids: dict[int, list[int]] = defaultdict(list)
        for item_id, (i1, _, i2, _, _, _) in enumerate(self.ev.prot_nb_pairs):
            self.res_nb_ids[i1].append(item_id)
            if i2 != i1:
                self.res_nb_ids[i2].append(item_id)
        self.ss_by_res: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for i1, i2 in self.model.disulfide_pairs:
            self.ss_by_res[i1].append((i1, i2))
            self.ss_by_res[i2].append((i1, i2))

        self.intra_cache: dict[int, float] = {}
        self.pep_cache: dict[int, Any] = {}
        self.ss_cache: dict[tuple[int, int], Any] = {}
        self.raw_nb_cache: dict[int, list[list[float]]] = {}
        self.always_nb_floor: dict[int, float] = {}
        self._init_raw_nb_cache()
        self.invalidate_residues(range(len(self.model.protein_residues)))

    def _init_raw_nb_cache(self) -> None:
        pres = self.model.protein_residues
        sym = self.ev.model.sym
        for item_id, (i1, an1, i2, an2, d_cut, same_asu_ok) in enumerate(self.ev.prot_nb_pairs):
            r1, r2 = pres[i1], pres[i2]
            c1, o1 = [None] * r1.K, [0.0] * r1.K
            for a_pl in r1.raw_alts.get(an1, {}).values():
                c1[a_pl.orig_k] = a_pl.xyz
                o1[a_pl.orig_k] = a_pl.occ
            c2, o2 = [None] * r2.K, [0.0] * r2.K
            for a_pl in r2.raw_alts.get(an2, {}).values():
                c2[a_pl.orig_k] = a_pl.xyz
                o2[a_pl.orig_k] = a_pl.occ
            allow_asu = False if i1 == i2 else same_asu_ok
            tbl = [[0.0] * r2.K for _ in range(r1.K)]
            flr = 0.0
            for ok1, p in enumerate(c1):
                if p is None:
                    continue
                row = tbl[ok1]
                for ok2, q in enumerate(c2):
                    if q is not None:
                        d, _ = sym.min_sym_dist(p, q, allow_same_asu=allow_asu)
                        if d < d_cut:
                            en = self.ev.w_clash * ((d_cut - d) / 0.10) ** 2
                            if o1[ok1] + o2[ok2] >= 0.995:
                                flr += en
                            else:
                                row[ok2] = en
            self.raw_nb_cache[item_id] = tbl
            self.always_nb_floor[item_id] = flr

    def invalidate_residues(self, res_indices, update_pep: bool = True) -> None:
        pres = self.model.protein_residues
        rset = res_indices if isinstance(res_indices, set) else set(res_indices)
        if not rset:
            return
        for idx in rset:
            rg = pres[idx]
            self.intra_cache[idx] = sum(sum(self.ev.residue_intra_slot_energy(idx, k)) for k in range(rg.K))

        if update_pep:
            juncs = set()
            for idx in rset:
                if idx > 0:
                    juncs.add(idx - 1)
                if idx < len(pres) - 1:
                    juncs.add(idx)
            for j in juncs:
                r1, r2 = pres[j], pres[j + 1]
                if r1.chain != r2.chain or r2.resseq != r1.resseq + 1:
                    self.pep_cache[j] = None
                else:
                    self.pep_cache[j] = [
                        [self.ev.peptide_pair_energy(j, k1, j + 1, k2)[0] for k2 in range(r2.K)]
                        for k1 in range(r1.K)
                    ]

        ss_to_upd = {pair for idx in rset for pair in self.ss_by_res[idx]}
        for i1, i2 in ss_to_upd:
            r1, r2 = pres[i1], pres[i2]
            self.ss_cache[(i1, i2)] = [
                [self.ev.disulfide_pair_energy(i1, k1, i2, k2)[0] for k2 in range(r2.K)]
                for k1 in range(r1.K)
            ]

    def subset_energy(self, res_indices, check_letters=None, only_letters=None) -> float:
        pres = self.model.protein_residues
        rset = res_indices if isinstance(res_indices, set) else set(res_indices)
        score = 0.0
        if not self.uniform_K:
            score += self.ev.skip_link_penalty_for_letters(check_letters)

        for idx in rset:
            score += self.intra_cache[idx]

        lmaps = [{L: k for k, L in enumerate(r.slot_letters)} for r in pres]
        juncs = set()
        for idx in rset:
            if idx > 0:
                juncs.add(idx - 1)
            if idx < len(pres) - 1:
                juncs.add(idx)
        for j in juncs:
            ptbl = self.pep_cache.get(j)
            if ptbl is None:
                continue
            lm1, lm2 = lmaps[j], lmaps[j + 1]
            lets = only_letters if only_letters is not None else lm1.keys()
            for L in lets:
                k1, k2 = lm1.get(L), lm2.get(L)
                if k1 is not None and k2 is not None:
                    score += ptbl[k1][k2]

        for pair in {p for idx in rset for p in self.ss_by_res[idx]}:
            i1, i2 = pair
            stbl = self.ss_cache[pair]
            lm1, lm2 = lmaps[i1], lmaps[i2]
            lets = only_letters if only_letters is not None else lm1.keys()
            for L in lets:
                k1, k2 = lm1.get(L), lm2.get(L)
                if k1 is not None and k2 is not None:
                    score += stbl[k1][k2]

        nb_seen: set[int] = set()
        for idx in rset:
            for item_id in self.res_nb_ids[idx]:
                if item_id in nb_seen:
                    continue
                nb_seen.add(item_id)
                i1, an1, i2, an2, _, _ = self.ev.prot_nb_pairs[item_id]
                ntbl = self.raw_nb_cache[item_id]
                if only_letters is None:
                    score += self.always_nb_floor[item_id]
                r1 = pres[i1]
                if i1 == i2:
                    ks = [lmaps[i1][L] for L in only_letters if L in lmaps[i1]] if only_letters is not None else range(r1.K)
                    for k in ks:
                        ok1, ok2 = r1.get_orig_k(an1, k), r1.get_orig_k(an2, k)
                        if ok1 is not None and ok2 is not None:
                            score += ntbl[ok1][ok2]
                else:
                    r2 = pres[i2]
                    lm1, lm2 = lmaps[i1], lmaps[i2]
                    lets = only_letters if only_letters is not None else lm1.keys()
                    for L in lets:
                        k1, k2 = lm1.get(L), lm2.get(L)
                        if k1 is not None and k2 is not None:
                            ok1, ok2 = r1.get_orig_k(an1, k1), r2.get_orig_k(an2, k2)
                            if ok1 is not None and ok2 is not None:
                                score += ntbl[ok1][ok2]
        return score

    def _solve_intra_subtree(self, r_idx: int, node_names: list[str], label: str) -> float:
        rg = self.model.protein_residues[r_idx]
        K = rg.K
        if K <= 1:
            return 0.0
        valid_nodes = [nd for nd in node_names if nd in rg.nodes]
        if not valid_nodes:
            return 0.0

        base_e = self.subset_energy([r_idx])
        saved = {nd: list(rg.nodes[nd]) for nd in valid_nodes}
        touches_bb = any(nd in ("N", "CA", "C", "O") for nd in valid_nodes)
        touches_ss = bool(self.ss_by_res[r_idx]) and any(nd in ("CB", "SG") for nd in valid_nodes)

        cost_mat = [[0.0] * K for _ in range(K)]
        pres = self.model.protein_residues
        r_prev = pres[r_idx - 1] if (touches_bb and r_idx > 0) else None
        r_next = pres[r_idx + 1] if (touches_bb and r_idx < len(pres) - 1) else None

        for src_m in range(K):
            for nd in valid_nodes:
                rg.nodes[nd] = [saved[nd][src_m]] * K
            for k in range(K):
                L = rg.slot_letters[k]
                c_val = sum(self.ev.residue_intra_slot_energy(r_idx, k))
                if r_prev is not None and L in r_prev.slot_letters:
                    c_val += self.ev.peptide_pair_energy(r_idx - 1, r_prev.slot_letters.index(L), r_idx, k)[0]
                if r_next is not None and L in r_next.slot_letters:
                    c_val += self.ev.peptide_pair_energy(r_idx, k, r_idx + 1, r_next.slot_letters.index(L))[0]
                if touches_ss:
                    for i1, i2 in self.ss_by_res[r_idx]:
                        other_idx = i2 if i1 == r_idx else i1
                        ro = pres[other_idx]
                        if L in ro.slot_letters:
                            ko = ro.slot_letters.index(L)
                            c_val += self.ev.disulfide_pair_energy(r_idx, k, other_idx, ko)[0] if i1 == r_idx else self.ev.disulfide_pair_energy(other_idx, ko, r_idx, k)[0]
                cost_mat[k][src_m] = c_val

        for nd in valid_nodes:
            rg.nodes[nd] = list(saved[nd])

        rows, cols = linear_sum_assignment_pure(cost_mat)
        perm = [0] * K
        for r_i, c_i in zip(rows, cols):
            perm[r_i] = c_i
        if all(perm[k] == k for k in range(K)):
            return 0.0

        rg.permute_nodes(valid_nodes, perm)
        self.invalidate_residues([r_idx], update_pep=touches_bb)
        new_e = self.subset_energy([r_idx])
        if new_e + 1e-4 < base_e:
            gain = base_e - new_e
            self.moves_log.append(f"intra {rg.chain}:{rg.resname}{rg.resseq}:{label} dE={-gain:.2f}")
            return gain

        for nd in valid_nodes:
            rg.nodes[nd] = list(saved[nd])
        self.invalidate_residues([r_idx], update_pep=touches_bb)
        return 0.0

    def sweep_intra_residues(self) -> float:
        total_gain = 0.0
        for idx, rg in enumerate(self.model.protein_residues):
            if rg.K <= 1:
                continue
            rn = rg.resname
            candidates = [(["O"], "O"), (["OXT"], "OXT"), (["C", "O", "OXT"], "CO"), (["N"], "N")]
            if rn != "PRO":
                sc_all = [nd for nd in rg.nodes if nd not in ("N", "CA", "C", "O", "OXT")]
                if sc_all:
                    candidates.append((sc_all, "SC_ALL"))
                    candidates.append((sc_all + ["C", "O", "OXT"], "CA_DOWN"))
            for st in SIDECHAIN_SUBTREES.get(rn, []):
                candidates.append((st, "+".join(st)))
            for node_list, lbl in candidates:
                total_gain += self._solve_intra_subtree(idx, node_list, lbl)
        return total_gain

    def sweep_residue_letter_matching(self) -> float:
        total_gain = 0.0
        pres = self.model.protein_residues
        alphabet = self.model.protein_alphabet
        if len(alphabet) <= 1:
            return 0.0

        order = list(range(len(pres))) + list(range(len(pres) - 1, -1, -1))
        for idx in order:
            rg = pres[idx]
            K = rg.K
            if K <= 1:
                continue
            old_letters = list(rg.slot_letters)
            r_prev = pres[idx - 1] if idx > 0 else None
            r_next = pres[idx + 1] if idx < len(pres) - 1 else None
            ptbl_prev = self.pep_cache.get(idx - 1) if idx > 0 else None
            ptbl_next = self.pep_cache.get(idx) if idx < len(pres) - 1 else None

            up_anchor, dn_anchor = {}, {}
            if not self.uniform_K:
                for L in alphabet:
                    for j in range(idx - 1, -1, -1):
                        if pres[j].chain != rg.chain:
                            break
                        if L in pres[j].slot_letters:
                            if pres[j].resseq < rg.resseq - 1:
                                up_anchor[L] = pres[j].get_heavy_xyz_by_letter("C", L)
                            break
                    for j in range(idx + 1, len(pres)):
                        if pres[j].chain != rg.chain:
                            break
                        if L in pres[j].slot_letters:
                            if pres[j].resseq > rg.resseq + 1:
                                dn_anchor[L] = pres[j].get_heavy_xyz_by_letter("N", L)
                            break

            cand_letters = list(old_letters)
            cost_mat = [[0.0] * K for _ in range(K)]
            for k in range(K):
                n_xyz, c_xyz = rg.get_heavy_xyz("N", k), rg.get_heavy_xyz("C", k)
                for m_i, L in enumerate(cand_letters):
                    if L in up_anchor and up_anchor[L] is not None and n_xyz is not None and dist3(up_anchor[L], n_xyz) < self.ev.skip_link_cutoff:
                        cost_mat[k][m_i] = 1e8
                        continue
                    if L in dn_anchor and dn_anchor[L] is not None and c_xyz is not None and dist3(c_xyz, dn_anchor[L]) < self.ev.skip_link_cutoff:
                        cost_mat[k][m_i] = 1e8
                        continue
                    c_val = 0.0
                    if ptbl_prev is not None:
                        c_val += ptbl_prev[r_prev.slot_letters.index(L)][k] if L in r_prev.slot_letters else 500.0
                    if ptbl_next is not None:
                        c_val += ptbl_next[k][r_next.slot_letters.index(L)] if L in r_next.slot_letters else 500.0
                    for pair in self.ss_by_res[idx]:
                        i1, i2 = pair
                        stbl = self.ss_cache[pair]
                        ro = pres[i2 if i1 == idx else i1]
                        if L in ro.slot_letters:
                            ko = ro.slot_letters.index(L)
                            c_val += stbl[k][ko] if i1 == idx else stbl[ko][k]
                        else:
                            c_val += 500.0
                    for item_id in self.res_nb_ids[idx]:
                        i1, an1, i2, an2, _, _ = self.ev.prot_nb_pairs[item_id]
                        if i1 == i2:
                            continue
                        ntbl = self.raw_nb_cache[item_id]
                        if i1 == idx:
                            ro = pres[i2]
                            if L in ro.slot_letters:
                                ok1, ok2 = rg.get_orig_k(an1, k), ro.get_orig_k(an2, ro.slot_letters.index(L))
                                if ok1 is not None and ok2 is not None:
                                    c_val += ntbl[ok1][ok2]
                        else:
                            ro = pres[i1]
                            if L in ro.slot_letters:
                                ok1, ok2 = ro.get_orig_k(an1, ro.slot_letters.index(L)), rg.get_orig_k(an2, k)
                                if ok1 is not None and ok2 is not None:
                                    c_val += ntbl[ok1][ok2]
                    if L != old_letters[k]:
                        c_val += 1e-6
                    cost_mat[k][m_i] = c_val

            rows, cols = linear_sum_assignment_pure(cost_mat)
            new_letters = list(old_letters)
            for r_i, c_i in zip(rows, cols):
                new_letters[r_i] = cand_letters[c_i]
            if new_letters == old_letters:
                continue

            changed_lets = {a for a, b in zip(old_letters, new_letters) if a != b} | {b for a, b in zip(old_letters, new_letters) if a != b}

            def _local_link_counts():
                np_c = (len(set(r_prev.slot_letters) & set(rg.slot_letters)) if (r_prev is not None and r_prev.chain == rg.chain and r_prev.resseq == rg.resseq - 1) else 0)
                np_c += (len(set(rg.slot_letters) & set(r_next.slot_letters)) if (r_next is not None and r_next.chain == rg.chain and r_next.resseq == rg.resseq + 1) else 0)
                ns_c = sum(len(set(rg.slot_letters) & set(pres[i2 if i1 == idx else i1].slot_letters)) for i1, i2 in self.ss_by_res[idx])
                return np_c, ns_c

            old_np, old_ns = _local_link_counts()
            base_local = self.subset_energy([idx], check_letters=changed_lets)
            rg.slot_letters = new_letters
            new_np, new_ns = _local_link_counts()
            new_local = self.subset_energy([idx], check_letters=changed_lets)
            if new_np >= old_np and new_ns >= old_ns and new_local + 1e-4 < base_local:
                gain = base_local - new_local
                total_gain += gain
                self.moves_log.append(f"res_letters {rg.chain}:{rg.resname}{rg.resseq} {''.join(old_letters)}->{''.join(new_letters)} dE={-gain:.2f}")
            else:
                rg.slot_letters = old_letters
        return total_gain

    def _apply_interior_swap(self, i: int, L1: str, L2: str) -> bool:
        rgi = self.model.protein_residues[i]
        if L1 in rgi.slot_letters and L2 in rgi.slot_letters:
            k1, k2 = rgi.slot_letters.index(L1), rgi.slot_letters.index(L2)
            rgi.slot_letters[k1], rgi.slot_letters[k2] = L2, L1
            if rgi.resname == "CYS" and self.ss_by_res[i]:
                perm = list(range(rgi.K))
                perm[k1], perm[k2] = k2, k1
                rgi.permute_nodes(["CB", "SG"], perm)
                return True
        return False

    def sweep_two_cut_segments(self) -> float:
        pres = self.model.protein_residues
        N = len(pres)
        all_res = list(range(N))
        alphabet = self.model.protein_alphabet
        if len(alphabet) < 2:
            return 0.0

        total_gain = 0.0
        letter_pairs = [(alphabet[a_i], alphabet[b_i]) for a_i in range(len(alphabet)) for b_i in range(a_i + 1, len(alphabet))]

        if len(letter_pairs) > 15:
            strained_pairs = set()
            for j in range(N - 1):
                r1, r2 = pres[j], pres[j + 1]
                if r1.chain != r2.chain:
                    continue
                s1, s2 = set(r1.slot_letters), set(r2.slot_letters)
                if len(s1 & s2) < min(len(s1), len(s2)):
                    for L1 in s1 - s2:
                        for L2 in s2 - s1:
                            strained_pairs.add(tuple(sorted((L1, L2))))
                for k1, L1 in enumerate(r1.slot_letters):
                    if L1 in r2.slot_letters:
                        k2 = r2.slot_letters.index(L1)
                        _, eb, ea, ew, ep, lnk = self.ev.peptide_pair_energy(j, k1, j + 1, k2)
                        if lnk and (eb + ea + ew + ep) > 8.5:
                            for L2 in s1 | s2:
                                if L1 != L2:
                                    strained_pairs.add(tuple(sorted((L1, L2))))
            for item_id, (i1, an1, i2, an2, _, _) in enumerate(self.ev.prot_nb_pairs):
                if i1 == i2:
                    continue
                r1, r2 = pres[i1], pres[i2]
                ntbl = self.raw_nb_cache[item_id]
                for k1, L1 in enumerate(r1.slot_letters):
                    if L1 in r2.slot_letters:
                        k2 = r2.slot_letters.index(L1)
                        ok1, ok2 = r1.get_orig_k(an1, k1), r2.get_orig_k(an2, k2)
                        if ok1 is not None and ok2 is not None and ntbl[ok1][ok2] > 2.0:
                            for L2 in set(r1.slot_letters) | set(r2.slot_letters):
                                if L1 != L2:
                                    strained_pairs.add(tuple(sorted((L1, L2))))
            for a_i in range(min(4, len(alphabet))):
                for b_i in range(a_i + 1, min(4, len(alphabet))):
                    strained_pairs.add((alphabet[a_i], alphabet[b_i]))
            letter_pairs = sorted(strained_pairs)

        for L1, L2 in letter_pairs:
            chk = (L1, L2)
            r1_idx = 0
            while r1_idx < N:
                rg1 = pres[r1_idx]
                if not (L1 in rg1.slot_letters and L2 in rg1.slot_letters):
                    r1_idx += 1
                    continue

                base_single = self.subset_energy([r1_idx], check_letters=chk, only_letters=chk)
                s_let = list(rg1.slot_letters)
                s_nd = {nd: list(rg1.nodes[nd]) for nd in rg1.nodes}
                nd_mut = self._apply_interior_swap(r1_idx, L1, L2)
                if nd_mut:
                    self.invalidate_residues([r1_idx], update_pep=False)
                ne = self.subset_energy([r1_idx], check_letters=chk, only_letters=chk)
                if ne + 1e-3 < base_single:
                    gain = base_single - ne
                    total_gain += gain
                    base_single = ne
                    self.moves_log.append(f"seg {L1}<->{L2} {rg1.chain}:[{rg1.resseq}..{rg1.resseq}] m=(0,0) dE={-gain:.2f}")
                else:
                    rg1.slot_letters = s_let
                    if nd_mut:
                        rg1.nodes = s_nd
                        self.invalidate_residues([r1_idx], update_pep=False)

                if L1 in rg1.slot_letters and L2 in rg1.slot_letters:
                    s_nd = {nd: list(rg1.nodes[nd]) for nd in rg1.nodes}
                    k1, k2 = rg1.slot_letters.index(L1), rg1.slot_letters.index(L2)
                    perm = list(range(rg1.K))
                    perm[k1], perm[k2] = k2, k1
                    rg1.permute_nodes(["N", "CA", "C", "O", "OXT"], perm)
                    self.invalidate_residues([r1_idx])
                    ne = self.subset_energy([r1_idx], check_letters=chk, only_letters=chk)
                    if ne + 1e-3 < base_single:
                        gain = base_single - ne
                        total_gain += gain
                        self.moves_log.append(f"seg {L1}<->{L2} {rg1.chain}:[{rg1.resseq}..{rg1.resseq}] m=(2,2) dE={-gain:.2f}")
                    else:
                        rg1.nodes = s_nd
                        self.invalidate_residues([r1_idx])

                if r1_idx >= N - 1:
                    r1_idx += 1
                    continue

                accepted_multi = False
                sm_list = [0, 1] if (L1 in rg1.slot_letters and L2 in rg1.slot_letters) else [0]
                for sm in sm_list:
                    base_full = self.subset_energy(all_res, check_letters=chk, only_letters=chk)
                    saved_letters = {i: list(pres[i].slot_letters) for i in range(r1_idx, N)}
                    saved_nodes = {}
                    mut_node_res = set()

                    saved_nodes[r1_idx] = {nd: list(rg1.nodes[nd]) for nd in rg1.nodes}
                    if sm == 0:
                        if self._apply_interior_swap(r1_idx, L1, L2):
                            mut_node_res.add(r1_idx)
                            self.invalidate_residues([r1_idx], update_pep=False)
                    else:
                        k1, k2 = rg1.slot_letters.index(L1), rg1.slot_letters.index(L2)
                        perm = list(range(rg1.K))
                        perm[k1], perm[k2] = k2, k1
                        rg1.permute_nodes(["C", "O", "OXT"], perm)
                        mut_node_res.add(r1_idx)
                        self.invalidate_residues([r1_idx])

                    best_seg = None
                    best_e = base_full - 1e-3

                    for r2_idx in range(r1_idx + 1, N):
                        rg2 = pres[r2_idx]
                        if rg2.chain != rg1.chain:
                            break
                        has1_r2 = L1 in rg2.slot_letters
                        has2_r2 = L2 in rg2.slot_letters

                        if self.uniform_K and has1_r2 and has2_r2:
                            s2_nd = {nd: list(rg2.nodes[nd]) for nd in rg2.nodes}
                            k1, k2 = rg2.slot_letters.index(L1), rg2.slot_letters.index(L2)
                            perm = list(range(rg2.K))
                            perm[k1], perm[k2] = k2, k1
                            for em in (1, 2):
                                nds = ["N"] if em == 1 else [nd for nd in rg2.nodes if nd not in ("C", "O", "OXT")]
                                if em == 2 and rg2.resname == "CYS" and self.ss_by_res[r2_idx]:
                                    nds = [nd for nd in nds if nd not in ("CB", "SG")]
                                rg2.permute_nodes(nds, perm)
                                self.invalidate_residues([r2_idx])
                                ne = self.subset_energy(all_res, check_letters=chk, only_letters=chk)
                                if ne < best_e:
                                    best_e = ne
                                    best_seg = (
                                        base_full - ne,
                                        r2_idx,
                                        em,
                                        {i: list(pres[i].slot_letters) for i in range(r1_idx, r2_idx + 1)},
                                        {i: {nd: list(pres[i].nodes[nd]) for nd in pres[i].nodes} for i in (mut_node_res | {r2_idx})},
                                        set(mut_node_res | {r2_idx}),
                                    )
                                rg2.nodes = {nd: list(v) for nd, v in s2_nd.items()}
                            self.invalidate_residues([r2_idx])

                        if has1_r2 and has2_r2:
                            saved_nodes[r2_idx] = {nd: list(rg2.nodes[nd]) for nd in rg2.nodes}
                            if self._apply_interior_swap(r2_idx, L1, L2):
                                mut_node_res.add(r2_idx)
                                self.invalidate_residues([r2_idx], update_pep=False)
                            ne = self.subset_energy(all_res, check_letters=chk, only_letters=chk)
                            if ne < best_e:
                                best_e = ne
                                best_seg = (
                                    base_full - ne,
                                    r2_idx,
                                    0,
                                    {i: list(pres[i].slot_letters) for i in range(r1_idx, r2_idx + 1)},
                                    {i: {nd: list(pres[i].nodes[nd]) for nd in pres[i].nodes} for i in mut_node_res},
                                    set(mut_node_res),
                                )

                    for i, sl in saved_letters.items():
                        pres[i].slot_letters = sl
                    for i in mut_node_res:
                        pres[i].nodes = saved_nodes[i]
                    if mut_node_res:
                        self.invalidate_residues(mut_node_res)

                    if best_seg is not None:
                        gain, best_r2, best_em, snap_let, snap_nd, snap_mut = best_seg
                        for i, sl in snap_let.items():
                            pres[i].slot_letters = sl
                        for i, nd_map in snap_nd.items():
                            pres[i].nodes = nd_map
                        if snap_mut:
                            self.invalidate_residues(snap_mut)
                        total_gain += gain
                        self.moves_log.append(f"seg {L1}<->{L2} {rg1.chain}:[{pres[r1_idx].resseq}..{pres[best_r2].resseq}] m=({sm},{best_em}) dE={-gain:.2f}")
                        accepted_multi = True
                        break

                if not accepted_multi:
                    r1_idx += 1
        return total_gain

    def sweep_coupled_disulfides(self) -> float:
        total_gain = 0.0
        pres = self.model.protein_residues
        for i1, i2 in self.model.disulfide_pairs:
            r1, r2 = pres[i1], pres[i2]
            shared = sorted(set(r1.slot_letters) & set(r2.slot_letters))
            if len(shared) < 2:
                continue
            for a_i in range(len(shared)):
                for b_i in range(a_i + 1, len(shared)):
                    L1, L2 = shared[a_i], shared[b_i]
                    base_e = self.subset_energy([i1, i2])
                    k1a, k1b = r1.slot_letters.index(L1), r1.slot_letters.index(L2)
                    k2a, k2b = r2.slot_letters.index(L1), r2.slot_letters.index(L2)
                    p1 = list(range(r1.K))
                    p1[k1a], p1[k1b] = k1b, k1a
                    p2 = list(range(r2.K))
                    p2[k2a], p2[k2b] = k2b, k2a

                    best_choice = None
                    best_e = base_e - 1e-3
                    for fornds1, fornds2 in [(["CB", "SG"], ["CB", "SG"]), (["CB", "SG"], []), ([], ["CB", "SG"])]:
                        s1 = {nd: list(r1.nodes[nd]) for nd in fornds1 if nd in r1.nodes}
                        s2 = {nd: list(r2.nodes[nd]) for nd in fornds2 if nd in r2.nodes}
                        touched = []
                        if fornds1:
                            r1.permute_nodes(fornds1, p1)
                            touched.append(i1)
                        if fornds2:
                            r2.permute_nodes(fornds2, p2)
                            touched.append(i2)
                        self.invalidate_residues(touched)
                        ne = self.subset_energy([i1, i2])
                        if ne < best_e:
                            best_e = ne
                            best_choice = (fornds1, fornds2)
                        for nd, v in s1.items():
                            r1.nodes[nd] = v
                        for nd, v in s2.items():
                            r2.nodes[nd] = v
                        self.invalidate_residues(touched)

                    if best_choice is not None:
                        f1, f2 = best_choice
                        touched = []
                        if f1:
                            r1.permute_nodes(f1, p1)
                            touched.append(i1)
                        if f2:
                            r2.permute_nodes(f2, p2)
                            touched.append(i2)
                        self.invalidate_residues(touched)
                        gain = base_e - best_e
                        total_gain += gain
                        self.moves_log.append(f"ss_coupled {r1.chain}{r1.resseq}-{r2.chain}{r2.resseq} {L1}<->{L2} dE={-gain:.2f}")
        return total_gain

    def optimize_waters(self) -> float:
        wres = self.model.water_residues
        if not wres:
            return 0.0
        pres = self.model.protein_residues
        sym = self.ev.model.sym

        wp_by_w = defaultdict(list)
        for item in self.ev.wat_prot_pairs:
            wp_by_w[item[0]].append(item)
        ww_by_w = defaultdict(list)
        ww_adj = defaultdict(set)
        for item in self.ev.wat_wat_pairs:
            ww_by_w[item[0]].append(item)
            ww_by_w[item[2]].append(item)
            if wres[item[0]].K > 1 and wres[item[2]].K > 1:
                ww_adj[item[0]].add(item[2])
                ww_adj[item[2]].add(item[0])

        def single_pass() -> float:
            g_pass = 0.0
            for w_idx, wr in enumerate(wres):
                K = wr.K
                if K <= 1 or "" in wr.slot_letters or (w_idx not in wp_by_w and w_idx not in ww_by_w):
                    continue
                cand_letters = list(wr.slot_letters)
                M = len(cand_letters)
                if M <= 1:
                    continue
                wan = wr.heavy_names[0]
                orig_letters = list(wr.slot_letters)
                cost_mat = [[0.0] * M for _ in range(K)]
                for src_m in range(K):
                    p = wr.nodes["O"][src_m][wan].xyz
                    qw = wr.nodes["O"][src_m][wan].occ
                    orig_L = orig_letters[src_m]
                    for target_j, L in enumerate(cand_letters):
                        c_val = 0.0
                        for _, _, i1, an1, d_cut, sp2_nh in wp_by_w[w_idx]:
                            r1 = pres[i1]
                            for k1, Lp in enumerate(r1.slot_letters):
                                if L == "" or Lp == "" or L == Lp or (qw + r1.get_occ(an1, k1) >= 0.995):
                                    z2 = self.ev._wat_prot_clash_z2(p, r1, an1, k1, d_cut, sp2_nh)
                                    if z2 > 0.0:
                                        c_val += self.ev.w_clash * z2
                        for w1, wan1, w2, wan2, d_cut in ww_by_w[w_idx]:
                            ow = wres[w2 if w1 == w_idx else w1]
                            owan = wan2 if w1 == w_idx else wan1
                            for ko, Lo in enumerate(ow.slot_letters):
                                if L == "" or Lo == "" or L == Lo or (qw + ow.get_occ(owan, ko) >= 0.995):
                                    q = ow.get_heavy_xyz(owan, ko)
                                    if q:
                                        d, _ = sym.min_sym_dist(p, q, allow_same_asu=True)
                                        if d < d_cut:
                                            c_val += 0.5 * self.ev.w_clash * ((d_cut - d) / 0.10) ** 2
                        if L != orig_L:
                            c_val += 1e-6
                        cost_mat[src_m][target_j] = c_val

                orig_cost = sum(cost_mat[m][cand_letters.index(orig_letters[m])] for m in range(K))
                rows, cols = linear_sum_assignment_pure(cost_mat)
                new_cost = sum(cost_mat[r_i][c_i] for r_i, c_i in zip(rows, cols))
                if new_cost + 1e-4 < orig_cost:
                    new_slot_letters = list(orig_letters)
                    for r_i, c_i in zip(rows, cols):
                        new_slot_letters[r_i] = cand_letters[c_i]
                    wr.slot_letters = new_slot_letters
                    gain = orig_cost - new_cost
                    g_pass += gain
                    self.moves_log.append(f"water {wr.chain}:{wr.resname}{wr.resseq} {''.join(orig_letters)}->{''.join(new_slot_letters)} dE={-gain:.2f}")
            return g_pass

        def comp_clash_cost(comp_set) -> float:
            c_tot = 0.0
            seen_ww = set()
            for w_idx in comp_set:
                wr = wres[w_idx]
                wan = wr.heavy_names[0]
                for kw, L in enumerate(wr.slot_letters):
                    p = wr.get_heavy_xyz(wan, kw)
                    if not p:
                        continue
                    qw = wr.get_occ(wan, kw)
                    for _, _, i1, an1, d_cut, sp2_nh in wp_by_w[w_idx]:
                        r1 = pres[i1]
                        for k1, Lp in enumerate(r1.slot_letters):
                            if L == "" or Lp == "" or L == Lp or (qw + r1.get_occ(an1, k1) >= 0.995):
                                z2 = self.ev._wat_prot_clash_z2(p, r1, an1, k1, d_cut, sp2_nh)
                                if z2 > 0.0:
                                    c_tot += self.ev.w_clash * z2
                    for w1, wan1, w2, wan2, d_cut in ww_by_w[w_idx]:
                        if (w1, w2) in seen_ww:
                            continue
                        ow = wres[w2 if w1 == w_idx else w1]
                        owan = wan2 if w1 == w_idx else wan1
                        for ko, Lo in enumerate(ow.slot_letters):
                            if L == "" or Lo == "" or L == Lo or (qw + ow.get_occ(owan, ko) >= 0.995):
                                q = ow.get_heavy_xyz(owan, ko)
                                if q:
                                    d, _ = sym.min_sym_dist(p, q, allow_same_asu=True)
                                    if d < d_cut:
                                        c_tot += 0.5 * self.ev.w_clash * ((d_cut - d) / 0.10) ** 2
                for w1, _, w2, _, _ in ww_by_w[w_idx]:
                    seen_ww.add((w1, w2))
            return c_tot

        total_gain = single_pass() + single_pass()

        visited = set()
        for w_start in sorted(ww_adj.keys()):
            if w_start in visited:
                continue
            comp = []
            q = [w_start]
            visited.add(w_start)
            while q:
                u = q.pop()
                comp.append(u)
                for v in ww_adj[u]:
                    if v not in visited:
                        visited.add(v)
                        q.append(v)
            if len(comp) < 2:
                continue
            comp.sort()
            comp_set = set(comp)
            let_counts: dict[str, int] = defaultdict(int)
            for w_idx in comp:
                for L in wres[w_idx].slot_letters:
                    let_counts[L] += 1
            shared_lets = sorted(L for L, cnt in let_counts.items() if cnt >= 2)
            if len(shared_lets) < 2:
                continue

            if len(comp) <= 6:
                subsets = [[comp[b] for b in range(len(comp)) if (mask >> b) & 1] for mask in range(1, 1 << len(comp)) if mask & (mask - 1)]
            else:
                subsets_s = set()
                for u in comp:
                    for v in ww_adj[u]:
                        if u < v:
                            subsets_s.add((u, v))
                            for w3 in (ww_adj[u] | ww_adj[v]):
                                if w3 not in (u, v):
                                    subsets_s.add(tuple(sorted((u, v, w3))))
                subsets = [list(s) for s in sorted(subsets_s)]

            for a_i in range(len(shared_lets)):
                for b_i in range(a_i + 1, len(shared_lets)):
                    L1, L2 = shared_lets[a_i], shared_lets[b_i]
                    base_c = comp_clash_cost(comp_set)
                    best_sub = None
                    best_c = base_c - 1e-4
                    for sub in subsets:
                        elig = [w_i for w_i in sub if L1 in wres[w_i].slot_letters and L2 in wres[w_i].slot_letters]
                        if len(elig) < 2:
                            continue
                        saved = {w_i: list(wres[w_i].nodes["O"]) for w_i in elig}
                        for w_i in elig:
                            wr = wres[w_i]
                            k1, k2 = wr.slot_letters.index(L1), wr.slot_letters.index(L2)
                            perm = list(range(wr.K))
                            perm[k1], perm[k2] = k2, k1
                            wr.permute_nodes(["O"], perm)
                        nc = comp_clash_cost(comp_set) + 1e-6 * len(elig)
                        if nc < best_c:
                            best_c = nc
                            best_sub = elig
                        for w_i, sv in saved.items():
                            wres[w_i].nodes["O"] = sv
                    if best_sub is not None:
                        for w_i in best_sub:
                            wr = wres[w_i]
                            k1, k2 = wr.slot_letters.index(L1), wr.slot_letters.index(L2)
                            perm = list(range(wr.K))
                            perm[k1], perm[k2] = k2, k1
                            wr.permute_nodes(["O"], perm)
                        gain = base_c - best_c
                        total_gain += gain
                        names = "+".join(f"{wres[w_i].resname}{wres[w_i].resseq}" for w_i in best_sub)
                        self.moves_log.append(f"water_cluster {names} {L1}<->{L2} dE={-gain:.2f}")

        total_gain += single_pass()
        return total_gain

    def run(self, max_sweeps: int = 8, optimize_waters: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        init_bd = self.ev.total_energy_breakdown()
        if self.verbose:
            print(
                f"[auto_ginn] Initial: geom+clash={init_bd['geom_plus_clash']:.2f} "
                f"(bond={init_bd['bond_z2']:.1f}, ang={init_bd['angle_z2']:.1f}, "
                f"omega={init_bd['omega_z2']:.1f}, chir={init_bd['chiral_z2']:.1f}, "
                f"plane={init_bd['plane_z2']:.1f}, ss={init_bd['ss_z2']:.1f}, "
                f"clash={init_bd['clash']:.1f}), pep_links={init_bd['pep_links']}, "
                f"ss_links={init_bd['ss_links']}, skip_vetoes={init_bd['skip_link_vetoes']}"
            )

        for sw in range(1, max_sweeps + 1):
            g3 = self.sweep_coupled_disulfides()
            g4a = self.sweep_intra_residues()
            g2 = self.sweep_residue_letter_matching()
            g1 = self.sweep_two_cut_segments()
            g4b = self.sweep_intra_residues() if (g1 + g2) > 1e-2 else 0.0
            g4 = g4a + g4b
            tot_g = g1 + g2 + g3 + g4
            if self.verbose:
                print(
                    f"[auto_ginn] Sweep {sw}: gain={tot_g:.2f} "
                    f"(ss={g3:.1f}, intra={g4:.1f}, res_let={g2:.1f}, seg={g1:.1f})"
                )
            if tot_g < 1e-2:
                break

        w_gain = self.optimize_waters() if optimize_waters else 0.0
        if self.verbose and w_gain > 0:
            print(f"[auto_ginn] Water optimization gain={w_gain:.2f}")

        final_bd = self.ev.total_energy_breakdown()
        if self.verbose:
            print(
                f"[auto_ginn] Final:   geom+clash={final_bd['geom_plus_clash']:.2f} "
                f"(bond={final_bd['bond_z2']:.1f}, ang={final_bd['angle_z2']:.1f}, "
                f"omega={final_bd['omega_z2']:.1f}, chir={final_bd['chiral_z2']:.1f}, "
                f"plane={final_bd['plane_z2']:.1f}, ss={final_bd['ss_z2']:.1f}, "
                f"clash={final_bd['clash']:.1f}), pep_links={final_bd['pep_links']}, "
                f"ss_links={final_bd['ss_links']}, skip_vetoes={final_bd['skip_link_vetoes']}, "
                f"moves={len(self.moves_log)}"
            )
        return init_bd, final_bd
