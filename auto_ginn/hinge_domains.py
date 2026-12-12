"""
hinge_domains.py — Stage-2 Blind 3D Hinge-Valley & Disulfide Super-Domain Enumerator.

Detects low-strain covalent hinge junctions along each polypeptide chain (where conformer
backbones converge near a pivot so `A <-> B` swap cost is small) and enumerates:
  1. Single-interval cross-valley backbone domain swaps,
  2. Intra-valley split-hinge (`CA-C`, `N-CA`) swaps,
  3. Standalone disulfide `[CB, SG]` flips, and
  4. Disulfide-bridged 2-interval 3D super-domains (`ssdom`) where two chain segments
     covalently coupled through a `Cys–Cys` bridge invert their conformer labels together.

Pure Python 3 stdlib (generalized across arbitrary chains, residue numbers, and conformer pairs).
"""

from __future__ import annotations

from typing import Any

from .core import AutoGinnOptimizer, EnergyEvaluator, StructureModel


def compute_peptide_swap_costs(model: StructureModel, ev: EnergyEvaluator, L1: str = "A", L2: str = "B") -> list[dict[str, Any]]:
    """
    For each consecutive peptide junction `(j, j+1)` carrying both `L1` and `L2`, compute
    the covalent energy cost `J_j` of crossing `L1 <-> L2` across that peptide bond.
    """
    pres = model.protein_residues
    junctions: list[dict[str, Any]] = []
    for j in range(len(pres) - 1):
        r1, r2 = pres[j], pres[j + 1]
        if r1.chain != r2.chain or r2.resseq != r1.resseq + 1:
            continue
        if L1 not in r1.slot_letters or L2 not in r1.slot_letters:
            continue
        if L1 not in r2.slot_letters or L2 not in r2.slot_letters:
            continue
        k1a, k1b = r1.slot_letters.index(L1), r1.slot_letters.index(L2)
        k2a, k2b = r2.slot_letters.index(L1), r2.slot_letters.index(L2)
        cur_e = ev.peptide_pair_energy(j, k1a, j + 1, k2a)[0] + ev.peptide_pair_energy(j, k1b, j + 1, k2b)[0]
        swp_e = ev.peptide_pair_energy(j, k1a, j + 1, k2b)[0] + ev.peptide_pair_energy(j, k1b, j + 1, k2a)[0]
        junctions.append({
            "j_idx": j,
            "chain": r1.chain,
            "resseq_left": r1.resseq,
            "resseq_right": r2.resseq,
            "L1": L1,
            "L2": L2,
            "swap_cost": round(swp_e - cur_e, 3),
        })
    return junctions


def detect_hinge_valleys(junctions: list[dict[str, Any]], max_swap_cost: float = 26.0) -> list[list[dict[str, Any]]]:
    """Group contiguous low-cost peptide junctions (`swap_cost <= max_swap_cost`) into hinge valleys."""
    valleys: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for jc in junctions:
        if jc["swap_cost"] <= max_swap_cost:
            if cur and (jc["chain"] != cur[-1]["chain"] or jc["j_idx"] != cur[-1]["j_idx"] + 1):
                valleys.append(cur)
                cur = []
            cur.append(jc)
        else:
            if cur:
                valleys.append(cur)
                cur = []
    if cur:
        valleys.append(cur)
    return valleys


def apply_domain_swap(
    base_model: StructureModel,
    intervals: list[tuple[int, int]],
    L1: str = "A",
    L2: str = "B",
    keep_external_ss: bool = True,
    reoptimize_waters: bool = True,
) -> StructureModel:
    """
    Return a cloned `StructureModel` with `L1 <-> L2` swapped over residue index intervals
    `[(i_start, i_end), ...]`. If `keep_external_ss=True`, `Cys [CB, SG]` bridged to a partner
    outside the swapped set keeps its original disulfide pairing; disulfides with BOTH ends inside
    `intervals` invert together cleanly.
    """
    m = base_model.clone()
    pres = m.protein_residues
    swapped_indices = {i for a, b in intervals for i in range(a, b + 1)}

    ss_partner_in_set: dict[int, bool] = {}
    for i1, i2 in m.disulfide_pairs:
        ss_partner_in_set[i1] = (i2 in swapped_indices)
        ss_partner_in_set[i2] = (i1 in swapped_indices)

    for idx in sorted(swapped_indices):
        rg = pres[idx]
        if L1 not in rg.slot_letters or L2 not in rg.slot_letters:
            continue
        k1, k2 = rg.slot_letters.index(L1), rg.slot_letters.index(L2)
        rg.slot_letters[k1], rg.slot_letters[k2] = L2, L1
        if keep_external_ss and rg.resname == "CYS" and idx in ss_partner_in_set and not ss_partner_in_set[idx]:
            perm = list(range(rg.K))
            perm[k1], perm[k2] = k2, k1
            rg.permute_nodes(["CB", "SG"], perm)

    if reoptimize_waters and m.water_residues:
        ev = EnergyEvaluator(m)
        AutoGinnOptimizer(m, ev, verbose=False).optimize_waters()
    return m


def enumerate_hinge_and_ssdom_candidates(
    model: StructureModel,
    L1: str = "A",
    L2: str = "B",
    max_swap_cost: float = 26.0,
    max_ssdom_candidates: int = 24,
) -> list[dict[str, Any]]:
    """
    Enumerate 1-interval cross-valley domains and top-ranked disulfide-bridged 2-interval
    3D super-domains (`ssdom`) for `(L1, L2)`.
    """
    ev = EnergyEvaluator(model)
    pres = model.protein_residues
    junctions = compute_peptide_swap_costs(model, ev, L1=L1, L2=L2)
    valleys = detect_hinge_valleys(junctions, max_swap_cost=max_swap_cost)

    valley_reps = [min(v, key=lambda x: x["swap_cost"]) for v in valleys]
    candidates: list[dict[str, Any]] = []

    by_chain: dict[str, list[int]] = {}
    for idx, rg in enumerate(pres):
        by_chain.setdefault(rg.chain, []).append(idx)

    for ch, r_indices in by_chain.items():
        c_first, c_last = r_indices[0], r_indices[-1]
        cuts = [c_first - 1] + [vr["j_idx"] for vr in valley_reps if vr["chain"] == ch] + [c_last]
        for a_i in range(len(cuts)):
            for b_i in range(a_i + 1, len(cuts)):
                i_start = cuts[a_i] + 1
                i_end = cuts[b_i]
                if i_start == c_first and i_end == c_last:
                    continue
                if i_start > i_end:
                    continue
                candidates.append({
                    "name": f"seg_{ch}_{pres[i_start].resseq}_{pres[i_end].resseq}_{L1}{L2}",
                    "kind": "seg",
                    "intervals": [(i_start, i_end)],
                    "L1": L1,
                    "L2": L2,
                })

    j_cost_map = {jc["j_idx"]: jc["swap_cost"] for jc in junctions}
    ssdom_scored: list[tuple[float, dict[str, Any]]] = []
    for c1_idx, c2_idx in model.disulfide_pairs:
        ch1, ch2 = pres[c1_idx].chain, pres[c2_idx].chain
        cuts1 = [by_chain[ch1][0] - 1] + [jc["j_idx"] for jc in junctions if jc["chain"] == ch1 and jc["swap_cost"] <= max_swap_cost] + [by_chain[ch1][-1]]
        cuts2 = [by_chain[ch2][0] - 1] + [jc["j_idx"] for jc in junctions if jc["chain"] == ch2 and jc["swap_cost"] <= max_swap_cost] + [by_chain[ch2][-1]]
        left1 = [x for x in cuts1 if x < c1_idx]
        right1 = [x for x in cuts1 if x >= c1_idx]
        left2 = [x for x in cuts2 if x < c2_idx]
        right2 = [x for x in cuts2 if x >= c2_idx]

        for l1 in left1:
            for r1 in right1:
                s1, e1 = l1 + 1, r1
                for l2 in left2:
                    for r2 in right2:
                        s2, e2 = l2 + 1, r2
                        if ch1 == ch2 and not (e1 < s2 - 1 or e2 < s1 - 1):
                            continue
                        boundary_cost = sum(j_cost_map.get(cut, 0.0) for cut in (l1, r1, l2, r2))
                        iv = sorted([(s1, e1), (s2, e2)])
                        nm = f"ssdom_{ch1}{pres[iv[0][0]].resseq}_{pres[iv[0][1]].resseq}_p_{ch2}{pres[iv[1][0]].resseq}_{pres[iv[1][1]].resseq}_{L1}{L2}"
                        ssdom_scored.append((boundary_cost, {
                            "name": nm,
                            "kind": "ssdom",
                            "intervals": iv,
                            "L1": L1,
                            "L2": L2,
                            "boundary_cost": round(boundary_cost, 2),
                        }))

    ssdom_scored.sort(key=lambda t: t[0])
    seen_names: set[str] = set()
    for _, cand in ssdom_scored:
        if cand["name"] not in seen_names:
            seen_names.add(cand["name"])
            candidates.append(cand)
            if len([c for c in candidates if c["kind"] == "ssdom"]) >= max_ssdom_candidates:
                break

    return candidates
