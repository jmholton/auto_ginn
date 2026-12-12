"""
ik.py — Generalized Multi-Branch Inverse Kinematics (`reroute`, `remap`, and `transplant`)
and Bouquet Sidechain Terminus Exchange across Arbitrary Multi-Conformer Crystal Structures.

Combines:
  1. Exact 4-branch closed-form algebraic IK for `ARG` and `LYS` (`|CB-A4|` -> `chi3`,
     `|CA-A4|` -> `chi2`, exact `chi1` & `chi4` swings),
  2. Exact 2-branch closed-form algebraic IK for `GLU` and `GLN` (`|CA-CD|` -> `chi2`,
     exact `chi1` & `chi3` swings),
  3. Multi-basin symmetric coordinate-descent IK for `1..2`-chi residues (preserving
     `HIS`/`ASN`/`GLN` N/C/O labels strictly),
  4. Local real-space `0.30 A` IT92 Gaussian + `mFo-DFc` pair-residual sweep testing
     `reroute` (`i -> Ei, j -> Ej`), `remap` (`i -> Ej, j -> Ei`), and direct `chi`
     `transplant` (`chis[i] <-> chis[j]` on their own backbones) with fixed occupancies.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from .pdb_io import (
    CHI_LIBRARY,
    TERMINUS_SPEC,
    WATER_RESNAMES,
    apply_chi_angles_to_conformer,
    detect_disulfide_reskeys,
    mat3_vec,
    parse_pdb_conformer_blocks,
    rotation_matrix_3d,
    write_pdb_with_updates,
)
from .symmetry import dihedral_deg, dist3, v_add, v_cross, v_dot, v_norm, v_scale, v_sub, v_unit, wrap_deg_180


def _swing_angle_and_err(
    p: tuple[float, float, float],
    origin: tuple[float, float, float],
    axis: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float]:
    k = v_unit(axis)
    v = v_sub(p, origin)
    w = v_sub(target, origin)
    vp = v_sub(v, v_scale(k, v_dot(v, k)))
    wp = v_sub(w, v_scale(k, v_dot(w, k)))
    if v_norm(vp) < 1e-8 or v_norm(wp) < 1e-8:
        return 0.0, dist3(p, target)
    ang = math.degrees(math.atan2(v_dot(v_cross(vp, wp), k), v_dot(vp, wp)))
    R = rotation_matrix_3d(k, ang)
    best = v_add(origin, v_add(v_scale(k, v_dot(v, k)), mat3_vec(R, vp)))
    return ang, dist3(best, target)


def set_heavy_chis(
    base_heavy: dict[str, tuple[float, float, float]],
    rnm: str,
    chis: list[float] | tuple[float, ...],
) -> dict[str, tuple[float, float, float]]:
    cur = dict(base_heavy)
    if rnm not in CHI_LIBRARY:
        return cur
    for lvl, tang in enumerate(chis):
        a0, a1, a2, a3, mov_h, _ = CHI_LIBRARY[rnm][lvl]
        cang = dihedral_deg(cur[a0], cur[a1], cur[a2], cur[a3])
        delta = wrap_deg_180(float(tang) - cang)
        if abs(delta) < 1e-7:
            continue
        R = rotation_matrix_3d(v_sub(cur[a2], cur[a1]), delta)
        anc = cur[a1]
        for nm in mov_h:
            if nm in cur:
                cur[nm] = v_add(anc, mat3_vec(R, v_sub(cur[nm], anc)))
    return cur


def get_conformer_chis(heavy_xyz: dict[str, tuple[float, float, float]], rnm: str) -> tuple[float, ...]:
    if rnm not in CHI_LIBRARY:
        return ()
    return tuple(
        dihedral_deg(heavy_xyz[a0], heavy_xyz[a1], heavy_xyz[a2], heavy_xyz[a3])
        for a0, a1, a2, a3, _, _ in CHI_LIBRARY[rnm]
    )


def max_chi_diff(c1: tuple[float, ...], c2: tuple[float, ...]) -> float:
    if not c1 or not c2:
        return 0.0
    return max(abs(wrap_deg_180(a - b)) for a, b in zip(c1, c2))


def _circular_roots(grid_deg: list[float], vals: list[float], target: float, tol: float) -> list[float]:
    step = grid_deg[1] - grid_deg[0]
    f = [v - target for v in vals]
    out: list[float] = []
    n = len(grid_deg)
    for k in range(n):
        k2 = (k + 1) % n
        if f[k] == 0.0 or (f[k] * f[k2] < 0.0):
            ang = grid_deg[k] + step * (f[k] / (f[k] - f[k2]))
            out.append(wrap_deg_180(ang))
    if not out:
        best_i = min(range(n), key=lambda idx: abs(f[idx]))
        if abs(f[best_i]) < tol:
            out.append(wrap_deg_180(grid_deg[best_i]))
    return out


def solve_multi_branch_ik(
    src_heavy: dict[str, tuple[float, float, float]],
    dst_heavy: dict[str, tuple[float, float, float]],
    rnm: str,
    tol: float = 0.55,
) -> list[tuple[float, ...]]:
    """
    Pure-Python multi-branch inverse kinematics returning all distinct torsion paths (`>= 18 deg`
    apart) that place `src_heavy`'s distal sidechain onto `dst_heavy`'s distal sidechain from
    `src_heavy`'s own `[N, CA, C, CB]` stem.
    """
    if rnm not in CHI_LIBRARY:
        return []
    ref_chis = list(get_conformer_chis(src_heavy, rnm))
    raw_branches: list[tuple[float, ...]] = []
    grid_deg = [float(g) for g in range(0, 360, 3)]

    if rnm in ("ARG", "LYS"):
        a4 = "NE" if rnm == "ARG" else "CE"
        a5 = "CZ" if rnm == "ARG" else "NZ"
        ca, cb = src_heavy["CA"], src_heavy["CB"]
        t4, t5 = dst_heavy[a4], dst_heavy[a5]

        dcb = [dist3(set_heavy_chis(src_heavy, rnm, [ref_chis[0], ref_chis[1], g, ref_chis[3]])[a4], cb) for g in grid_deg]
        r3 = _circular_roots(grid_deg, dcb, dist3(t4, cb), tol)
        d_ca_target = dist3(t4, ca)
        for c3 in r3:
            dca = [dist3(set_heavy_chis(src_heavy, rnm, [ref_chis[0], g, c3, ref_chis[3]])[a4], ca) for g in grid_deg]
            r2 = _circular_roots(grid_deg, dca, d_ca_target, tol)
            for c2 in r2:
                ch = [ref_chis[0], c2, c3, ref_chis[3]]
                x = set_heavy_chis(src_heavy, rnm, ch)
                d1, e1 = _swing_angle_and_err(x[a4], cb, v_sub(cb, ca), t4)
                ch[0] = wrap_deg_180(ch[0] + d1)
                x = set_heavy_chis(src_heavy, rnm, ch)
                d4, e4 = _swing_angle_and_err(x[a5], x[a4], v_sub(x[a4], x["CD"]), t5)
                ch[3] = wrap_deg_180(ch[3] + d4)
                if e1 < tol and e4 < tol + 0.35:
                    raw_branches.append(tuple(ch))

    elif rnm in ("GLU", "GLN"):
        ca, cb = src_heavy["CA"], src_heavy["CB"]
        t_cd = dst_heavy["CD"]
        dca = [dist3(set_heavy_chis(src_heavy, rnm, [ref_chis[0], g, ref_chis[2]])["CD"], ca) for g in grid_deg]
        r2 = _circular_roots(grid_deg, dca, dist3(t_cd, ca), tol)
        ox_targets = [dst_heavy["OE1"]] + ([dst_heavy["OE2"]] if rnm == "GLU" else [])
        for c2 in r2:
            for t_o in ox_targets:
                ch = [ref_chis[0], c2, ref_chis[2]]
                x = set_heavy_chis(src_heavy, rnm, ch)
                d1, e1 = _swing_angle_and_err(x["CD"], cb, v_sub(cb, ca), t_cd)
                ch[0] = wrap_deg_180(ch[0] + d1)
                x = set_heavy_chis(src_heavy, rnm, ch)
                d3, e3 = _swing_angle_and_err(x["OE1"], x["CD"], v_sub(x["CD"], x["CG"]), t_o)
                ch[2] = wrap_deg_180(ch[2] + d3)
                if e1 < tol and e3 < tol + 0.35:
                    raw_branches.append(tuple(ch))

    else:
        match_sets, _ = TERMINUS_SPEC[rnm]
        base_names = match_sets[0]
        cdefs = CHI_LIBRARY[rnm]
        seeds: list[tuple[float, ...]] = [()]
        for lvl in range(len(cdefs)):
            pts = (-90.0, -30.0, 30.0, 90.0, 150.0, -150.0) if (lvl == 1 and rnm in ("ASP", "ASN", "HIS", "PHE", "TYR", "TRP")) else (-65.0, 65.0, 180.0)
            seeds = [s + (a,) for s in seeds for a in pts]

        for perm_names in match_sets:
            def _msd(chis_eval: list[float] | tuple[float, ...]) -> float:
                pos = set_heavy_chis(src_heavy, rnm, chis_eval)
                return sum(dist3(pos[ns], dst_heavy[nd]) ** 2 for ns, nd in zip(base_names, perm_names)) / len(base_names)

            top_s = sorted((_msd(s), s) for s in seeds)[:4]
            for _, s0 in top_s:
                cur = list(s0)
                for step in (20.0, 7.0, 2.0):
                    for k in range(len(cur)):
                        best_k, best_v = cur[k], _msd(cur)
                        for d in (-step, step, -2.0 * step, 2.0 * step):
                            cand = list(cur)
                            cand[k] = wrap_deg_180(cur[k] + d)
                            v = _msd(cand)
                            if v < best_v:
                                best_v, best_k = v, cand[k]
                        cur[k] = best_k
                if math.sqrt(_msd(cur)) <= tol + 0.25:
                    raw_branches.append(tuple(cur))

    uniq: list[tuple[float, ...]] = []
    for br in raw_branches:
        if not any(max_chi_diff(br, u) < 18.0 for u in uniq):
            uniq.append(tuple(round(float(x), 2) for x in br))
    return uniq


def build_terminus_exchange_pdb(
    in_pdb: str,
    out_pdb: str,
    exchanges: list[tuple[str, int, str, str]],
    max_pin_shift: float = 0.65,
) -> dict[str, Any]:
    """
    Apply a list of `(chain, resseq, alt_a, alt_b)` bouquet sidechain terminus exchanges
    in torsion space + clamped distal coordinate pinning, returning the Phenix harmonic
    `hold_selection` string and per-pair metadata.
    """
    entries = parse_pdb_conformer_blocks(in_pdb)
    all_updates: dict[int, tuple[tuple[float, float, float], Any]] = {}
    hold_clauses: list[str] = []
    pair_meta: list[dict[str, Any]] = []

    for ch, rsq, alt_a, alt_b in exchanges:
        conf_a = [e for e in entries if e["kind"] == "atom" and e["chain"] == ch and e["resseq"] == rsq and e["alt"].strip() == alt_a and e["resname"] not in WATER_RESNAMES]
        conf_b = [e for e in entries if e["kind"] == "atom" and e["chain"] == ch and e["resseq"] == rsq and e["alt"].strip() == alt_b and e["resname"] not in WATER_RESNAMES]
        if not conf_a or not conf_b:
            raise ValueError(f"Missing conformers for ({ch}, {rsq}, {alt_a}<->{alt_b})")
        rnm = conf_a[0]["resname"]
        match_sets, hold_names = TERMINUS_SPEC[rnm]
        heavy_a = {e["name"]: e["xyz"] for e in conf_a if e["el"] not in ("H", "D")}
        heavy_b = {e["name"]: e["xyz"] for e in conf_b if e["el"] not in ("H", "D")}

        if rnm in CHI_LIBRARY:
            br_a = solve_multi_branch_ik(heavy_a, heavy_b, rnm, tol=2.5)
            br_b = solve_multi_branch_ik(heavy_b, heavy_a, rnm, tol=2.5)
            chis_a = br_a[0] if br_a else get_conformer_chis(heavy_b, rnm)
            chis_b = br_b[0] if br_b else get_conformer_chis(heavy_a, rnm)
            all_updates.update(apply_chi_angles_to_conformer(conf_a, rnm, chis_a))
            all_updates.update(apply_chi_angles_to_conformer(conf_b, rnm, chis_b))
        else:
            chis_a, chis_b = (), ()
            for e in conf_a + conf_b:
                all_updates[id(e)] = (e["xyz"], e["u_mat"])

        def _pin(conf_list, tgt_heavy):
            he_map = {e["name"]: e for e in conf_list if e["el"] not in ("H", "D")}
            h_kids = defaultdict(list)
            for e in conf_list:
                if e["el"] in ("H", "D"):
                    best_d, best_h = min(((dist3(e["xyz"], he["xyz"]), hnm) for hnm, he in he_map.items()), default=(99.0, None))
                    if best_h is not None and best_d < 1.35:
                        h_kids[best_h].append(e)
            base_m = match_sets[0]
            best_perm = min(
                match_sets,
                key=lambda pm: sum(dist3(all_updates[id(he_map[ns])][0], tgt_heavy[nd]) ** 2 for ns, nd in zip(base_m, pm)),
            )
            pmap = dict(zip(base_m, best_perm))
            for nm in hold_names:
                he = he_map[nm]
                c_xyz, c_u = all_updates[id(he)]
                t_xyz = tgt_heavy[pmap.get(nm, nm)]
                delta = v_sub(t_xyz, c_xyz)
                dn = v_norm(delta)
                if dn > max_pin_shift:
                    delta = v_scale(delta, max_pin_shift / dn)
                all_updates[id(he)] = (v_add(c_xyz, delta), c_u)
                for hk in h_kids.get(nm, ()):
                    hx, hu = all_updates[id(hk)]
                    all_updates[id(hk)] = (v_add(hx, delta), hu)

        _pin(conf_a, heavy_b)
        _pin(conf_b, heavy_a)
        nm_clause = " or ".join(f"name {nm}" for nm in hold_names)
        hold_clauses.append(f"(chain {ch} and resseq {rsq} and (altloc {alt_a} or altloc {alt_b}) and ({nm_clause}))")
        pair_meta.append({"chain": ch, "resseq": rsq, "resname": rnm, "alt_a": alt_a, "alt_b": alt_b, "chis_a": list(chis_a), "chis_b": list(chis_b)})

    write_pdb_with_updates(entries, all_updates, out_pdb)
    return {"hold_selection": " or ".join(hold_clauses), "pairs": pair_meta}


IT92_TABLE = {
    "C": ([2.31000, 1.02000, 1.58860, 0.86500], [20.8439, 10.2075, 0.56870, 51.6512], 0.21560),
    "N": ([12.2126, 3.13220, 2.01250, 1.16630], [0.00570, 9.89330, 28.9975, 0.58260], -11.529),
    "O": ([3.04850, 2.28680, 1.54630, 0.86700], [13.2771, 5.70110, 0.32390, 32.9089], 0.25080),
    "S": ([6.90530, 5.20340, 1.43790, 1.58630], [1.46790, 22.2151, 0.25360, 56.1720], 0.86690),
}


def _rotamer_stag_penalty(rnm: str, chis: tuple[float, ...]) -> float:
    if not chis:
        return 0.0
    pen = 0.0
    for lvl, ang in enumerate(chis):
        if lvl == len(chis) - 1 and rnm in ("ASP", "ASN", "GLU", "GLN", "HIS", "PHE", "TYR", "TRP"):
            continue
        d = min(abs(wrap_deg_180(ang - s)) for s in (-65.0, 65.0, 180.0))
        if d > 22.0:
            pen += 0.002 * ((d - 22.0) ** 2)
    return pen


def sweep_ik_pairs_against_mtz(
    pdb_path: str,
    mtz_path: str,
    pair_tip_cutoff: float = 4.5,
    top_per_residue: int = 3,
    grid_spacing: float = 0.30,
) -> list[dict[str, Any]]:
    """
    Generalized `lad_ik.py` real-space pair-residual sweep across all multi-conformer residues
    in `pdb_path` against `(2FOFCWT/FWT, FOFCWT/DELFWT)` in `mtz_path` (`numpy` + `gemmi` only;
    no site-specific dependencies).
    """
    import gemmi  # type: ignore
    import numpy as np

    mtz = gemmi.read_mtz_file(mtz_path)
    labels = set(mtz.column_labels())
    f2, p2 = ("2FOFCWT", "PH2FOFCWT") if "2FOFCWT" in labels else ("FWT", "PHWT")
    f1, p1 = ("FOFCWT", "PHFOFCWT") if "FOFCWT" in labels else ("DELFWT", "PHDELWT")
    g_fwt = mtz.transform_f_phi_to_map(f2, p2, sample_rate=3.5)
    g_delfwt = mtz.transform_f_phi_to_map(f1, p1, sample_rate=3.5)

    entries = parse_pdb_conformer_blocks(pdb_path)
    ss_keys = detect_disulfide_reskeys(entries)
    by_res_alt: dict[tuple[str, int, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in entries:
        if e["kind"] == "atom" and e["resname"] not in WATER_RESNAMES and e["resname"] != "NH2":
            alt = e["alt"].strip()
            if alt:
                by_res_alt[(e["chain"], e["resseq"], e["icode"])][alt].append(e)

    proposals: list[dict[str, Any]] = []
    for (ch, rsq, icd), confs in sorted(by_res_alt.items()):
        if (ch, rsq, icd) in ss_keys or len(confs) < 2:
            continue
        rnm = next(iter(confs.values()))[0]["resname"]
        if rnm not in CHI_LIBRARY:
            continue

        mov_names = set(CHI_LIBRARY[rnm][0][4])
        _, tip_names = TERMINUS_SPEC[rnm]
        heavy_xyz, heavy_b, heavy_el, occ_map, cur_chis = {}, {}, {}, {}, {}
        for alt, clist in confs.items():
            hx = {e["name"]: e["xyz"] for e in clist if e["el"] not in ("H", "D")}
            if not all(k in hx for k in ("N", "CA", "C", "CB")) or not mov_names.issubset(hx.keys()):
                continue
            heavy_xyz[alt] = hx
            heavy_b[alt] = {e["name"]: e["b"] for e in clist if e["el"] not in ("H", "D")}
            heavy_el[alt] = {e["name"]: (e["el"] if e["el"] in IT92_TABLE else "C") for e in clist if e["el"] not in ("H", "D")}
            occ_map[alt] = sum(e["occ"] for e in clist if e["name"] in mov_names) / len(mov_names)
            cur_chis[alt] = get_conformer_chis(hx, rnm)

        alts = sorted(a for a in heavy_xyz if occ_map[a] >= 0.015)
        if len(alts) < 2:
            continue

        all_pts = np.array([e["xyz"] for a in alts for e in confs[a] if e["el"] not in ("H", "D")], dtype=np.float64)
        lo = np.floor((all_pts.min(axis=0) - 3.2) / grid_spacing) * grid_spacing
        hi = np.ceil((all_pts.max(axis=0) + 3.2) / grid_spacing) * grid_spacing
        n_vox = np.round((hi - lo) / grid_spacing).astype(int) + 1
        ax = [lo[d] + grid_spacing * np.arange(n_vox[d]) for d in range(3)]

        nx, ny, nz = int(n_vox[0]), int(n_vox[1]), int(n_vox[2])
        fwt = np.zeros((nx, ny, nz), dtype=np.float64)
        delfwt = np.zeros((nx, ny, nz), dtype=np.float64)
        for ix, x in enumerate(ax[0]):
            for iy, y in enumerate(ax[1]):
                for iz, z in enumerate(ax[2]):
                    pos = gemmi.Position(float(x), float(y), float(z))
                    fwt[ix, iy, iz] = g_fwt.interpolate_value(pos)
                    delfwt[ix, iy, iz] = g_delfwt.interpolate_value(pos)
        dfc = fwt - delfwt
        nr = int(math.ceil(2.8 / grid_spacing))
        dv = grid_spacing ** 3

        def _unit_rho(hx_dict, b_dict, el_dict):
            out = np.zeros((nx, ny, nz), dtype=np.float64)
            for nm in mov_names:
                p = hx_dict[nm]
                a_, b_, c_ = IT92_TABLE[el_dict[nm]]
                bb = max(4.0, float(b_dict[nm]))
                i0 = [int(round((p[d] - lo[d]) / grid_spacing)) for d in range(3)]
                sl, loc = [], []
                for d in range(3):
                    l_i = max(i0[d] - nr, 0)
                    h_i = min(i0[d] + nr + 1, int(n_vox[d]))
                    if h_i <= l_i:
                        break
                    sl.append(slice(l_i, h_i))
                    loc.append(ax[d][l_i:h_i] - p[d])
                if len(sl) < 3:
                    continue
                r2 = loc[0][:, None, None] ** 2 + loc[1][None, :, None] ** 2 + loc[2][None, None, :] ** 2
                rho = np.zeros(r2.shape, dtype=np.float64)
                for ai_c, bi_c in zip(a_ + [c_], b_ + [0.0]):
                    bt = bi_c + bb
                    rho += ai_c * (4.0 * math.pi / bt) ** 1.5 * np.exp(-4.0 * math.pi ** 2 * r2 / bt)
                out[tuple(sl)] += rho
            return out

        unit0 = {a: _unit_rho(heavy_xyz[a], heavy_b[a], heavy_el[a]) for a in alts}
        bouquet_rho = sum(occ_map[a] * unit0[a] for a in alts)
        mask = bouquet_rho > (0.15 * float(bouquet_rho.max()) if bouquet_rho.max() > 0 else 1.0)
        if int(mask.sum()) >= 10:
            alpha = float(np.sum(bouquet_rho[mask] * np.maximum(0.0, dfc[mask])) / max(float(np.sum(bouquet_rho[mask] ** 2)), 1e-9))
            alpha = max(0.35, min(1.65, alpha))
        else:
            alpha = 1.0

        phi_base = float(np.sum(delfwt ** 2)) * dv
        self_ik = {a: solve_multi_branch_ik(heavy_xyz[a], heavy_xyz[a], rnm) + [cur_chis[a]] for a in alts}
        unit_cache: dict[tuple[str, tuple[float, ...]], Any] = {}

        def _get_u(ak: str, ch_t: tuple[float, ...]):
            key = (ak, tuple(round(x, 1) for x in ch_t))
            u = unit_cache.get(key)
            if u is None:
                u = _unit_rho(set_heavy_chis(heavy_xyz[ak], rnm, ch_t), heavy_b[ak], heavy_el[ak])
                unit_cache[key] = u
            return u

        res_cands = []
        for idx_i, ai in enumerate(alts):
            for aj in alts[idx_i + 1:]:
                if min(dist3(heavy_xyz[ai][nm], heavy_xyz[aj][nm]) for nm in tip_names) > pair_tip_cutoff:
                    continue
                qi, qj = occ_map[ai], occ_map[aj]
                R_ij = alpha * (qi * unit0[ai] + qj * unit0[aj]) + delfwt

                pair_trials = []
                for ci in self_ik[ai]:
                    for cj in self_ik[aj]:
                        if max_chi_diff(ci, cur_chis[ai]) >= 22.0 or max_chi_diff(cj, cur_chis[aj]) >= 22.0:
                            pair_trials.append(("reroute", ci, cj))
                for ci in solve_multi_branch_ik(heavy_xyz[ai], heavy_xyz[aj], rnm):
                    for cj in solve_multi_branch_ik(heavy_xyz[aj], heavy_xyz[ai], rnm):
                        if max_chi_diff(ci, cur_chis[ai]) >= 22.0 or max_chi_diff(cj, cur_chis[aj]) >= 22.0:
                            pair_trials.append(("remap", ci, cj))
                if max_chi_diff(cur_chis[aj], cur_chis[ai]) >= 22.0:
                    pair_trials.append(("transplant", cur_chis[aj], cur_chis[ai]))
                if not pair_trials:
                    continue

                def _score_p(ci_t, cj_t):
                    diff = R_ij - alpha * (qi * _get_u(ai, ci_t) + qj * _get_u(aj, cj_t))
                    phi = float(np.sum(diff * diff)) * dv
                    return phi + _rotamer_stag_penalty(rnm, ci_t) + _rotamer_stag_penalty(rnm, cj_t), phi

                scored = sorted((_score_p(ci, cj) + (kind, ci, cj)) for kind, ci, cj in pair_trials)
                best_pol = None
                for best_obj, best_phi, kind, ci0, cj0 in scored[:2]:
                    ci_l, cj_l = list(ci0), list(cj0)
                    for step in (6.0, 2.0):
                        R_for_i = R_ij - alpha * qj * _get_u(aj, tuple(cj_l))
                        pen_j = _rotamer_stag_penalty(rnm, tuple(cj_l))
                        for k in range(len(ci_l)):
                            for d in (-step, step):
                                cand_i = list(ci_l)
                                cand_i[k] = wrap_deg_180(ci_l[k] + d)
                                ct_i = tuple(cand_i)
                                p_v = float(np.sum((R_for_i - alpha * qi * _get_u(ai, ct_i)) ** 2)) * dv
                                o_v = p_v + _rotamer_stag_penalty(rnm, ct_i) + pen_j
                                if o_v < best_obj:
                                    best_obj, best_phi, ci_l = o_v, p_v, cand_i
                        R_for_j = R_ij - alpha * qi * _get_u(ai, tuple(ci_l))
                        pen_i = _rotamer_stag_penalty(rnm, tuple(ci_l))
                        for k in range(len(cj_l)):
                            for d in (-step, step):
                                cand_j = list(cj_l)
                                cand_j[k] = wrap_deg_180(cj_l[k] + d)
                                ct_j = tuple(cand_j)
                                p_v = float(np.sum((R_for_j - alpha * qj * _get_u(aj, ct_j)) ** 2)) * dv
                                o_v = p_v + pen_i + _rotamer_stag_penalty(rnm, ct_j)
                                if o_v < best_obj:
                                    best_obj, best_phi, cj_l = o_v, p_v, cand_j
                    ci_f, cj_f = tuple(round(x, 2) for x in ci_l), tuple(round(x, 2) for x in cj_l)
                    if max_chi_diff(ci_f, cur_chis[ai]) < 20.0 and max_chi_diff(cj_f, cur_chis[aj]) < 20.0:
                        continue
                    dphi = best_phi - phi_base
                    if best_pol is None or best_obj < best_pol[0]:
                        best_pol = (best_obj, dphi, kind, ci_f, cj_f)

                if best_pol is not None and best_pol[1] < -0.005:
                    _, dphi, kind, ci_f, cj_f = best_pol
                    res_cands.append({
                        "chain": ch,
                        "resseq": rsq,
                        "icode": icd,
                        "resname": rnm,
                        "alt_a": ai,
                        "alt_b": aj,
                        "kind": kind,
                        "chis_a": list(ci_f),
                        "chis_b": list(cj_f),
                        "orig_chis_a": [round(x, 1) for x in cur_chis[ai]],
                        "orig_chis_b": [round(x, 1) for x in cur_chis[aj]],
                        "dphi": round(dphi, 5),
                    })
        res_cands.sort(key=lambda d: d["dphi"])
        proposals.extend(res_cands[:top_per_residue])

    proposals.sort(key=lambda d: d["dphi"])
    return proposals


def apply_ik_moves_to_pdb(in_pdb: str, ik_moves: list[dict[str, Any]], out_pdb: str) -> str:
    """Apply disjoint IK pair moves to `in_pdb`, write `out_pdb`, and return a Phenix `hold_selection` string."""
    entries = parse_pdb_conformer_blocks(in_pdb)
    by_conf: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        if e["kind"] == "atom" and e["resname"] not in WATER_RESNAMES:
            by_conf[(e["chain"], e["resseq"], e["icode"], e["alt"].strip())].append(e)

    upd = {}
    hold_clauses = []
    for m in ik_moves:
        ch = m["chain"]
        rsq = int(m["resseq"])
        icd = m.get("icode", " ")
        rnm = m["resname"]
        aa, ab = m["alt_a"], m["alt_b"]
        upd.update(apply_chi_angles_to_conformer(by_conf[(ch, rsq, icd, aa)], rnm, tuple(m["chis_a"])))
        upd.update(apply_chi_angles_to_conformer(by_conf[(ch, rsq, icd, ab)], rnm, tuple(m["chis_b"])))
        _, hold_names = TERMINUS_SPEC[rnm]
        nm_clause = " or ".join(f"name {nm}" for nm in hold_names)
        hold_clauses.append(f"(chain {ch} and resseq {rsq} and (altloc {aa} or altloc {ab}) and ({nm_clause}))")

    write_pdb_with_updates(entries, upd, out_pdb)
    return " or ".join(hold_clauses)
