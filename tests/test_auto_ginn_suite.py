"""
Comprehensive unit & infrastructure-hygiene test suite for standalone `auto_ginn`.

Runs in 100% pure Python 3 stdlib (`python -B -m unittest discover -s tests -v`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from auto_ginn import (
    AutoGinnOptimizer,
    ComputeSettings,
    CrystalSymmetry,
    EnergyEvaluator,
    StructureModel,
    euler_char_surprisal_3d,
    geometry_nat_gain,
    is_candidate_acceptable,
    joint_nat_gain,
    parse_pdb_precise_rfactors,
    parse_sourceme_file,
    remediate_pdb_waters_bouquet,
    rfactor_nat_gain,
    score_pair_nats,
    verify_water_tether_and_occ,
)
from auto_ginn.cli import main as cli_main
from auto_ginn.config import parse_sourceme_text
from auto_ginn.core import linear_sum_assignment_pure
from auto_ginn.hydrogens import configure_histidines_and_cterm, reconcile_riding_hydrogens
from auto_ginn.ik import max_chi_diff, set_heavy_chis, solve_multi_branch_ik
from auto_ginn.nats import apply_candidate_spec, enumerate_pinch_and_superdomain_candidates
from auto_ginn.pdb_io import apply_chi_angles_to_conformer, parse_pdb_conformer_blocks
from auto_ginn.symmetry import dihedral_deg, dist3


def _pdb_atom(
    serial: int,
    name: str,
    alt: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    occ: float = 0.50,
    bfac: float = 12.0,
    elem: str = "",
    record: str = "ATOM  ",
) -> str:
    el = elem or (name.strip()[0] if not name.strip()[0].isdigit() else name.strip()[1])
    afield = name if len(name) == 4 else f" {name:<3s}"
    return (
        f"{record}{serial:5d} {afield}{alt:1s}{resname:>3s} {chain:1s}{resseq:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}{bfac:6.2f}          {el:>2s}  \n"
    )


def _pdb_anisou(
    serial: int,
    name: str,
    alt: str,
    resname: str,
    chain: str,
    resseq: int,
    u6: tuple[int, int, int, int, int, int],
    elem: str = "C",
) -> str:
    afield = name if len(name) == 4 else f" {name:<3s}"
    u11, u22, u33, u12, u13, u23 = u6
    return (
        f"ANISOU{serial:5d} {afield}{alt:1s}{resname:>3s} {chain:1s}{resseq:4d}  "
        f"{u11:7d}{u22:7d}{u33:7d}{u12:7d}{u13:7d}{u23:7d}      {elem:>2s}  \n"
    )


def _make_remark3_header(rwork_hdr: float, rfree_hdr: float, bin_rfrees: tuple[float, float, float]) -> str:
    return (
        "REMARK   3   RESOLUTION RANGE HIGH (ANGSTROMS) : 0.960\n"
        f"REMARK   3   R VALUE            (WORKING SET) : {rwork_hdr:.4f}\n"
        f"REMARK   3   FREE R VALUE                     : {rfree_hdr:.4f}\n"
        "REMARK   3   FREE R VALUE TEST SET COUNT      : 1500\n"
        "REMARK   3   BIN  RESOLUTION RANGE  COMPL.    NWORK NFREE   RWORK  RFREE  CCWORK CCFREE\n"
        f"REMARK   3     1  25.0000 -  1.8000   0.99     9500   500  0.0250 {bin_rfrees[0]:.4f}   0.999  0.998\n"
        f"REMARK   3     2   1.8000 -  1.2000   0.99     9500   500  0.0280 {bin_rfrees[1]:.4f}   0.998  0.997\n"
        f"REMARK   3     3   1.2000 -  0.9600   0.98     9500   500  0.0320 {bin_rfrees[2]:.4f}   0.996  0.995\n"
        "REMARK   3\n"
    )


def _make_tangled_tripeptide_pdb(invert_res2: bool = True, header_prefix: str = "") -> str:
    """
    Build a 2-conformer (`A`/`B`, 0.50/0.50) Ala1-Ala2-Ala3 tripeptide in `P 21 21 21`.
    When `invert_res2=True`, residue 2 has its `A` and `B` labels inverted relative to
    pathways 1 and 3 (creating two `> 2.1 A` stretched peptide bonds).
    """
    lines = [header_prefix] if header_prefix else []
    lines.append("CRYST1   40.000   40.000   40.000  90.00  90.00  90.00 P 21 21 21    4\n")
    s = 1
    for idx_r, rsq in enumerate((1, 2, 3)):
        x0 = idx_r * 3.81 + 5.0
        y_base = 5.0 + idx_r * 1.12
        for p_idx, y_off in ((0, 0.00), (1, 1.50)):
            if invert_res2 and rsq == 2:
                alt = "B" if p_idx == 0 else "A"
            else:
                alt = "A" if p_idx == 0 else "B"
            coords = [
                ("N", (x0 + 0.00, y_base + y_off, 5.00), "N"),
                ("CA", (x0 + 1.46, y_base + y_off, 5.00), "C"),
                ("C", (x0 + 2.48, y_base + 1.12 + y_off, 5.00), "C"),
                ("O", (x0 + 2.12, y_base + 2.30 + y_off, 5.00), "O"),
                ("CB", (x0 + 1.68, y_base - 0.85 + y_off, 6.25), "C"),
            ]
            for nm, xyz, el in coords:
                lines.append(_pdb_atom(s, nm, alt, "ALA", "A", rsq, xyz, occ=0.50, elem=el))
                s += 1

    # Water 101: 2.80 A H-bond to pathway-0 O of residue 2
    lines.append(_pdb_atom(s, "O", "B", "HOH", "S", 101, (10.93, 8.42, 7.80), occ=0.50, elem="O", record="HETATM"))
    s += 1
    # Water 102: severe steric clash inside residue 1 CA
    lines.append(_pdb_atom(s, "O", "A", "HOH", "S", 102, (6.46, 5.50, 5.10), occ=0.50, elem="O", record="HETATM"))
    lines.append("END\n")
    return "".join(lines)


def _make_pinch_disulfide_pentapeptide_pdb() -> str:
    """
    Build a 5-residue 2-conformer (`A`/`B`) peptide `Cys1-Val2-Ala3-Ser4-Cys5` where:
      - Residue 3 sits at a tight `< 0.05 A` spatial pinch hinge (`y_off = 0.02 A`),
      - `Cys1` and `Cys5` form a `2.04 A` disulfide bridge (`SG..SG`),
      - `Val2` has a split sidechain (`sc_sep > 0.45 A`, `ca_sep = 0.06 A`),
    so `enumerate_pinch_and_superdomain_candidates` must discover `ss_`, `sc_`, `seg_`, and `ssdom_` moves.
    """
    lines = ["CRYST1   42.000   42.000   42.000  90.00  90.00  90.00 P 21 21 21    4\n"]
    s = 1
    resnames = ["CYS", "VAL", "ALA", "SER", "CYS"]
    # Backbone separations flare at ends (`0.40 A`), pinch at residue 3 (`0.02 A`), flare again (`0.40 A`)
    bb_offsets = [0.35, 0.06, 0.02, 0.08, 0.35]

    for idx_r, (rnm, dy_bb) in enumerate(zip(resnames, bb_offsets)):
        rsq = idx_r + 1
        x0 = idx_r * 3.81 + 6.0
        y_base = 6.0 + idx_r * 1.12
        for p_idx in (0, 1):
            alt = "A" if p_idx == 0 else "B"
            y_off = 0.0 if p_idx == 0 else dy_bb
            atoms = [
                ("N", (x0 + 0.00, y_base + y_off, 5.00), "N"),
                ("CA", (x0 + 1.46, y_base + y_off, 5.00), "C"),
                ("C", (x0 + 2.48, y_base + 1.12 + y_off, 5.00), "C"),
                ("O", (x0 + 2.12, y_base + 2.30 + y_off, 5.00), "O"),
            ]
            if rnm == "ALA":
                atoms.append(("CB", (x0 + 1.68, y_base - 0.85 + y_off, 6.25), "C"))
            elif rnm == "SER":
                atoms.append(("CB", (x0 + 1.68, y_base - 0.85 + y_off, 6.25), "C"))
                atoms.append(("OG", (x0 + 2.20, y_base - 2.05 + (0.45 * p_idx), 6.05), "O"))
            elif rnm == "VAL":
                sc_shift = 0.0 if p_idx == 0 else 0.55
                atoms.append(("CB", (x0 + 1.68, y_base - 0.85 + y_off, 6.25), "C"))
                atoms.append(("CG1", (x0 + 0.85 + sc_shift, y_base - 2.05, 6.40), "C"))
                atoms.append(("CG2", (x0 + 3.05, y_base - 1.20 + sc_shift, 6.50), "C"))
            elif rnm == "CYS":
                # Place Cys1 SG near (14.5, 8.0, 8.2) and Cys5 SG at 2.04 A across the bridge
                sg_y = 8.00 + (0.32 * p_idx)
                if rsq == 1:
                    cb_xyz = (x0 + 1.85, y_base + 0.30 + y_off, 6.35)
                    sg_xyz = (13.50, sg_y, 7.60)
                else:
                    cb_xyz = (x0 + 1.10, y_base - 0.40 + y_off, 6.35)
                    sg_xyz = (15.54, sg_y, 7.60)  # 2.040 A from Cys1 SG
                atoms.append(("CB", cb_xyz, "C"))
                atoms.append(("SG", sg_xyz, "S"))

            for nm, xyz, el in atoms:
                lines.append(_pdb_atom(s, nm, alt, rnm, "A", rsq, xyz, occ=0.50, elem=el))
                s += 1

    lines.append("END\n")
    return "".join(lines)


def _make_his_cterm_pdb() -> str:
    """Build a 2-conformer His10 (`M` orientation `chi2 < 0`) + C-terminal Ala11 with `OXT` + `ANISOU`."""
    lines = ["CRYST1   35.000   35.000   35.000  90.00  90.00  90.00 C 1 2 1       4\n"]
    s = 1
    for alt, occ, dy in (("A", 0.60, 0.0), ("B", 0.40, 0.35)):
        his_atoms = [
            ("N", (5.00, 5.00 + dy, 5.00), "N"),
            ("CA", (6.46, 5.00 + dy, 5.00), "C"),
            ("C", (7.05, 6.41 + dy, 5.00), "C"),
            ("O", (6.35, 7.42 + dy, 5.00), "O"),
            ("CB", (7.00, 4.20 + dy, 6.20), "C"),
            ("CG", (6.55, 4.75 + dy, 7.52), "C"),
            ("ND1", (7.28, 5.75 + dy, 8.12), "N"),
            ("CD2", (5.48, 4.42 + dy, 8.28), "C"),
            ("CE1", (6.68, 6.05 + dy, 9.25), "C"),
            ("NE2", (5.58, 5.25 + dy, 9.38), "N"),
            ("HD2", (4.70, 3.72 + dy, 8.05), "H"),
            ("HE1", (7.02, 6.78 + dy, 9.95), "H"),
        ]
        for nm, xyz, el in his_atoms:
            lines.append(_pdb_atom(s, nm, alt, "HIS", "A", 10, xyz, occ=occ, elem=el))
            if el != "H":
                lines.append(_pdb_anisou(s, nm, alt, "HIS", "A", 10, (1400, 1100, 900, 120, -80, 50), elem=el))
            s += 1

    for alt, occ, dy in (("A", 0.60, 0.0), ("B", 0.40, 0.35)):
        ala_atoms = [
            ("N", (8.37, 6.48 + dy, 5.00), "N"),
            ("CA", (9.08, 7.75 + dy, 5.00), "C"),
            ("C", (10.58, 7.55 + dy, 5.00), "C"),
            ("O", (11.08, 6.42 + dy, 5.00), "O"),
            ("OXT", (11.25, 8.60 + dy, 5.00), "O"),
            ("CB", (8.65, 8.58 + dy, 6.21), "C"),
        ]
        for nm, xyz, el in ala_atoms:
            lines.append(_pdb_atom(s, nm, alt, "ALA", "A", 11, xyz, occ=occ, elem=el))
            s += 1

    lines.append("END\n")
    return "".join(lines)


class TestConfigAndSourceme(unittest.TestCase):
    def test_template_and_mixed_syntax_parsing(self):
        tmpl = REPO_ROOT / "compute_settings.sourceme.template"
        self.assertTrue(tmpl.is_file())
        parsed = parse_sourceme_file(tmpl)
        self.assertEqual(parsed["phenix_refine"], "phenix.refine")
        self.assertEqual(parsed["omp_threads"], 1)

        mixed = """
        #! /bin/tcsh -f
        # comment line
        set max_workers = 12 # inline comment
        export PHENIX_REFINE="custom.phenix.refine"
        eff_list = ( a.eff b.eff 3.5 )
        if ( $?SOME_GUARD ) then
            set max_workers = 999
        endif
        """
        d = parse_sourceme_text(mixed)
        self.assertEqual(d["max_workers"], 12)
        self.assertEqual(d["PHENIX_REFINE"], "custom.phenix.refine")
        self.assertEqual(d["eff_list"], ["a.eff", "b.eff", 3.5])

        with tempfile.TemporaryDirectory() as td:
            cfg_file = os.path.join(td, "compute_settings.sourceme")
            with open(cfg_file, "w", encoding="utf-8") as fh:
                fh.write(mixed)
            cfg = ComputeSettings.load(cwd=td)
            self.assertEqual(cfg.max_workers, 12)
            self.assertEqual(cfg.phenix_refine, "custom.phenix.refine")


class TestSymmetryAndAssignment(unittest.TestCase):
    def test_triclinic_and_monoclinic_symmetry(self):
        sym = CrystalSymmetry((32.0, 38.0, 44.0, 82.0, 104.5, 96.0), "C 1 2 1")
        self.assertEqual(len(sym.ops), 4)
        p = (5.2, -3.7, 11.4)
        p_rt = sym.to_cart(sym.to_frac(p))
        self.assertLess(dist3(p, p_rt), 1e-10)
        fx, fy, fz = sym.to_frac(p)
        mate = sym.to_cart((-fx + 0.5, fy + 0.5, -fz + 1.0))
        d_sym, _ = sym.min_sym_dist(p, mate, allow_same_asu=False)
        self.assertLess(d_sym, 1e-9)

    def test_linear_sum_assignment_pure(self):
        cost = [
            [9.0, 1.5, 7.0, 4.0],
            [2.0, 8.0, 1.0, 6.0],
            [5.0, 3.0, 6.0, 0.5],
        ]
        rows, cols = linear_sum_assignment_pure(cost)
        self.assertEqual(rows, [0, 1, 2])
        self.assertEqual(cols, [1, 2, 3])


class TestUntangleAndBouquetWaters(unittest.TestCase):
    def test_untangle_tripeptide_and_water_voter(self):
        with tempfile.TemporaryDirectory() as td:
            in_pdb = os.path.join(td, "tangled.pdb")
            out_pdb = os.path.join(td, "untangled.pdb")
            log_json = os.path.join(td, "log.json")
            with open(in_pdb, "w", encoding="utf-8") as fh:
                fh.write(_make_tangled_tripeptide_pdb())

            rc = cli_main([
                "--quiet",
                "untangle",
                in_pdb,
                out_pdb,
                "--water-bouquet-vote",
                "--json-log",
                log_json,
            ])
            self.assertEqual(rc, 0)
            with open(log_json, "r", encoding="utf-8") as fh:
                data = json.load(fh)

            self.assertLess(data["final"]["bond_z2"], data["initial"]["bond_z2"] * 0.05)
            self.assertEqual(data["final"]["skip_link_vetoes"], 0)

            wvote = data["water_bouquet_vote"]
            self.assertEqual(wvote["n_input_active"], 2)
            self.assertEqual(wvote["n_kept"], 1)
            self.assertEqual(wvote["n_repulsive_dropped"], 1)

            audit = verify_water_tether_and_occ(out_pdb)
            self.assertEqual(audit["n_violations"], 0)


class TestCommonScaleNatsAndPinchEnumeration(unittest.TestCase):
    def test_euler_characteristic_and_rfactor_nats_math(self):
        # 1. Background noise peak (~4.3 sigma in 14,000 A^3 ASU at 0.96 A) has 0.0 look-elsewhere surprisal
        ec_noise = euler_char_surprisal_3d(u_max=4.30, v_asu=14000.0, d_min=0.96)
        self.assertEqual(ec_noise["s_ec_peak"], 0.0)

        # 2. Genuine 5.85 sigma difference-map spike incurs a multi-nat Euler-characteristic penalty
        ec_spike = euler_char_surprisal_3d(u_max=5.85, v_asu=14000.0, d_min=0.96, tail_e=1.0)
        self.assertGreater(ec_spike["s_ec_peak"], 2.5)
        self.assertAlmostEqual(ec_spike["s_ec"], ec_spike["s_ec_peak"] + 0.35, places=3)

        # 3. Shell-weighted R-free nat gain across pinch hinge (3.16% -> 3.14%, N_free=1560)
        sr = rfactor_nat_gain(0.03160, 0.03140, n_free=1560, rwork_base=0.02810, rwork_cand=0.02795, alpha_eff=0.15)
        self.assertGreater(sr, 2.5)
        sg = geometry_nat_gain(53.0, 52.2, nb_phys_base=4.0, nb_phys_cand=2.8)
        self.assertAlmostEqual(sg, 0.50 * 0.8 + 0.25 * 1.2, places=6)

        # 4. Pinch-hinge acceptance gate accepts X-ray/EC-improving move and refuses topology-breaking move
        base_g = {"wE": 53.0, "nb_phys": [3.2], "terms": {"BOND": {"N": 500}, "ANGLE": {"N": 680}, "OMEGA": {"N": 63}, "RAMA": {"N": 62}, "CHIR": {"N": 70}}}
        cand_g = {"wE": 53.4, "nb_phys": [2.2], "terms": {"BOND": {"N": 500}, "ANGLE": {"N": 680}, "OMEGA": {"N": 63}, "RAMA": {"N": 62}, "CHIR": {"N": 70}}}
        base_r = {"rfree_prec": 0.03162, "rwork_prec": 0.02810, "n_free": 1560}
        cand_r = {"rfree_prec": 0.03141, "rwork_prec": 0.02794, "n_free": 1560}
        m = joint_nat_gain(base_r, base_g, ec_spike, cand_r, cand_g, ec_noise, alpha_eff=0.15)
        self.assertGreater(m["tot_nats"], 4.0)
        self.assertTrue(is_candidate_acceptable(base_g, cand_g, m))

        broken_g = dict(cand_g, terms={**cand_g["terms"], "BOND": {"N": 499}})
        self.assertFalse(is_candidate_acceptable(base_g, broken_g, m))

    def test_remark3_shell_precision_and_cli_nats_score(self):
        with tempfile.TemporaryDirectory() as td:
            base_pdb = os.path.join(td, "base.pdb")
            good_pdb = os.path.join(td, "good.pdb")
            out_json = os.path.join(td, "nats.json")

            # Both have identical rounded 4-decimal header R-free 0.0315, while good_pdb improves high-res shell!
            hdr_base = _make_remark3_header(0.0281, 0.0315, (0.0290, 0.0315, 0.0349))
            hdr_good = _make_remark3_header(0.0280, 0.0315, (0.0290, 0.0314, 0.0335))
            with open(base_pdb, "w", encoding="utf-8") as fh:
                fh.write(_make_tangled_tripeptide_pdb(invert_res2=True, header_prefix=hdr_base))
            with open(good_pdb, "w", encoding="utf-8") as fh:
                fh.write(_make_tangled_tripeptide_pdb(invert_res2=False, header_prefix=hdr_good))

            rb = parse_pdb_precise_rfactors(base_pdb)
            rg = parse_pdb_precise_rfactors(good_pdb)
            self.assertEqual(rb["n_bins"], 3)
            self.assertEqual(rb["n_free"], 1500)
            self.assertAlmostEqual(rb["rfree_prec"], (0.0290 + 0.0315 + 0.0349) / 3.0, places=6)
            self.assertLess(rg["rfree_prec"], rb["rfree_prec"] - 0.0004)

            pair = score_pair_nats(base_pdb, good_pdb)
            self.assertTrue(pair["acceptable"])
            self.assertGreater(pair["metrics"]["tot_nats"], 10.0)

            # CLI `nats-score --gate-exit-code` returns 0 when candidate wins and 2 when reversed!
            rc_accept = cli_main(["--quiet", "nats-score", base_pdb, good_pdb, "--gate-exit-code", "--json-out", out_json])
            self.assertEqual(rc_accept, 0)
            self.assertTrue(json.loads(Path(out_json).read_text(encoding="utf-8"))["acceptable"])

            rc_refuse = cli_main(["--quiet", "nats-score", good_pdb, base_pdb, "--gate-exit-code"])
            self.assertEqual(rc_refuse, 2)

    def test_pinch_and_disulfide_superdomain_enumeration(self):
        with tempfile.TemporaryDirectory() as td:
            pdb_p = os.path.join(td, "pinch_ss.pdb")
            with open(pdb_p, "w", encoding="utf-8") as fh:
                fh.write(_make_pinch_disulfide_pentapeptide_pdb())

            cands, base_mdl, _ = enumerate_pinch_and_superdomain_candidates(pdb_p, max_dcov=120.0)
            kinds = {c["kind"] for c in cands}
            self.assertIn("ss", kinds)
            self.assertIn("sc", kinds)
            self.assertIn("seg1", kinds)
            self.assertIn("seg2", kinds)

            # Applying the same 2-state swap twice returns exact baseline heavy-atom coordinates
            seg2_cand = next(c for c in cands if c["kind"] == "seg2")
            m2 = base_mdl.clone()
            apply_candidate_spec(m2, seg2_cand["spec"])
            apply_candidate_spec(m2, seg2_cand["spec"])
            for r0, r1 in zip(base_mdl.protein_residues, m2.protein_residues):
                for an in r0.heavy_names:
                    for L in ("A", "B"):
                        self.assertAlmostEqual(
                            dist3(r0.get_heavy_xyz_by_letter(an, L), r1.get_heavy_xyz_by_letter(an, L)),
                            0.0,
                            places=6,
                        )


class TestHydrogensHistidinesAndFK(unittest.TestCase):
    def test_his_flip_tautomer_anisou_and_nh2(self):
        with tempfile.TemporaryDirectory() as td:
            in_pdb = os.path.join(td, "his_in.pdb")
            h_pdb = os.path.join(td, "his_h.pdb")
            out_pdb = os.path.join(td, "his_out.pdb")
            with open(in_pdb, "w", encoding="utf-8") as fh:
                fh.write(_make_his_cterm_pdb())

            h_stats = reconcile_riding_hydrogens(in_pdb, h_pdb)
            self.assertGreaterEqual(h_stats["added_h"], 8)

            res = configure_histidines_and_cterm(
                h_pdb,
                out_pdb,
                his_states={("A", 10): "HID"},
                force_orientations={("A", 10): "P"},
                amidate_chains={"A"},
            )
            self.assertEqual(len(res["flipped_alts"]), 2)

            entries = parse_pdb_conformer_blocks(out_pdb)
            his_a = {e["name"]: e for e in entries if e["kind"] == "atom" and e["resseq"] == 10 and e["alt"] == "A"}
            chi2_new = dihedral_deg(his_a["CA"]["xyz"], his_a["CB"]["xyz"], his_a["CG"]["xyz"], his_a["ND1"]["xyz"])
            self.assertGreater(chi2_new, 0.0)
            self.assertIn("HD1", his_a)
            self.assertNotIn("HE2", his_a)
            self.assertAlmostEqual(dist3(his_a["ND1"]["xyz"], his_a["HD1"]["xyz"]), 0.860, delta=0.005)

            u = his_a["ND1"]["u_mat"]
            self.assertAlmostEqual(u[0][0] + u[1][1] + u[2][2], 1400 + 1100 + 900, delta=3)

            nh2_atoms = [e for e in entries if e["kind"] == "atom" and e["resname"] == "NH2"]
            self.assertEqual(len(nh2_atoms), 6)

            upd = apply_chi_angles_to_conformer(
                [e for e in entries if e["kind"] == "atom" and e["resseq"] == 10 and e["alt"] == "A"],
                "HIS",
                (-65.0, -80.0),
            )
            cg_new = upd[id(his_a["CG"])][0]
            nd1_new = upd[id(his_a["ND1"])][0]
            self.assertAlmostEqual(dist3(cg_new, nd1_new), dist3(his_a["CG"]["xyz"], his_a["ND1"]["xyz"]), places=6)


class TestInverseKinematics(unittest.TestCase):
    def test_closed_form_arg_and_glu_ik(self):
        arg_base = {
            "N": (0.0, 1.46, 0.0),
            "CA": (0.0, 0.0, 0.0),
            "C": (1.52, 0.0, 0.0),
            "CB": (-0.52, -0.75, 1.23),
            "CG": (-0.10, -2.21, 1.28),
            "CD": (-0.65, -2.96, 2.48),
            "NE": (-0.22, -4.36, 2.48),
            "CZ": (-0.68, -5.24, 3.37),
            "NH1": (-1.52, -4.85, 4.31),
            "NH2": (-0.25, -6.50, 3.32),
        }
        target_chis = (-65.0, 175.0, -62.0, 105.0)
        dst_arg = set_heavy_chis(arg_base, "ARG", target_chis)
        branches = solve_multi_branch_ik(arg_base, dst_arg, "ARG")
        self.assertGreaterEqual(len(branches), 1)
        best_err = min(max_chi_diff(br, target_chis) for br in branches)
        self.assertLess(best_err, 2.5)
        min_cz_err = min(dist3(set_heavy_chis(arg_base, "ARG", br)["CZ"], dst_arg["CZ"]) for br in branches)
        self.assertLess(min_cz_err, 0.08)

        glu_base = {
            "N": (0.0, 1.46, 0.0),
            "CA": (0.0, 0.0, 0.0),
            "C": (1.52, 0.0, 0.0),
            "CB": (-0.52, -0.75, 1.23),
            "CG": (-0.10, -2.21, 1.28),
            "CD": (-0.64, -2.95, 2.49),
            "OE1": (-1.45, -2.40, 3.24),
            "OE2": (-0.24, -4.11, 2.68),
        }
        glu_target = (-68.0, -172.0, 40.0)
        dst_glu = set_heavy_chis(glu_base, "GLU", glu_target)
        glu_branches = solve_multi_branch_ik(glu_base, dst_glu, "GLU")
        self.assertGreaterEqual(len(glu_branches), 2)
        self.assertLess(min(max_chi_diff(br, glu_target) for br in glu_branches), 2.5)


class TestZeroInfrastructureAndRenameHygieneAudit(unittest.TestCase):
    def test_no_hardcoded_local_paths_secrets_or_deprecated_symbols(self):
        """Ensure no local user paths, private IPs, credential tokens, or untracked .sourceme files exist in the repo."""
        import re

        forbidden_patterns = [
            (r"C:\\Users\\", "Windows user home path"),
            (r"/Users/[A-Za-z0-9_.-]+/", "macOS user home path"),
            (r"/mnt/[a-z]/Users/", "WSL mounted Windows user path"),
            (r"\\\\wsl\.localhost\\", "WSL UNC path"),
            (r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b", "private RFC1918 IPv4 address"),
            (r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b", "GitHub token"),
            (r"\bgithub_pat_[A-Za-z0-9_]{20,}\b", "GitHub fine-grained token"),
            (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key block"),
            (r"\bAuto" + r"RopeOptimizer\b", "deprecated optimizer class name"),
            (r"\bAUTO_" + r"ROPE_CONFIG\b", "deprecated config env var"),
        ]
        compiled = [(re.compile(pat), desc) for pat, desc in forbidden_patterns]
        skip_dirs = {"__pycache__", ".git", ".pytest_cache", "build", "dist"}
        violations = []

        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.endswith(".egg-info")]
            for fn in files:
                fpath = Path(root) / fn
                rel = fpath.relative_to(REPO_ROOT)
                if fn == "compute_settings.sourceme" or fn.endswith(".local.sourceme"):
                    violations.append(f"{rel}: untracked site-local sourceme file present")
                text = fpath.read_text(encoding="utf-8", errors="replace")
                for cre, desc in compiled:
                    if cre.search(text):
                        violations.append(f"{rel}: matched forbidden pattern ({desc})")

        self.assertEqual(violations, [], msg="Security/hygiene violation(s) detected:\n" + "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
