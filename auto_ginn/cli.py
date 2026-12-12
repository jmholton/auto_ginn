"""
cli.py — Unified command-line interface for `auto_ginn`.

Named in honor of Helen Ginn's discovery of topological conformer-label entanglement
in atomic-resolution macromolecular ensembles.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from . import __version__
from .config import ComputeSettings
from .core import AutoGinnOptimizer, EnergyEvaluator, StructureModel
from .hinge_domains import (
    apply_domain_swap,
    compute_peptide_swap_costs,
    detect_hinge_valleys,
    enumerate_hinge_and_ssdom_candidates,
)
from .hydrogens import configure_histidines_and_cterm, reconcile_riding_hydrogens
from .nats import run_nat_untangle, score_pair_nats
from .waters import remediate_pdb_waters_bouquet, verify_water_tether_and_occ


def _parse_chain_res_kv(spec: str) -> tuple[tuple[str, int], str]:
    """Parse `CHAIN:RESSEQ=VALUE` (or `RESSEQ=VALUE` defaulting to chain `A`)."""
    if "=" not in spec:
        raise ValueError(f"Expected '[CHAIN:]RESSEQ=VALUE', got {spec!r}")
    lhs, val = spec.split("=", 1)
    if ":" in lhs:
        ch, r_str = lhs.split(":", 1)
        ch = ch.strip() or " "
    else:
        ch, r_str = "A", lhs
    return (ch, int(r_str)), val.strip()


def _parse_swap_spec(spec: str) -> tuple[str, int, str, str]:
    """Parse `CHAIN:RESSEQ:ALTA:ALTB` (e.g. `A:9:C:N`)."""
    parts = spec.split(":")
    if len(parts) != 4:
        raise ValueError(f"Expected 'CHAIN:RESSEQ:ALTA:ALTB', got {spec!r}")
    ch = parts[0].strip() or " "
    return ch, int(parts[1]), parts[2].strip(), parts[3].strip()


def _cmd_untangle(args: argparse.Namespace) -> int:
    t0_model = StructureModel.from_pdb(args.in_pdb)
    ev = EnergyEvaluator(
        t0_model,
        geo_path=args.geo,
        w_clash=args.w_clash,
        pep_link_bonus=args.pep_bonus,
        ss_link_bonus=args.ss_bonus,
        skip_link_cutoff=args.skip_cutoff,
    )
    opt = AutoGinnOptimizer(t0_model, ev, verbose=not args.quiet)

    if args.waters_only:
        init_bd = ev.total_energy_breakdown()
        opt.optimize_waters()
        final_bd = ev.total_energy_breakdown()
    else:
        init_bd, final_bd = opt.run(
            max_sweeps=args.max_sweeps,
            optimize_waters=(not args.no_waters and not args.water_bouquet_vote),
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_pdb)), exist_ok=True)
    if args.water_bouquet_vote and not args.no_waters:
        tmp_pdb = args.out_pdb + ".stage1_tmp.pdb"
        t0_model.write_pdb(tmp_pdb)
        try:
            wat_stats = remediate_pdb_waters_bouquet(
                tmp_pdb,
                args.out_pdb,
                drop_repulsive=True,
                apply_refmac_cap=True,
                e_cut=args.e_cut,
            )
        finally:
            if os.path.exists(tmp_pdb):
                os.remove(tmp_pdb)
    else:
        wat_stats = None
        t0_model.write_pdb(args.out_pdb)

    if args.json_log:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_log)), exist_ok=True)
        payload = {
            "in_pdb": args.in_pdb,
            "out_pdb": args.out_pdb,
            "initial": init_bd,
            "final": final_bd,
            "moves_count": len(opt.moves_log),
            "moves": opt.moves_log,
            "water_bouquet_vote": wat_stats,
        }
        with open(args.json_log, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    if not args.quiet:
        print(f"[auto_ginn] Wrote untangled model -> {args.out_pdb} ({len(opt.moves_log)} moves)")
    return 0


def _cmd_nats_score(args: argparse.Namespace) -> int:
    cfg = ComputeSettings.load(args.config)
    res = score_pair_nats(
        base_pdb=args.base_pdb,
        cand_pdb=args.cand_pdb,
        base_mtz=args.base_mtz,
        cand_mtz=args.cand_mtz,
        settings=cfg,
        wev2_script=args.wev2_script,
        alpha_eff=args.alpha_eff,
        skip_cutoff=args.skip_cutoff,
    )
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    if not args.quiet:
        m = res["metrics"]
        verdict = "ACCEPT" if res["acceptable"] else "REFUSE"
        print(
            f"[auto_ginn nats-score] {verdict} | tot_nats={m['tot_nats']:+.3f} "
            f"(dS_geom={m['geom_nats']:+.3f}, dS_EC={m['ec_g']:+.3f}, dS_R={m['r_nats']:+.3f}, "
            f"dRfree={-m['rf_g']:+.6f})"
        )
    return 0 if (res["acceptable"] or not args.gate_exit_code) else 2


def _cmd_nats_untangle(args: argparse.Namespace) -> int:
    cfg = ComputeSettings.load(args.config)
    res = run_nat_untangle(
        input_pdb=args.in_pdb,
        mtz_path=args.data_mtz,
        output_pdb=args.out_pdb,
        work_dir=args.work_dir,
        eff_files=args.eff or [],
        wev2_script=args.wev2_script,
        settings=cfg,
        stage1_first=not args.skip_stage1,
        refine_rounds=args.refine_rounds,
        macrocycles=args.macrocycles,
        wxc_scale=args.wxc_scale,
        seed=args.seed,
        rfree_label=args.rfree_label,
        workers=args.workers,
        j_wall=args.j_wall,
        max_dcov=args.max_dcov,
        max_candidates=args.max_candidates,
        max_seg_len=args.max_seg_len,
        skip_cutoff=args.skip_cutoff,
        alpha_eff=args.alpha_eff,
        cdl=not args.no_cdl,
        quiet=args.quiet,
    )
    if args.json_log:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_log)), exist_ok=True)
        with open(args.json_log, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    if not args.quiet:
        print(
            f"[auto_ginn nats-untangle] Completed {len(res['refine_history'])} accepted nat rounds -> {args.out_pdb}"
        )
    return 0


def _cmd_waters(args: argparse.Namespace) -> int:
    if args.verify_only:
        audit = verify_water_tether_and_occ(args.in_pdb)
        if not args.quiet:
            print(
                f"[auto_ginn waters] Audited {audit['n_waters']} active waters: "
                f"{len(audit['tether_violations'])} tether violations, "
                f"{len(audit['refmac_violations'])} Refmac occupancy violations."
            )
        if args.json_log:
            with open(args.json_log, "w", encoding="utf-8") as fh:
                json.dump(audit, fh, indent=2)
        return 0 if audit["n_violations"] == 0 else 2

    if not args.out_pdb:
        raise SystemExit("error: out_pdb is required unless --verify-only is passed")

    stats = remediate_pdb_waters_bouquet(
        args.in_pdb,
        args.out_pdb,
        drop_repulsive=not args.keep_repulsive,
        apply_refmac_cap=not args.no_refmac_cap,
        e_cut=args.e_cut,
    )
    audit = verify_water_tether_and_occ(args.out_pdb)
    stats["post_audit"] = audit

    if args.json_log:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_log)), exist_ok=True)
        with open(args.json_log, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)

    if not args.quiet:
        print(
            f"[auto_ginn waters] Input active={stats['n_input_active']} -> kept={stats['n_kept']} "
            f"(dropped={stats['n_repulsive_dropped']}, e_cut={args.e_cut:.2f} kcal/mol, "
            f"post_violations={audit['n_violations']}) -> {args.out_pdb}"
        )
    return 0


def _cmd_hydrogens(args: argparse.Namespace) -> int:
    stats = reconcile_riding_hydrogens(
        args.in_pdb,
        args.out_pdb,
        strip_anisou=args.strip_anisou,
        strip_labile_h=not args.keep_labile_h,
        nterm_h1=args.nterm_h1,
    )
    if not args.quiet:
        print(
            f"[auto_ginn hydrogens] added_h={stats['added_h']}, removed_labile_h={stats['removed_h']}, "
            f"renamed_h1={stats['renamed_h1']} -> {args.out_pdb}"
        )
    return 0


def _cmd_his_setup(args: argparse.Namespace) -> int:
    his_states = dict(_parse_chain_res_kv(s) for s in (args.state or []))
    orients = dict(_parse_chain_res_kv(s) for s in (args.orient or []))
    amidate = {c.strip() for c in (args.amidate_chain or []) if c.strip()}
    res = configure_histidines_and_cterm(
        args.in_pdb,
        args.out_pdb,
        his_states=his_states,
        force_orientations=orients,
        amidate_chains=amidate,
        remediate_waters=args.remediate_waters,
        water_e_cut=args.e_cut,
    )
    if not args.quiet:
        print(
            f"[auto_ginn his-setup] flipped_conformers={len(res['flipped_alts'])}, "
            f"states={len(his_states)}, amidated_chains={sorted(amidate)} -> {args.out_pdb}"
        )
    return 0


def _cmd_hinges(args: argparse.Namespace) -> int:
    L1, L2 = args.pair[0], args.pair[1]
    model = StructureModel.from_pdb(args.in_pdb)
    ev = EnergyEvaluator(model)
    junctions = compute_peptide_swap_costs(model, ev, L1=L1, L2=L2)
    valleys = detect_hinge_valleys(junctions, max_swap_cost=args.max_cost)
    cands = enumerate_hinge_and_ssdom_candidates(model, L1=L1, L2=L2, max_swap_cost=args.max_cost)

    if not args.quiet:
        print(
            f"[auto_ginn hinges] Pair {L1}<->{L2}: {len(valleys)} hinge valleys "
            f"(<= {args.max_cost:.1f}), {len(cands)} domain/ssdom candidates."
        )
        for v_i, val in enumerate(valleys, 1):
            rep = min(val, key=lambda x: x["swap_cost"])
            print(
                f"  valley {v_i}: chain {rep['chain']} res {val[0]['resseq_left']}..{val[-1]['resseq_right']} "
                f"(min swap_cost={rep['swap_cost']:.2f} at {rep['resseq_left']}-{rep['resseq_right']})"
            )

    if args.write_dir:
        os.makedirs(args.write_dir, exist_ok=True)
        for c in cands:
            swapped = apply_domain_swap(model, c["intervals"], L1=L1, L2=L2)
            swapped.write_pdb(os.path.join(args.write_dir, f"{c['name']}.pdb"))
        if not args.quiet:
            print(f"[auto_ginn hinges] Wrote {len(cands)} candidate PDBs to {args.write_dir}")
    return 0


def _cmd_ringer(args: argparse.Namespace) -> int:
    from .ringer import apply_rotamer_proposals_to_pdb, scan_pdb_rotamer_candidates

    proposals = scan_pdb_rotamer_candidates(
        args.in_pdb,
        args.map_mtz,
        min_2fo_sigma=args.min_2fo,
        min_fofc_sigma=args.min_fofc,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(proposals, fh, indent=2)

    if args.apply_top > 0 and args.out_pdb:
        chosen = []
        seen_conf = set()
        for p in proposals:
            key = (p["chain"], p["resseq"], p.get("icode", " "), p["alt"])
            if key in seen_conf:
                continue
            seen_conf.add(key)
            chosen.append(p)
            if len(chosen) >= args.apply_top:
                break
        apply_rotamer_proposals_to_pdb(args.in_pdb, chosen, args.out_pdb)
        if not args.quiet:
            print(f"[auto_ginn ringer] Applied {len(chosen)} disjoint rotamer proposals -> {args.out_pdb}")
    elif not args.quiet:
        print(f"[auto_ginn ringer] Found {len(proposals)} rotamer candidates.")
    return 0


def _cmd_ik_sweep(args: argparse.Namespace) -> int:
    from .ik import apply_ik_moves_to_pdb, sweep_ik_pairs_against_mtz

    proposals = sweep_ik_pairs_against_mtz(
        args.in_pdb,
        args.map_mtz,
        pair_tip_cutoff=args.pair_cutoff,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(proposals, fh, indent=2)

    if args.apply_disjoint and args.out_pdb:
        disjoint = []
        used = set()
        for p in proposals:
            k1 = (p["chain"], p["resseq"], p.get("icode", " "), p["alt_a"])
            k2 = (p["chain"], p["resseq"], p.get("icode", " "), p["alt_b"])
            if k1 in used or k2 in used:
                continue
            used.add(k1)
            used.add(k2)
            disjoint.append(p)
        hold_sel = apply_ik_moves_to_pdb(args.in_pdb, disjoint, args.out_pdb)
        if not args.quiet:
            print(f"[auto_ginn ik-sweep] Applied {len(disjoint)} disjoint IK moves -> {args.out_pdb}")
            if hold_sel:
                print(f"[auto_ginn ik-sweep] Hold selection: {hold_sel}")
    elif not args.quiet:
        print(f"[auto_ginn ik-sweep] Found {len(proposals)} density-improving IK pair moves.")
    return 0


def _cmd_terminus_exchange(args: argparse.Namespace) -> int:
    from .ik import build_terminus_exchange_pdb

    exchanges = [_parse_swap_spec(s) for s in args.swap]
    meta = build_terminus_exchange_pdb(
        args.in_pdb,
        args.out_pdb,
        exchanges=exchanges,
        max_pin_shift=args.max_pin_shift,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    if not args.quiet:
        print(f"[auto_ginn terminus-exchange] Exchanged {len(exchanges)} pair(s) -> {args.out_pdb}")
        print(f"[auto_ginn terminus-exchange] Hold selection: {meta['hold_selection']}")
    return 0


def _cmd_hold_release(args: argparse.Namespace) -> int:
    from .refine import run_hold_release_refinement

    cfg = ComputeSettings.load(args.config)
    res = run_hold_release_refinement(
        perturbed_pdb=args.perturbed_pdb,
        mtz_path=args.data_mtz,
        hold_selection=args.hold_selection,
        work_dir=args.work_dir,
        eff_files=args.eff or [],
        hold_macrocycles=args.hold_mc,
        release_macrocycles=args.release_mc,
        use_surfnturf_hold=args.surfnturf_hold,
        release_fpart_mtz=args.release_fpart,
        remediate_waters=not args.no_water_vote,
        water_e_cut=args.e_cut,
        settings=cfg,
    )
    if not args.quiet:
        print(
            f"[auto_ginn hold-release] Final={res['final_pdb']} "
            f"(Hold R={res['hold']['rwork']}/{res['hold']['rfree']} -> "
            f"Release R={res['release']['rwork']}/{res['release']['rfree']})"
        )
    return 0


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg = ComputeSettings.load(args.config)
    info = {
        "version": __version__,
        "source_path": cfg.source_path or "(built-in portable defaults)",
        "phenix_refine": cfg.phenix_refine,
        "phenix_python": cfg.phenix_python,
        "surfnturf_cmd": cfg.surfnturf_cmd,
        "geometry_scorer": cfg.geometry_scorer,
        "wev2_script": cfg.wev2_script,
        "scratch_root": cfg.resolve_scratch_root(),
        "max_workers": cfg.max_workers,
        "omp_threads": cfg.omp_threads,
        "srun_cpu": cfg.srun_cpu,
        "sbatch_cmd": cfg.sbatch_cmd,
        "batch_partition": cfg.batch_partition,
        "extra": cfg.extra,
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Named in honor of Helen Ginn's discovery of topological conformer-label entanglement.\n"
        "Local compute paths may be configured in './compute_settings.sourceme' (parsed directly\n"
        "by Python with no shell required; see 'compute_settings.sourceme.template')."
    )
    p = argparse.ArgumentParser(
        prog="auto_ginn",
        description="Automated multi-conformer macromolecular untangling, Common-Scale Nat scoring, water voting, Ringer & IK.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"auto_ginn {__version__}")
    p.add_argument("--config", default=None, help="Path to optional compute_settings.sourceme file")
    p.add_argument("--quiet", action="store_true", help="Suppress progress messages")

    sub = p.add_subparsers(dest="subcommand", required=True)

    # 1. untangle
    p_u = sub.add_parser("untangle", help="Zero-refinement covalent + steric Mode-A altloc untangling")
    p_u.add_argument("in_pdb", help="Input multi-conformer PDB")
    p_u.add_argument("out_pdb", help="Output untangled PDB")
    p_u.add_argument("--geo", default=None, help="Optional Phenix .geo restraint file")
    p_u.add_argument("--max-sweeps", type=int, default=8)
    p_u.add_argument("--w-clash", type=float, default=2.0)
    p_u.add_argument("--pep-bonus", type=float, default=60.0)
    p_u.add_argument("--ss-bonus", type=float, default=80.0)
    p_u.add_argument("--skip-cutoff", type=float, default=3.05, help="Residue-skipping C..N veto cutoff (A)")
    p_u.add_argument("--no-waters", action="store_true", help="Leave water altloc labels untouched")
    p_u.add_argument("--waters-only", action="store_true", help="Reassign waters only without protein swaps")
    p_u.add_argument("--water-bouquet-vote", action="store_true", help="Follow Stage 1 with Disguised-Bouquet water voting")
    p_u.add_argument("--e-cut", type=float, default=-1.0, help="Bouquet water energy threshold (kcal/mol)")
    p_u.add_argument("--json-log", default=None, help="Write JSON summary of untangling moves")
    p_u.set_defaults(func=_cmd_untangle)

    # 2. nats-score
    p_ns = sub.add_parser("nats-score", help="Compare baseline vs candidate refined PDB/MTZ on the Common-Scale Nat ruler")
    p_ns.add_argument("base_pdb", help="Baseline refined PDB")
    p_ns.add_argument("cand_pdb", help="Candidate refined PDB")
    p_ns.add_argument("--base-mtz", default=None, help="Optional baseline MTZ with FOFCWT/PHFOFCWT (or DELFWT/PHDELWT)")
    p_ns.add_argument("--cand-mtz", default=None, help="Optional candidate MTZ with FOFCWT/PHFOFCWT (or DELFWT/PHDELWT)")
    p_ns.add_argument("--wev2-script", default=None, help="Optional path to wE_v2.py (defaults to compute_settings.sourceme or built-in evaluator)")
    p_ns.add_argument("--alpha-eff", type=float, default=0.15)
    p_ns.add_argument("--skip-cutoff", type=float, default=3.05)
    p_ns.add_argument("--gate-exit-code", action="store_true", help="Exit with code 2 if candidate is refused by the nat gate")
    p_ns.add_argument("--json-out", default=None, help="Write JSON breakdown of nat components")
    p_ns.set_defaults(func=_cmd_nats_score)

    # 3. nats-untangle
    p_nu = sub.add_parser("nats-untangle", help="Multi-round blind pinch-hinge & disulfide super-domain Common-Scale Nat untangler")
    p_nu.add_argument("in_pdb", help="Input multi-conformer PDB")
    p_nu.add_argument("data_mtz", help="Diffraction data MTZ")
    p_nu.add_argument("out_pdb", help="Output untangled PDB")
    p_nu.add_argument("--work-dir", required=True, help="Working directory for candidate refinements")
    p_nu.add_argument("--eff", action="append", help="Optional Phenix .eff parameter file(s)")
    p_nu.add_argument("--wev2-script", default=None, help="Optional path to wE_v2.py")
    p_nu.add_argument("--skip-stage1", action="store_true", help="Skip initial 0-cycle Mode-A untangle sweep")
    p_nu.add_argument("--refine-rounds", type=int, default=8)
    p_nu.add_argument("--macrocycles", type=int, default=6)
    p_nu.add_argument("--wxc-scale", type=float, default=None)
    p_nu.add_argument("--seed", type=int, default=2679941)
    p_nu.add_argument("--rfree-label", default=None)
    p_nu.add_argument("--workers", type=int, default=None)
    p_nu.add_argument("--j-wall", type=float, default=28.0)
    p_nu.add_argument("--max-dcov", type=float, default=50.0)
    p_nu.add_argument("--max-candidates", type=int, default=185)
    p_nu.add_argument("--max-seg-len", type=int, default=0)
    p_nu.add_argument("--skip-cutoff", type=float, default=3.05)
    p_nu.add_argument("--alpha-eff", type=float, default=0.15)
    p_nu.add_argument("--no-cdl", action="store_true")
    p_nu.add_argument("--json-log", default=None)
    p_nu.set_defaults(func=_cmd_nats_untangle)

    # 4. waters
    p_w = sub.add_parser("waters", help="Disguised-Bouquet water conformer voting & tether/Refmac audit")
    p_w.add_argument("in_pdb", help="Input crystallographic PDB")
    p_w.add_argument("out_pdb", nargs="?", default=None, help="Output water-remediated PDB")
    p_w.add_argument("--e-cut", type=float, default=-1.0, help="Favorable water-pocket cutoff (kcal/mol)")
    p_w.add_argument("--keep-repulsive", action="store_true", help="Keep waters with E > e_cut instead of dropping")
    p_w.add_argument("--no-refmac-cap", action="store_true", help="Disable Refmac < 0.995 occupancy cap")
    p_w.add_argument("--verify-only", action="store_true", help="Audit tether and Refmac occupancy compliance only")
    p_w.add_argument("--json-log", default=None, help="Write per-water JSON decision log")
    p_w.set_defaults(func=_cmd_waters)

    # 5. hydrogens
    p_h = sub.add_parser("hydrogens", help="Reconcile riding backbone amide & N-terminal hydrogens")
    p_h.add_argument("in_pdb")
    p_h.add_argument("out_pdb")
    p_h.add_argument("--strip-anisou", action="store_true")
    p_h.add_argument("--keep-labile-h", action="store_true")
    p_h.add_argument("--nterm-h1", action="store_true", help="Name first N-terminal proton H1 instead of H")
    p_h.set_defaults(func=_cmd_hydrogens)

    # 6. his-setup
    p_his = sub.add_parser("his-setup", help="Configure histidine M/P ring flips, HID/HIE/HIP tautomers & C-term NH2")
    p_his.add_argument("in_pdb")
    p_his.add_argument("out_pdb")
    p_his.add_argument("--state", action="append", help="[CHAIN:]RESSEQ=HID|HIE|HIP|NONE (repeatable)")
    p_his.add_argument("--orient", action="append", help="[CHAIN:]RESSEQ=M|P (repeatable)")
    p_his.add_argument("--amidate-chain", action="append", help="Chain ID to convert C-terminal OXT -> NH2")
    p_his.add_argument("--remediate-waters", action="store_true", help="Re-vote waters after ring flip / protonation")
    p_his.add_argument("--e-cut", type=float, default=-1.0)
    p_his.set_defaults(func=_cmd_his_setup)

    # 7. hinges
    p_hg = sub.add_parser("hinges", help="Detect low-strain hinge valleys & disulfide super-domain candidates")
    p_hg.add_argument("in_pdb")
    p_hg.add_argument("--pair", nargs=2, default=["A", "B"], metavar=("L1", "L2"))
    p_hg.add_argument("--max-cost", type=float, default=26.0)
    p_hg.add_argument("--write-dir", default=None, help="Optional directory to write candidate domain-swapped PDBs")
    p_hg.set_defaults(func=_cmd_hinges)

    # 8. ringer
    p_rg = sub.add_parser("ringer", help="Multi-conformer Ringer electron-density rotamer scan (requires gemmi)")
    p_rg.add_argument("in_pdb")
    p_rg.add_argument("map_mtz", help="MTZ with 2FOFCWT/PH2FOFCWT (or FWT/PHWT) and FOFCWT/PHFOFCWT (or DELFWT/PHDELWT)")
    p_rg.add_argument("--min-2fo", type=float, default=0.45)
    p_rg.add_argument("--min-fofc", type=float, default=1.50)
    p_rg.add_argument("--out-json", default=None)
    p_rg.add_argument("--apply-top", type=int, default=0)
    p_rg.add_argument("--out-pdb", default=None)
    p_rg.set_defaults(func=_cmd_ringer)

    # 9. ik-sweep
    p_ik = sub.add_parser("ik-sweep", help="Multi-branch inverse kinematics reroute/remap/transplant density sweep")
    p_ik.add_argument("in_pdb")
    p_ik.add_argument("map_mtz")
    p_ik.add_argument("--pair-cutoff", type=float, default=4.5)
    p_ik.add_argument("--out-json", default=None)
    p_ik.add_argument("--apply-disjoint", action="store_true")
    p_ik.add_argument("--out-pdb", default=None)
    p_ik.set_defaults(func=_cmd_ik_sweep)

    # 10. terminus-exchange
    p_tx = sub.add_parser("terminus-exchange", help="Exchange bouquet sidechain termini in torsion space + distal pin")
    p_tx.add_argument("in_pdb")
    p_tx.add_argument("out_pdb")
    p_tx.add_argument("--swap", action="append", required=True, help="CHAIN:RESSEQ:ALTA:ALTB (repeatable)")
    p_tx.add_argument("--max-pin-shift", type=float, default=0.65)
    p_tx.add_argument("--out-json", default=None)
    p_tx.set_defaults(func=_cmd_terminus_exchange)

    # 11. hold-release
    p_hr = sub.add_parser("hold-release", help="Two-stage harmonic Hold -> unconstrained Release refinement")
    p_hr.add_argument("perturbed_pdb")
    p_hr.add_argument("data_mtz")
    p_hr.add_argument("--hold-selection", required=True, help="Phenix atom selection for harmonic hold")
    p_hr.add_argument("--work-dir", required=True)
    p_hr.add_argument("--eff", action="append", help="Optional Phenix .eff file(s)")
    p_hr.add_argument("--hold-mc", type=int, default=2)
    p_hr.add_argument("--release-mc", type=int, default=3)
    p_hr.add_argument("--surfnturf-hold", action="store_true", help="Predict dynamic surfNturf solvent for Hold stage")
    p_hr.add_argument("--release-fpart", default=None, help="Optional FPART/PHIPART MTZ for Release stage")
    p_hr.add_argument("--no-water-vote", action="store_true")
    p_hr.add_argument("--e-cut", type=float, default=-1.0)
    p_hr.set_defaults(func=_cmd_hold_release)

    # 12. check-config
    p_cc = sub.add_parser("check-config", help="Inspect resolved compute_settings.sourceme settings")
    p_cc.set_defaults(func=_cmd_check_config)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
