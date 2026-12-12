# `auto_ginn` — Automated Multi-Conformer Macromolecular Untangling

`auto_ginn` is a self-contained, general-purpose Python package for diagnosing and untangling multi-conformer macromolecular crystal structures (`altloc` ensembles) across all 230 crystallographic space groups.

<p align="center">
  <img src="assets/auto_ginn_overview.svg" alt="auto_ginn overview: resolving tangled multi-conformer crystal structures on a Common Nat Scale" width="100%">
</p>

---

## Naming & Attribution — In Honor of Helen Ginn

`auto_ginn` is named in honor of **Helen Ginn**, whose **RoPE (*Representation of Protein Ensembles*)** work originated the central insight that persistent geometric strain and steric clashes in atomic-resolution multi-conformer crystal structures often arise from **topological conformer-label entanglement across local covalent hinges** rather than bad atomic coordinates—and can be resolved by reconnecting conformer trajectories consistently across the polypeptide graph.

We name this package **`auto_ginn`** (rather than `auto_rope`) to honor Helen Ginn's discovery while avoiding confusion with her torsion-space *RoPE* / *Vagabond* software ([`ginnm/rope`](https://github.com/ginnm/rope)):
- **`auto_ginn` operates directly in Cartesian PDB `altloc` space** across heterogeneous ("bouquet") conformer multiplicities ($K_r \ge 1$ varying per residue), pairing combinatorial covalent/steric graph untangling with the **Common-Scale Nat Objective** (`auto_ginn/nats.py`), Disguised-Bouquet solvent `altloc` voting (`auto_ginn/waters.py`), multi-conformer Ringer scans (`auto_ginn/ringer.py`, after Lang, Ng, Fraser, Corn, Echols, Sales, Holton & Alber, *Protein Sci.* **19**, 1420–1431, 2010), and closed-form multi-branch sidechain inverse kinematics (`auto_ginn/ik.py`).
- **Zero C++ / External Solver Dependencies:** Its core geometric untangler, pinch-hinge super-domain enumerator, Common-Scale Nat scoring math, crystallographic symmetry layer, riding-hydrogen/histidine toolkit, and Disguised-Bouquet water voter run in **100% pure Python 3 standard library**, while map-driven MTZ operations use `numpy` and `gemmi` (or `phenix.python`).

---

## Key Capabilities

1. **Stage 1 — Zero-Refinement Mode-A Altloc Untangling (`auto_ginn untangle`):**
   Permutes conformer `altloc` labels across split-residue covalent subtrees (`N-CA` / `CA-C` / `CB+`), arbitrary polypeptide segments, and coupled intra/inter-chain disulfide bridges (`Cys [CB, SG]`) while preserving the weighted atomic electron-density sum (`0.0000%` 0-cycle structure-factor change) and strictly vetoing residue-skipping (`|i - j| > 1`) non-sequential `C..N` links (`< 3.05 Å`).
2. **Stage 2 — Common-Scale Nat Scorer & Blind Pinch-Hinge Super-Domain Untangler (`auto_ginn nats-score`, `auto_ginn nats-untangle`, `auto_ginn hinges`):**
   Unites all-outlier restraint/steric geometry (`wE_v2` + `NB_phys`), 3D `mFo-DFc` Gaussian Random Field Excursion-Set Euler-Characteristic peak surprisal ($S_{\text{EC}}$), and 6-decimal shell-weighted `R-free` ($S_R$) onto one dimensionless natural-logarithm probability scale (**nats**, $-\ln P$) with zero empirical `wxc` weight, breaking sub-`0.08 Å` spatial pinch hinges via `B`-factor (`adp_similarity`) restraint coupling. See [`COMMON_SCALE_NATS.md`](COMMON_SCALE_NATS.md).
3. **Stage 3 — Disguised-Bouquet Water Conformer Voting (`auto_ginn waters`):**
   Assigns solvent `altloc` labels and Refmac-compatible occupancies (`q_w + sum_clash q_prot < 0.995`) across any space group using the **Disguised-Bouquet Principle**: when a full-occupancy macromolecular bouquet (`sum_M q_{r,M} >= 0.95`) lacks candidate letter `L`, one of its existing conformers must represent `L` in disguise (`max(0, min_M e_{w,r}(M))`), cleanly discriminating true H-bonded waters (`E* < -1.0 kcal/mol`) from clashing or dispersion-only dummy `O` atoms. See [`WATER_ALTLOC_RULES.md`](WATER_ALTLOC_RULES.md).
4. **Stage 4 — Multi-Conformer Ringer Scan (`auto_ginn ringer`):**
   Samples `2mFo-DFc` and `mFo-DFc` electron density around every conformer's own `[N, CA, C, CB]` stem while rotating riding hydrogens and `ANISOU` tensors (`U' = R U R^T`) exactly.
5. **Stage 5 — Multi-Branch Inverse Kinematics & Hold → Release (`auto_ginn ik-sweep`, `terminus-exchange`, `hold-release`):**
   Combines exact 4-branch closed-form IK (`Arg`, `Lys`), 2-branch closed-form IK (`Glu`, `Gln`), and multi-basin coordinate-descent IK (`1..2`-`\chi` sidechains) to test `reroute`, `remap`, and `transplant` moves against local `0.30 Å` IT92 electron-density residuals, paired with two-stage harmonic **Hold → Release** crystallographic refinement.
6. **General Riding-H, Histidine `M`/`P` Flip & `HID`/`HIE`/`HIP` Setup (`auto_ginn hydrogens`, `his-setup`):**
   Reconciles riding amide/N-terminal protons, flips histidine rings (`180°` around `CB–CG` with exact `ANISOU` rotation), places `HD1`/`HE2` tautomers, and builds optional C-terminal `NH2` amide caps across multi-chain, multi-conformer ensembles.

---

## Installation

```bash
git clone <repo-url> auto_ginn
cd auto_ginn

# Core pure-Python package (zero external dependencies):
pip install -e .

# With map/MTZ support for FOFCWT Euler-characteristic maps, Ringer & IK sweeps:
pip install -e ".[maps]"
```

You can also run `python -m auto_ginn.cli ...` (or `phenix.python -m auto_ginn.cli ...`) directly from a checkout without installing.

---

## Local & Cluster Compute Configuration (`compute_settings.sourceme`)

Following the `sourceme` convention from `bespoke_amber_restraints`, local executable paths, thread counts, scratch directories, and optional batch/scheduler flags live in an untracked `compute_settings.sourceme` file—keeping site-specific infrastructure completely out of version control:

```bash
cp compute_settings.sourceme.template compute_settings.sourceme
```

`auto_ginn` parses `compute_settings.sourceme` **directly in pure Python** (`auto_ginn/config.py`)—no `tcsh` or `bash` shell sourcing is required, though the file remains valid shell syntax (`set key = "value"`, `export KEY="value"`, or `key = "value"`). When no `compute_settings.sourceme` file is present, `auto_ginn` falls back automatically to standard `PATH` lookup and OS temporary directories.

```bash
auto_ginn check-config
auto_ginn --config /path/to/compute_settings.sourceme check-config
```

---

## Command-Line Quickstart

```bash
# 1. Zero-refinement Mode-A conformer untangling + Disguised-Bouquet water voting:
auto_ginn untangle input_ensemble.pdb untangled.pdb --water-bouquet-vote --json-log untangle.json

# 2. Standalone Common-Scale Nat gate comparing baseline vs candidate refined PDB/MTZ:
auto_ginn nats-score base_001.pdb cand_001.pdb \
    --base-mtz base_001.mtz --cand-mtz cand_001.mtz --json-out nat_verdict.json

# 3. Full blind pinch-hinge & disulfide super-domain Common-Scale Nat untangler:
auto_ginn nats-untangle input_ensemble.pdb reflections.mtz untangled_nats.pdb \
    --work-dir work_nats --eff refinement_params.eff --refine-rounds 8 --macrocycles 6

# 4. Standalone Disguised-Bouquet water voting & Refmac/tether verification:
auto_ginn waters input_ensemble.pdb waters_clean.pdb --e-cut -1.0
auto_ginn waters waters_clean.pdb --verify-only

# 5. Histidine ring orientation (M: chi2 < 0, P: chi2 > 0) & HID/HIE/HIP setup:
auto_ginn his-setup untangled.pdb protonated.pdb \
    --orient A:54=M --state A:54=HID --remediate-waters

# 6. Multi-conformer Ringer rotamer scan against a refinement map MTZ:
auto_ginn ringer protonated.pdb refine_001.mtz --out-json ringer_hits.json \
    --apply-top 5 --out-pdb ringer_top5.pdb

# 7. Multi-branch IK pair density sweep (reroute + remap + transplant):
auto_ginn ik-sweep protonated.pdb refine_001.mtz --out-json ik_moves.json \
    --apply-disjoint --out-pdb ik_candidate.pdb

# 8. Explicit bouquet terminus exchange + harmonic Hold -> Release refinement:
auto_ginn terminus-exchange protonated.pdb ex_asp9.pdb --swap A:9:C:N --out-json ex_asp9.json
auto_ginn hold-release ex_asp9.pdb reflections.mtz \
    --hold-selection "(chain A and resseq 9 and (altloc C or altloc N) and (name CG or name OD1 or name OD2))" \
    --work-dir work_ex_asp9 --hold-mc 2 --release-mc 3
```

---

## Python API Example

```python
from auto_ginn import (
    AutoGinnOptimizer,
    ComputeSettings,
    EnergyEvaluator,
    StructureModel,
    euler_char_surprisal_3d,
    joint_nat_gain,
    remediate_pdb_waters_bouquet,
    verify_water_tether_and_occ,
)

cfg = ComputeSettings.load()  # reads ./compute_settings.sourceme if present

model = StructureModel.from_pdb("input_ensemble.pdb")
ev = EnergyEvaluator(model)
opt = AutoGinnOptimizer(model, ev, verbose=True)
init_bd, final_bd = opt.run(max_sweeps=8, optimize_waters=False)
model.write_pdb("stage1_untangled.pdb")

wat_summary = remediate_pdb_waters_bouquet("stage1_untangled.pdb", "clean_untangled.pdb", e_cut=-1.0)
audit = verify_water_tether_and_occ("clean_untangled.pdb")
assert audit["n_violations"] == 0

# Evaluate 3D mFo-DFc peak surprisal in nats at 0.96 A over a 14,000 A^3 ASU:
ec_base = euler_char_surprisal_3d(u_max=5.75, v_asu=14000.0, d_min=0.96)
ec_cand = euler_char_surprisal_3d(u_max=4.95, v_asu=14000.0, d_min=0.96)
```

---

## Running the Test Suite

```bash
python -B -m unittest discover -s tests -v
```

---

## License

Released under the MIT License (`LICENSE`).
