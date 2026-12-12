# Rules for Water `altloc` Naming & Occupancy Relative to Nearby Protein

This document specifies the physical and crystallographic rules used by `auto_ginn` (`auto_ginn/waters.py` and `auto_ginn/core.py`) to name, cap, filter, and audit solvent `altloc` conformer labels relative to nearby macromolecular conformers across any crystallographic space group.

---

## 1. Motivation: The Multi-Conformer Software Blind Spot

Standard macromolecular refinement and geometry validation programs (`phenix.refine` / `mmtbx` and `Refmac5`) evaluate nonbonded contacts only between atoms that:
1. Share the **same** `altloc` character ($L = M$), or
2. Have a **blank** `altloc` (`' '`) on at least one of the two atoms (with `Refmac5` additionally checking whether two different-`altloc` clashing atoms exceed `1.0` combined occupancy).

In a **heterogeneous ("bouquet") multi-conformer model**, different protein residues carry different subsets of `altloc` letters whose occupancies each sum to `1.00`:
- Suppose `Ile6` carries conformers `{B, C, D, Q}` ($\sum q = 1.00$, no `G`), while an adjacent surface loop carries `{A, G, M}`.
- In the real crystal, **100% of unit cells** contain one of `Ile6`'s `{B, C, D, Q}` conformers.
- Yet if a nearby water molecule is assigned `altloc G`, refinement software ignores **all** `G–B`, `G–C`, `G–D`, and `G–Q` interactions on `Ile6`. A water can sit directly inside `Ile6`'s sidechain or backbone with zero software clash penalty, or drift onto an "orphan" `altloc` letter absent from its entire first coordination shell.

To eliminate these blind spots, every water molecule must satisfy five coupled rules relative to its surrounding crystal environment (evaluated across the asymmetric unit and all space-group symmetry mates).

---

## 2. Rule 1 — Neighbor-Altloc Tether (No Orphan Water `altloc`s)

Every active water (`occ > 0`) in a multi-conformer model must carry a non-blank `altloc` letter $L$ that is **physically present on at least one neighboring macromolecular atom** within an element-specific contact/tether distance:

$$d_{\min}^{\text{sym}}(w, a) \le r_{\text{tether}}(\text{el}_a) + \Delta_{\text{margin}}$$

With the default $\Delta_{\text{margin}} = 0.50\text{ Å}$:

| Neighboring Protein Element | Base Radius $r_{\text{tether}}$ (Å) | Default Tether Cutoff (Å) |
| :--- | :---: | :---: |
| `O` | `3.04` | **`3.54`** |
| `N` | `3.07` | **`3.57`** |
| `C` | `3.22` | **`3.72`** |
| `S` | `3.32` | **`3.82`** |
| `H` / `D` | `2.72` | **`3.22`** |

- **Blank-`altloc` protein atoms (`alt == ' '`):** Coexist with every conformer in 100% of unit cells and satisfy contact geometry for any candidate letter $L$.
- **Blank-`altloc` waters (`alt == ' '`):** Used only when the macromolecule itself has no alternate conformers (`alphabet == ∅`). Whenever the macromolecule has explicit `altloc` conformers, active waters receive explicit conformer letters.
- **Second-Shell Water Bridges (Audit Rule):** During verification (`verify_water_tether_and_occ`), a second-shell water of `altloc` $L$ with no direct protein atom of `altloc` $L$ inside the tether cutoff is still valid if connected via a hydrogen-bonded chain ($d_{\text{OO}} \le 3.54\text{ Å}$) of same-`altloc` ($L$) waters to a directly protein-tethered water of `altloc` $L$ (evaluated by breadth-first search).

---

## 3. Rule 2 — The Disguised-Bouquet Principle

Consider a neighboring macromolecular residue $r$ within `4.50 Å` of water $w$. Let $\text{alts}(r)$ be the explicit `altloc` letters present on residue $r$, and let $Q_r = \sum_{M \in \text{alts}(r)} q_{r,M}$ be residue $r$'s total occupancy (measured on `CA`, or the first heavy atom for non-standard groups).

- If $Q_r \ge 0.95$ (a **full bouquet**) and candidate letter $L \notin \text{alts}(r)$, then **at least one existing conformer $M \in \text{alts}(r)$ must represent "$L$ in disguise"** in the unit cells occupied by water $w(L)$.
- Residue $r$'s effective interaction energy $V_{w,r}(L)$ with water $w$ assigned to letter $L$ is therefore:

$$V_{w,r}(L) = \begin{cases} e_{w,r}(L) & \text{if } L \in \text{alts}(r), \\[6pt] \max\!\left(0,\; \min_{M \in \text{alts}(r)} e_{w,r}(M)\right) & \text{if } L \notin \text{alts}(r) \text{ and } Q_r \ge 0.95, \\[6pt] 0 & \text{if } L \notin \text{alts}(r) \text{ and } Q_r < 0.95, \end{cases}$$

where $e_{w,r}(M) = \sum_{a \in r(M)} u_{\text{pair}}(d(w, a), \text{kind}_a)$ sums the `mmtbx`-calibrated pairwise interaction over all atoms of residue $r$ belonging to conformer $M$ (plus any blank-`altloc` mainchain/stem atoms on residue $r$).

### Consequences of the $\max(0, \min_M e_{w,r}(M))$ Term

1. **Open-Pocket Case ($\min_M e_{w,r}(M) \le 0$):**
   At least one conformer of residue $r$ leaves steric room for water $w$. That conformer can act as "$L$ in disguise" at **`0.0 kcal/mol`** clash cost—while `max(0, ...)` prevents the water from claiming an unearned attractive H-bond bonus from an unlabeled conformer $M \neq L$.
2. **Inescapable-Clash Case ($\min_M e_{w,r}(M) > 0$):**
   Water $w$ sterically clashes with **every** conformer of full bouquet $r$. Even if $L \notin \text{alts}(r)$, water $w$ cannot hide in a software blind spot: it is charged at least the **least-offensive clash penalty** $+\min_M e_{w,r}(M) > 0$.
3. **PDB-Realizable Least-Offensive Restriction (`--keep-repulsive`):**
   Downstream refinement and scoring programs do not know about disguised conformers on missing letters. Therefore, if repulsive waters are forcibly retained (`drop_repulsive=False`) when $\min_M e_{w,r}(M) > 0$ on a full bouquet $r$, candidate labels $L$ are intersected with $\text{alts}(r)$ so downstream software physically sees and restrains the least-offensive clash.

---

## 4. Rule 3 — Pairwise Energy Scale, Orphan Baseline (`0.000`), and `e_cut = -1.0 kcal/mol`

Total candidate energy is summed over all neighboring residues within `4.50 Å`:

$$E_w(L) = \sum_{r \in \mathcal{N}(w)} V_{w,r}(L)$$

### 4.1 `mmtbx`-Calibrated Pairwise Potential (`const_shrink_donor_acceptor = 0.6 Å`)

Each water–solute atom interaction transitions smoothly from cubic steric repulsion ($d < \sigma_0$, matching `mmtbx` `ener_lib.cif` nonbond zero-crossings) into a cosine H-bond / van der Waals well at $r_{\min}$ and a tapered 12–6 tail to $r_{\text{cut}}$:

| Solute Atom Class | Zero-Crossing $\sigma_0$ (Å) | Equilibrium Minimum $r_{\min}$ (Å) | Well Depth $\varepsilon$ (kcal/mol) | Cutoff $r_{\text{cut}}$ (Å) |
| :--- | :---: | :---: | :---: | :---: |
| Polar `O` | `2.44` | `2.82` | `2.50` | `4.35` |
| Polar `N` | `2.47` | `2.85` | `2.50` | `4.35` |
| Polar `H` (`HPOL`, bonded to `N/O/S`) | `1.55` | `1.95` | `0.60` | `3.05` |
| Carbon `C` | `3.05` | `3.42` | `0.18` | `4.35` |
| Sulfur `S` | `3.12` | `3.50` | `0.25` | `4.35` |
| Apolar `H` (`HAPOL`, bonded to `C`) | `2.45` | `2.75` | `0.04` | `3.55` |

### 4.2 Three Physical Regimes Relative to the `0.000 kcal/mol` Orphan Baseline

An uncontacted ("orphan") label has $E = 0.000\text{ kcal/mol}$. Evaluating $E_w(L^*) = \min_L E_w(L)$ cleanly separates candidate water sites into three physical regimes:

1. **$E_w(L^*) > 0.0\text{ kcal/mol}$ — Interior / Inescapable Steric Clash:**
   Clashes with 100% of at least one surrounding full protein bouquet; dropped when `drop_repulsive=True`.
2. **$-1.0 < E_w(L^*) \le 0.0\text{ kcal/mol}$ — Dispersion-Only Dummy `O` Site:**
   Sits `3.15–3.75 Å` from aliphatic or disordered sidechain fans with **zero hydrogen bonds** ($d_{\text{polar}} > 3.5\text{ Å}$). In atomic-resolution ensembles these peaks almost always represent unmodeled alternate sidechain rotamer tips rather than ordered solvent.
3. **$E_w(L^*) \le -1.0\text{ kcal/mol}$ — True H-Bonded Ordered Solvent (`e_cut = -1.0` default):**
   Stabilized by at least one genuine hydrogen bond (or cooperative polar pocket), beating the `0.000` orphan baseline with margin. When two candidate letters tie within `1e-4 kcal/mol`, a `-1e-4 kcal/mol` inertia bonus preserves the water's existing `altloc`.

---

## 5. Rule 4 — Pigeonhole / Refmac Groupwise Occupancy Cap ($q_w + \sum_{\text{clash}} q_{\text{prot}} < 0.995$)

Even when water $w$ assigned to conformer $L$ makes an ideal H-bond to conformer $L$ of nearby protein, it may sterically overlap *other* conformers $M \neq L$ of neighboring residue $r$ ($d < r_{\text{refmac}}$: `O/N: 2.38 Å`, `C: 2.80 Å`, `S: 2.85 Å`, `HPOL: 1.48 Å`, `HAPOL: 2.02 Å`).

Because mutually exclusive conformers $M \in \text{alts}(r)$ partition the crystal's unit cells, water $w$ cannot occupy the fraction of unit cells already filled by residue $r$'s clashing non-$L$ conformers $\mathcal{X}_r(w) \setminus \{L\}$:

$$q_w + \sum_{M \in \mathcal{X}_r(w) \setminus \{L\}} q_{r,M} < 0.995$$

- **Residue-level (groupwise) summation:** Multiple clashing atoms belonging to the *same* conformer $(r, M)$ occupy the **same** unit cells and are counted **once** ($q_{r,M}$), whereas distinct clashing conformers $M_1 \neq M_2$ of the same residue $r$ occupy **disjoint** unit cells and have their occupancies summed ($\sum_{M \in \mathcal{X}_r(w) \setminus \{L\}} q_{r,M}$).
- **Occupancy ceiling per candidate letter $L$:**
  $$q_{\text{cap}}(L) = \min_{r \in \mathcal{N}(w)} \operatorname{round}\!\left(0.99 - \sum_{M \in \mathcal{X}_r(w) \setminus \{L\}} q_{r,M},\; 2\right)$$
  Candidate letters with $q_{\text{cap}}(L) < 0.01$ are excluded prior to selecting $L^*$, and the retained water's occupancy is set to $q_w^{\text{new}} = \min(q_w^{\text{orig}}, q_{\text{cap}}(L^*))$ (ensuring strict compatibility with `Refmac5`'s `< 1.0` steric occupancy check at 2-decimal PDB precision).

---

## 6. Rule 5 — Water–Water Steric Exclusion & Coupled Cluster Relabeling

Two complementary water–water rules prevent solvent self-clashes across both heterogeneous and homogeneous ensembles:

1. **Cross-Water Exclusion in Heterogeneous Bouquets (`waters.py:remediate_pdb_waters_bouquet`):**
   After ranking active waters, any pair of waters separated by $d_{\text{OO}}^{\text{sym}} < 2.38\text{ Å}$:
   - **Cannot** share the same `altloc` ($L_1 = L_2$) or a blank `altloc` (the lower-priority conflicting water is dropped);
   - If assigned to distinct letters ($L_1 \neq L_2$), must satisfy the pairwise occupancy cap $q_{w_1} + q_{w_2} < 0.995$ ($q_{w_2} \leftarrow \min(q_{w_2}, 0.99 - q_{w_1})$).
2. **Fixed-Placement Mode-A Water Permutation (`core.py:AutoGinnOptimizer.optimize_waters`):**
   When untangling a multi-slot water residue (`HOH` carrying $K > 1$ distinct `altloc` placements at fixed coordinates and occupancies, preserving `0.0000%` 0-cycle structure factors):
   - Each water residue's $K$ placements are matched to candidate `altloc` letters via exact rectangular Kuhn–Munkres assignment against nearby protein conformers (including `sp2` amide `N–H` geometry checks so close non-H-bonding `O..N < 2.72 Å` contacts are penalized) and neighboring waters ($d_{\text{OO}} < 2.35\text{ Å}$ whenever $L_1 = L_2$ or $q_1 + q_2 \ge 0.995$).
   - Connected components of mutually interacting multi-conformer waters ($d_{\text{OO}} < 2.35\text{ Å}$) are then jointly tested over coupled subset swaps (`L1 <-> L2`) so hydrogen-bonded / sterically coupled solvent chains flip labels together rather than trapping in single-site local minima.

---

## 7. Quick Reference: CLI & Python Verification

```bash
# Vote water altlocs & Refmac-safe occupancies (default e_cut = -1.0 kcal/mol):
auto_ginn waters model_in.pdb model_clean_waters.pdb --e-cut -1.0 --json-log water_decisions.json

# Audit an existing PDB for orphan altloc tether or Refmac >= 0.995 violations (exit code 0 if clean):
auto_ginn waters model_clean_waters.pdb --verify-only
```

```python
from auto_ginn import remediate_pdb_waters_bouquet, verify_water_tether_and_occ

stats = remediate_pdb_waters_bouquet("model_in.pdb", "model_clean_waters.pdb", e_cut=-1.0)
audit = verify_water_tether_and_occ("model_clean_waters.pdb")
assert audit["n_violations"] == 0
```
