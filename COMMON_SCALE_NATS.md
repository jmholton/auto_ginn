# Putting X-Ray Fit and Geometry on One Common Scale: The **Nat** Objective

This document specifies the dimensionless log-probability (**nats**) objective implemented in `auto_ginn` (`auto_ginn/nats.py`) to compare X-ray diffraction fit (`Rfree` and `mFo-DFc` difference-map peaks) directly against macromolecular geometry (`wE_v2` and nonbonded contact energy) with zero arbitrary `wxc` weight.

---

## 1. What Is a **Nat**?

A **nat** ("**nat**ural unit of information") is the **base-$e$ counterpart of a bit**:

- **Bits** use base-2 logarithms: $S_{\text{bits}} = -\log_2 P$ (`1 bit` = `2 : 1` odds).
- **Nats** use natural logarithms: $S_{\text{nats}} = -\ln P$ (`1 nat` = $e : 1 \approx 2.718 : 1$ odds; `1 nat` $\approx 1.443$ bits; `+5 nats` = $e^5 \approx 148 : 1$ odds).

Whenever deviations are Gaussian ($P \propto e^{-z^2 / 2}$), taking $-\ln P$ cancels the exponential directly with **no $\ln 2$ conversion factor**:
- A Gaussian residual of $z = \Delta / \sigma$ standard deviations has surprisal $-\ln P \approx \frac{1}{2}z^2$ **nats** ($3\sigma \to 4.5$ nats; $4\sigma \to 8.0$ nats).
- Maximum-likelihood crystallographic targets ($-\ln \mathcal{L}$), 3D `mFo-DFc` excursion-set Euler-characteristic tail probabilities ($-\ln P_{\text{EC}}$), and quadratic geometry restraint energies ($\frac{1}{2}(\Delta / \sigma)^2$) are **all already natural logarithms of probabilities**. Expressing them in **nats** allows them to be summed directly on a single physical scale:

$$\Delta S_{\text{total}} \;=\; \Delta S_{\text{geom}} \;+\; \Delta S_{\text{EC}} \;+\; \Delta S_{R} \qquad (\text{in nats}).$$

---

## 2. The Three Components

### 2.1 Local X-Ray Outliers: 3D `mFo-DFc` Euler-Characteristic Peak Surprisal ($S_{\text{EC}}$)

For a sigma-normalized 3D difference map $\rho_{\Delta}(\mathbf{r}) / \sigma_{\Delta}$ (`FOFCWT / PHFOFCWT` or `DELFWT / PHDELWT`) over asymmetric-unit volume $V_{\text{asu}} = V_{\text{cell}} / N_{\text{sym}}$ at high-resolution limit $d_{\min}$ (correlation length $\ell \approx 0.50\, d_{\min}$, giving $N_{\text{resel}} = V_{\text{asu}} / \bigl((2\pi)^2 \ell^3\bigr)$ independent resolution elements), Adler–Taylor / Worsley Gaussian Random Field theory gives the two-sided tail probability of the global worst peak $u_{\max} = \max |\rho_{\Delta}|/\sigma_{\Delta}$ via the expected **Euler characteristic** $\mathbb{E}[\chi(A_{u_{\max}})]$:

$$P_{\text{EC}}(u_{\max}) \;\approx\; 2\,\mathbb{E}[\chi(A_{u_{\max}})] \;=\; 2\,N_{\text{resel}}\,(u_{\max}^2 - 1)\,e^{-u_{\max}^2 / 2},$$

$$S_{\text{EC}} \;=\; \max\!\Bigl(0,\; -\ln \min\bigl(1,\, P_{\text{EC}}(u_{\max})\bigr)\Bigr) \;+\; 0.35\,E_{\text{tail}}(u > 3.5).$$

The $-\ln N_{\text{resel}}$ look-elsewhere term automatically zeroes out expected random map fluctuations ($\sim 4.3\text{–}4.8\sigma$ in typical macromolecular cells) while penalizing genuine localized difference spikes (`5.5–6.0 σ`) by `+2` to `+5` nats.

### 2.2 Global X-Ray Fit Across Spatial Pinches: Shell-Weighted Free-$R$ Likelihood Nats ($S_R$)

Across tight `< 0.08 Å` spatial pinch hinges on equal-occupancy conformers, `0`-cycle structure factors are invariant under label inversion, **until** restrained refinement applies bonded `B`-factor (`adp_similarity`) and covalent restraints across the junction: welding mismatched `(B_A, B_B)` thermal trajectories across a pinch smears atomic displacement parameters and degrades high-angle (`1.2–0.96 Å`) structure factors.

Averaging `REMARK 3` shell $R_{\text{free},b}$ weighted by free-reflection count $N_{\text{free},b}$ (rather than $|F_{\text{obs}}|$, preventing strong low-resolution shells from masking atomic-resolution shells and avoiding `0.0001` header rounding):

$$R_{\text{free,prec}} \;=\; \frac{\sum_b N_{\text{free},b}\, R_{\text{free},b}}{\sum_b N_{\text{free},b}}, \qquad \Delta S_R \;=\; \frac{2\,\alpha_{\text{eff}}\,N_{\text{free}}}{R_{\text{free,base}}}\Bigl[\bigl(R_{\text{free,base}} - R_{\text{free,cand}}\bigr) + 0.25\,\bigl(R_{\text{work,base}} - R_{\text{work,cand}}\bigr)\Bigr],$$

with default $\alpha_{\text{eff}} = 0.15$ for short restrained candidate evaluations.

### 2.3 All-Outlier Restraint & Steric Geometry Nats ($S_{\text{geom}}$)

Quadratic geometry outlier sums (`wE_v2`, scaling as $z^2$) are converted to $\frac{1}{2}z^2$ nats alongside all-atom physical nonbonded steric energy (`NB_phys`):

$$\Delta S_{\text{geom}} \;=\; 0.50\,\bigl(wE_{v2,\text{base}} - wE_{v2,\text{cand}}\bigr) \;+\; 0.25\,\bigl(NB_{\text{phys,base}} - NB_{\text{phys,cand}}\bigr).$$

---

## 3. CLI & Python Usage in `auto_ginn`

```bash
# Score any candidate refined PDB (+ optional MTZ) against a baseline on the nat gate:
auto_ginn nats-score baseline_001.pdb candidate_001.pdb \
    --base-mtz baseline_001.mtz --cand-mtz candidate_001.mtz \
    --gate-exit-code --json-out nat_gate.json

# Run the multi-round blind pinch-hinge & disulfide super-domain nat untangler:
auto_ginn nats-untangle tangled.pdb reflections.mtz untangled.pdb \
    --work-dir work_nats --eff refinement_params.eff --refine-rounds 8 --macrocycles 6
```

```python
from auto_ginn import euler_char_surprisal_3d, joint_nat_gain, parse_pdb_precise_rfactors, score_pair_nats

verdict = score_pair_nats("baseline_001.pdb", "candidate_001.pdb", base_mtz="baseline_001.mtz", cand_mtz="candidate_001.mtz")
print(verdict["acceptable"], verdict["metrics"]["tot_nats"])
```
