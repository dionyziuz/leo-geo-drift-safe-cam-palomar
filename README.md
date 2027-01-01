# Machine-Verified Post-Commit Drift-Safety & Exact 3D / B-Plane Spectral-Norm Fuel Lower Bounds for Short-Lead LEO CAM

A focused, standalone **Lean 4 + Mathlib** formalization and **Palomar Registry** package serving as a machine-verified flight-safety and **certified fuel lower-bound** companion for short-lead LEO collision avoidance maneuvers (coupled externally to TU Delft's `tudatpy 1.1.0` with active Earth $J_2$, Sun SRP, and `ExponentialAtmosphere` aerodynamic drag, plus ESA's `pygmo 2.19.7` and `SciPy` SLSQP).

- **Authors:** Edwin Jongsma and Jens Bremer
- **Target Categories:** `math.OC` (primary), `eess.SY`, `cs.LO`
- **Toolchain:** `leanprover/lean4:v4.35.0-rc2` + Mathlib
- **Kernel Status:** All 4 core theorems (`Bounty.target_1` .. `Bounty.target_4`) verified in `Solution.lean` with **0 `sorry`**, **0 warnings** (`-DwarningAsError=true`), **0 unreachable private helpers**, and strictly standard axioms (`[propext, Classical.choice, Quot.sound]`).

---

## Strict Conditional Scope (What Lean 4 Proves vs. Assumes)

Inside Lean 4, relative orbital motion follows linearized **Hill–Clohessy–Wiltshire (HCW)** dynamics in the LVLH Hill frame augmented with an **explicit bounded $L^\infty$ perturbation acceleration** $\|d_{\mathrm{pert}}(t)\| \le \delta_{\mathrm{pert}}$ (`SatisfiesPerturbedHCW`), coupled to variable-mass Tsiolkovsky propulsion ($n > 0$, $v_e > 0$, $T_{\max} > 0$, $\delta_{\mathrm{pert}} \ge 0$) and deterministic Keep-Out Ellipsoid (KOZ) constraints ($P = P^\top$, $0 < \lambda_{\min} \le \lambda_{\max}$).

- **What Lean 4 proves:** Conditional theorems *assuming* the trajectory obeys `SatisfiesPerturbedHCW` (`‖d_pert(t)‖ ≤ δ_pert`) (plus continuous thrust norm on `[0, T]` for `Bounty.target_1`(2), `target_3`(3)–(4), and `target_4`(1)–(2)).
- **What Lean 4 does NOT prove:** Lean does **not** prove that an externally propagated numerical `tudatpy` trajectory satisfies `‖d_pert(t)‖ ≤ δ_pert`. Perturbation budgets (incorporating both differential $J_2$ gravity-gradient and $J_2$ reference-orbit radius/mean-motion frame effects, Coriolis mismatch, radial two-body remainder, SRP, and 550 km drag) and nonlinear osculating-LVLH residuals are evaluated externally in Python (`scripts/tudat_leo_cam_benchmark.py`).
- **Operational scope & limitations:** Deterministic 1 km KOZ (not operational 3D covariance / $P_c$), short-lead reactive CAM regime ($0.25$–$0.75$ orbits; HCW bounds hit 0 near $0.87$–$0.96$ orbits), classical `HasDerivAt` regularity, and no navigation, density-forecast, or burn-execution uncertainty margins.

**Prior Literature, Classical-vs-Extended Subcases & Priority Disclaimer:** Classical constituents formalized here include unperturbed HCW coasting dynamics and invariants (Hill 1878; Clohessy & Wiltshire 1960; `Bounty.target_1` Part 1), variable-mass Tsiolkovsky propellant balance (Tsiolkovsky 1903; `Bounty.target_1` Part 2), passive drift-safety corridors (Fehse 2003; Breger & How 2008), and smooth dual HJB verification lower bounds (Vinter 1993; Fleming & Soner 2006; `Bounty.target_3` Part 1). In the unperturbed limit ($\delta_{\mathrm{pert}} = 0$), the 3D and 2D B-plane spectral-norm bounds in `Bounty.target_3` and `Bounty.target_4` coincide with classical linear reachable-set and analytical B-plane singular-value limits (Bombardelli & Hernando-Ayuso 2015; Hernando-Ayuso & Bombardelli 2021; Koenig & D'Amico, `arXiv:1804.06099`), whereas the $\delta_{\mathrm{pert}} > 0$ variable-mass continuous finite-thrust bounds and exact $I_{\mathrm{pert}}$ coasting tube extend beyond the unperturbed limit and complement numerical QCQP/Shor SDP relaxations (Vega et al., `arXiv:2510.19058`), occupation-measure moment-SOS hierarchies (Lasserre et al. 2008), and modern CAM design surveys (Pavanello et al., `arXiv:2503.22555`). Wider literature priority for individual analytical estimates is unknown and not claimed.

---

## Certified Core Theorems (`Challenge.lean` ↔ `Solution.lean`)

| Paper Ref | Lean Identifier | Summary & Exact Key Hypotheses |
| :--- | :--- | :--- |
| **Theorem 2.1** | `Bounty.target_1` | (1) Unperturbed HCW coasting ODE solution conserving Jacobi energy and secular drift rate ($n > 0$); (2) exact variable-mass Tsiolkovsky depletion $m(T) = m(0)e^{-\Delta v / v_e}$, $m(0) - m(T) = m(0)(1 - e^{-\Delta v/v_e})$, $m(T) \le m(0)$, and $m(0) - m(T) \le T_{\max} T / v_e$ ($T \ge 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$ on $[0, T]$). |
| **Theorem 3.1** | `Bounty.target_2` | (1) Exact spectral-norm perturbed coasting tube $\|r_{\mathrm{coast}}(t) - r_{\mathrm{HCW}}(t - t_f)\| \le I_{\mathrm{pert}}(n, \delta_{\mathrm{pert}}, t - t_f)$ ($0 \le t_f \le T$, `IsCoastingFrom`); (2) post-commit passive drift-safety invariance under thruster failure $t_f \in [t_{\mathrm{commit}}, T]$ ($R_{\mathrm{KOZ}} \ge 0$, $0 < t_{\mathrm{commit}} \le T$, `SatisfiesDriftBarrier` defined with $I_{\mathrm{pert}}$); (3) necessity counterexample witness ($R_{\mathrm{KOZ}} > 0$, $T > 0$). |
| **Theorem 4.1** | `Bounty.target_3` | (1) Abstract dual HJB propellant lower bound ($T \ge 0$, `IsDualHJBCertificate`, $V \le V_{\max,T}$ for $0 < m_T \le m_0$, `IsFeasibleCAMTraj`); (2) explicit $C^1$ 3D spectral-norm dual HJB family `explicitDualHJB` ($T > 0$, $\|\lambda\| \le 1$); (3) trajectory-adaptive 3D `hcwDualDvLB` $\le \Delta v$ & Tsiolkovsky mass bound ($R_{\mathrm{KOZ}} \ge 0$, $T > 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$ on $[0, T]$, terminal `InKOZSafe`); (4) conditional 550 km LEO instantiation ($n_{\mathrm{eff}} = 0.00109640\text{ rad/s}$, $T = 2869.5\text{ s}$, $\delta_{\mathrm{pert}} = 1.92 \times 10^{-5}\text{ m/s}^2$, $\lambda_{\max} = 1$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$ on $[0, T]$, unmaneuvered miss $\le 45\text{ m}$, terminal `InKOZSafe` at $R_{\mathrm{KOZ}} = 1000\text{ m}$): Lean certifies $\Delta v_{\mathrm{LB}} > 0.072\text{ m/s}$ (external Python quadrature evaluates the $45\text{ m}$ boundary value to $\approx 0.076604\text{ m/s}$), $\Delta v > 0.072\text{ m/s}$, and $0.100747 - \Delta v < 0.029\text{ m/s}$. |
| **Theorem 5.1** | `Bounty.target_4` | (1) 1D directional dual HJB certificate `explicitDirDualHJB` & fuel lower bound ($T > 0$, $v_{\mathrm{dir}} \neq 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$ on $[0, T]$); (2) branch-independent 2D encounter B-plane spectral-norm dual HJB family `explicitBPlaneDualHJB`, `hcwBPlaneDualDvLB` $\le \Delta v$, and Tsiolkovsky propellant lower bound for any orthonormal B-plane basis $(e_1, e_2)$ ($T > 0$, $\|e_1\| = \|e_2\| = 1$, $\langle e_1, e_2 \rangle = 0$, $c_1^2 + c_2^2 \le 1$, $R_B \ge 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$ on $[0, T]$, $R_B \le \mathrm{bPlaneNorm}$); (3) formal operator dominance $\sigma_{\mathrm{dir}}(n, e_1, \tau) \le \sigma_B(n, e_1, e_2, \tau) \le \sigma_{\mathrm{spec}}(n, \tau)$ for all $\tau \in \mathbb{R}$, $\bar\sigma_B \le \bar\sigma_{\mathrm{spec}}$, and $I_B \le I_{\mathrm{pert}}$ ($n > 0$, $T > 0$, $\delta \ge 0$, $\|e_1\| = \|e_2\| = 1$, $\langle e_1, e_2 \rangle = 0$). |

---

## Key 550 km LEO `tudatpy` Benchmark Highlights (`data/tudat_benchmark_baseline.json`)

All propagations in `scripts/tudat_leo_cam_benchmark.py` use active Earth $(2,0)$ $J_2$ + Sun SRP (with Earth occultation) + active Earth `ExponentialAtmosphere` drag ($H = 65\text{ km}$, $C_D = 2.2$, quiet $\rho_{550} = 1.5\times 10^{-13}\text{ kg/m}^3$, active $1.5\times 10^{-12}\text{ kg/m}^3$):

| Result | Value | Verification Source |
| :--- | :---: | :--- |
| Complete quiet-Sun budget ($n_{\mathrm{eff}}=0.00109640$, $r_{\max}=1100\text{ m}$, $v_{\max}=0.70\text{ m/s}$) | `1.92e-5 m/s^2` (active: `2.31e-5`) | Python / `tudatpy` (incl. $J_2$ ref-orbit, full-SC SRP+drag) |
| Fixed-epoch ($t=0$) retrograde / prograde optima (`0.50 orb`, `45 m`, `25 deg`) | `0.100747` / `0.103984 m/s` | `tudatpy` + `pygmo` DE + SLSQP |
| Free-epoch optimum at `1.00 orb` (burn delayed to `t_b = 803.5 s`, `0.86 orb` rem.) | `0.057992 m/s` (`-2.64%` vs `t=0`) | `tudatpy` + SLSQP epoch sweep |
| 3D spectral-norm lower bound (quiet `1.92e-5 m/s^2`) | `> 0.072 m/s` (`>71.4%`; Python `45 m`: `0.076604`, `76.0%`) | **Lean 4 kernel (`target_3`)** / Python |
| 2D B-plane sharpening at `90°` / `120°` / `150°` ($R_B=999.5\text{ m}$, case-matched) | `77.9%` / `76.5%` / `74.3%` (vs `25.2%` 3D at `150°`) | Python / **Theorem 5.1 (`target_4`)** |
| Coupled tube-enclosing finite-burn mid-cutoff (`T_burn=60 s`, `t_commit=45 s`, prograde) | `0.161175 m/s`, margin `+46.34 m` cond / `+30.47 m` $t_0$ at `2869.59 s` | Python / **Theorem 3.1 (`target_2`)** |
| Unpinned $10\times$ solar-storm test (bare `1000 m` prograde vs $I_{\mathrm{pert}}$-buffered) | Bare: `988.25 m` (VIOLATED); Buffered: `1353.33 m` / `1380.04 m` | `tudatpy 1.1.0` (unpinned) |

---

## Repository Layout & Verification

- `Challenge.lean` — Statement-only specification of `Bounty.target_1..4` with deliberate `sorry` bodies.
- `Solution.lean` — Pruned, warning-free (`-DwarningAsError=true`), 0-`sorry` Lean 4 + Mathlib proofs.
- `comparator.json` — Palomar comparator manifest (`Bounty.target_1..4`, 40 `def`/`abbrev` constants, `enable_nanoda: true`).
- `formalization.yaml` — Palomar v0.4 metadata and exact 4-theorem alignment.
- `paper/main.tex`, `paper/main.pdf`, `paper/leo-geo-drift-safe-cam-palomar_arxiv.tar.gz` — Companion manuscript and clean-room arXiv tarball (bundling `main.tex` plus `anc/{LeoGeoCamCore.lean,lakefile.toml,lake-manifest.json,lean-toolchain,README.txt}`).
- `paper/anc/` — Byte-identical copy of `Solution.lean` (`LeoGeoCamCore.lean`) with pinned toolchain, Lake manifest, and build instructions.
- `scripts/tudat_leo_cam_benchmark.py` & `data/tudat_benchmark_baseline.json` — Reproducible 16-case `tudatpy` + `pygmo` + SLSQP benchmark.

```bash
# Check Solution.lean with warnings-as-errors against prebuilt v4.35.0-rc2 + Mathlib:
lake env lean -DwarningAsError=true Solution.lean

# Re-run the 16-case tudatpy + pygmo + SLSQP benchmark:
python3 scripts/tudat_leo_cam_benchmark.py
```

MIT License (see `LICENSE`).
