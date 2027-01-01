# Perturbed LEO Post-Commit Drift-Safe CAM & Certified Fuel Lower Bounds in Lean 4

A standalone **Lean 4 + Mathlib** formalization and **Palomar Registry** package serving as a machine-verified flight-safety and **certified fuel lower-bound** companion for high-fidelity numerical orbital propagators (demonstrated here with TU Delft's `tudatpy 1.1.0`, ESA's `pygmo 2.19.7`, and `SciPy` SLSQP boundary polish).

- **Authors:** Edwin Jongsma and Jens Bremer
- **Target Categories:** `math.OC` (primary), `eess.SY`, `cs.LO`
- **Toolchain:** `leanprover/lean4:v4.35.0-rc2` + Mathlib
- **Kernel Status:** All 7 declarations (5 substantive theorems + 2 summary corollaries: `Bounty.target_1` .. `Bounty.target_7`) verified with **0 `sorry`**, **0 warnings** (`-DwarningAsError=true`), and standard axioms only (`[propext, Classical.choice, Quot.sound]`).

---

## Honest Modeling Scope & Literature Calibration

The Lean 4 formalization models relative spacecraft–debris motion using **linearized Hill–Clohessy–Wiltshire (HCW) equations** in the LVLH Hill frame augmented with an **explicit bounded $L^\infty$ perturbation acceleration** $\|d_{\mathrm{pert}}(t)\| \le \delta_{\mathrm{pert}}$ enclosing differential $J_2$ gravity-gradient (evaluated at $r_{\max} = 1100\text{ m}$), radial two-body remainder, solar radiation pressure (SRP), and 550 km atmospheric drag accelerations relative to the unmaneuvered spacecraft reference orbit, coupled to variable-mass Tsiolkovsky propulsion ($n > 0$, $v_e > 0$, $T_{\max} > 0$) and non-convex Keep-Out Ellipsoid (KOZ) constraints ($P = P^\top$ with spectral bounds $0 < \lambda_{\min} \le \lambda_{\max}$).

**What is NOT formalized inside Lean 4:** Full nonlinear spherical-harmonic numerical propagation, 3D covariance propagation and collision probability ($P_c$) constraints, ODE existence/uniqueness, Carathéodory / piecewise-continuous switching controls (classical `HasDerivAt` excludes interior jump discontinuities in $\|u(t)\|$ by Darboux's theorem), dynamical Pontryagin transversality ($p_v(t) \neq 0$ a.e. under active KOZ state constraints), and general continuous-time SCvx convergence. Nonlinear $J_2$ + SRP propagation is executed externally in TU Delft's `tudatpy 1.1.0` (`scripts/tudat_leo_cam_benchmark.py`), while Lean 4 provides machine-checked post-commit safety envelopes, certified fuel lower bounds (for trajectories within the $\delta_{\mathrm{pert}}$ envelope, not a global optimality proof), and static 3D anisotropic cost-sublevel trapping certificates.

**Literature Attribution & Novelty Calibration:** Several constituent results formalized here are classical or established in the astrodynamics and control literature—specifically HCW coasting dynamics and invariants (Hill 1878; Clohessy & Wiltshire 1960), Tsiolkovsky propellant balance, passive drift-safety concepts (Fehse 2003; Breger & How 2008), scalar Control Barrier Function forward invariance (Ames et al. 2019), primer-vector switching and pointwise second-order-cone lossless convexification (Lawden 1963; Açıkmeşe & Ploen 2007), reachable-set impulsive fuel-optimal control (Koenig & D'Amico 2018, `arXiv:1804.06099`), classical smooth HJB verification and convex duality (Vinter 1993; Fleming & Soner 2006), and tangent-hyperplane keep-out outer-convexification in SCvx/SCP (Morgan, Chung, & Hadaegh 2014; Mao, Szmuk, & Açıkmeşe 2016; Bonalli et al. 2019). The formalization integrates these into a unified perturbed-HCW certification package (Grönwall post-commit passive drift-safety barrier, exact HCW spectral-norm directional $C^1$ dual HJB subsolution family yielding a certified fuel lower bound with 550 km LEO certification, and a static 3D anisotropic cost-sublevel trapping proxy with closed-form global minimizer); wider literature priority for individual analytical estimates is not claimed.

---

## Certified Results (`Challenge.lean` ↔ `Solution.lean`)

| Paper Ref | Lean Identifier | Summary & Exact Key Hypotheses |
| :--- | :--- | :--- |
| **Theorem 2.1** | `Bounty.target_1` | (1) Unperturbed HCW coasting ODE solution & Jacobi energy / secular drift conservation ($n > 0$); (2) exact Tsiolkovsky mass depletion $m(T) = m(0)e^{-\Delta v / v_e}$, monotonicity, and impulse ceiling $m(0) - m(T) \le T_{\max} T / v_e$ ($T \ge 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$ on $[0, T]$); (3) strict non-convexity of any KOZ safe set ($R_{\mathrm{KOZ}} > 0$). |
| **Theorem 3.1** | `Bounty.target_2` | (1) Closed-form Grönwall coasting deviation tube $\frac{\delta_{\mathrm{pert}}}{2n^2}(e^{2n\tau} - 1)$ ($0 \le t_f \le T$, `IsCoastingFrom`); (2) post-commit passive drift-safety invariance under thruster failure $t_f \in [t_{\mathrm{commit}}, T]$ ($R_{\mathrm{KOZ}} \ge 0$, $0 < t_{\mathrm{commit}} \le T$, `SatisfiesDriftBarrier` at all $t_f \in [t_{\mathrm{commit}}, T]$); (3) scalar differential CBF forward invariance ($t_f \le T$, any $\alpha \in \mathbb{R}$, initial `InKOZSafe`, $\dot h + \alpha h \ge 0$; first-order scalar comparison lemma noting position KOZ has relative degree 2 w.r.t. thrust); (4) necessity / counterexample witness ($R_{\mathrm{KOZ}} > 0$, $T > 0$) showing nominal KOZ safety fails under thruster failure. |
| **Theorem 4.1** | `Bounty.target_3` | (1) Pointwise lossless convexification zero-gap $u^* = (\Gamma^* / \|p_v\|) p_v$, $\|u^*\| = \Gamma^* \in [T_{\min}, T_{\max}]$, and bang-bang (max-min) switching conditioned on exogenous $p_v \neq 0$ ($m > 0$, $v_e > 0$, $0 < T_{\min} \le T_{\max}$, `IsRelaxedHamiltonianMax`); (2) abstract dual HJB certified propellant lower bound ($T \ge 0$, `IsDualHJBCertificate`, $V(T, r_T, v_T, m_T) \le V_{\max,T}$ for $0 < m_T \le m_0$, `IsFeasibleCAMTraj`); (3) equal-radius opposite-side asymmetric cost witness ($R_{\mathrm{KOZ}} > 0$, $\alpha > 1$, $c_1 < 0$, `ContinuousOn` KOZ-safe paths sharing endpoints, equal Euclidean radius and opposite along-track signs at $t = 1/2$, unsafe midpoint, $0 < J(r_{\mathrm{left}}(1/2)) < J(r_{\mathrm{right}}(1/2))$). |
| **Corollary 4.1** | `Bounty.target_4` | Summary conjunction uniting Tsiolkovsky balance ($T \ge 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$), post-commit passive drift-safety ($R_{\mathrm{KOZ}} \ge 0$, $0 < t_{\mathrm{commit}} \le T$, `SatisfiesDriftBarrier`, `IsCoastingFrom`), pointwise lossless convexification zero-gap ($m > 0$, $v_e > 0$, $0 < T_{\min} \le T_{\max}$, $p_v \neq 0$, `IsRelaxedHamiltonianMax`), and dual HJB lower-bound gap comparison ($T \ge 0$, `IsDualHJBCertificate`, $V \le V_{\max,T}$ for $0 < m_T \le m_0$, `IsFeasibleCAMTraj` on `tr_alt`). |
| **Theorem 5.1** | `Bounty.target_5` | (1) Exact spectral-norm directional family of explicit $C^1$ ($C^{1,1}$, and $C^\infty$ away from $t = T$) dual HJB subsolutions `explicitDualHJB` ($T > 0$, $\|\lambda\| \le 1$, using `hcwSpecNorm`, `hcwSpecSup`, `hcwPertDriftIntegral`); (2) trajectory-adaptive certified fuel lower bounds `hcwDualDvLB` $\le \Delta v$ and Tsiolkovsky propellant lower bound routed through `explicitDualHJB` and `target_3(2)` ($R_{\mathrm{KOZ}} \ge 0$, $T > 0$, `SatisfiesPerturbedHCW`, continuous $\|u(t)\|$, terminal `InKOZSafe`); (3) 550 km Starlink LEO certification under the $r_{\max} = 1100\text{ m}$ 3D $J_2$ Jacobian + radial 2-body + SRP + quiet-solar ($F_{10.7} = 70$) 550 km drag envelope ($n = 0.00109482\text{ rad/s}$, $T = 2869.5\text{ s}$, $\delta_{\mathrm{pert}} = 1.15 \times 10^{-5}\text{ m/s}^2$, $\lambda_{\max} = 1$, unmaneuvered miss $\le 45\text{ m}$, $R_{\mathrm{KOZ}} = 1000\text{ m}$): certifies $\Delta v_{\mathrm{LB}} > 0.081\text{ m/s}$ (exact $\approx 0.0844\text{ m/s}$), $\Delta v > 0.081\text{ m/s}$, and lower-bound gap $0.100747 - \Delta v < 0.020\text{ m/s}$ relative to the external numerical `pygmo`+SLSQP impulsive retrograde reference constant. |
| **Theorem 6.1** | `Bounty.target_6` | (1) SCvx linearized-KOZ outer-convexification safety monotonicity ($R_{\mathrm{KOZ}} \ge 0$, `InKOZSafe` on $r_{\mathrm{ref}}$); (2) half-space convexity ($\theta \in [0, 1]$); (3)–(5) zero artificial infeasibility ($R_{\mathrm{KOZ}} \ge 0$, `InKOZSafe` on $r_{\mathrm{ref}}$), perturbation-robust trust-region strict feasibility ($R_{\mathrm{KOZ}} \ge 0$, $\varepsilon \ge 0$, $R_{\mathrm{KOZ}} + \varepsilon \le \mathrm{kozDist}$, ball radius $\varepsilon / \sqrt{\lambda_{\max}}$), and inductive multi-step SCvx safety invariance from initial `InKOZSafe`; (6) half-space obstruction ($R_{\mathrm{KOZ}} > 0$, `InKOZSafe` on $r_{\mathrm{ref}}$); (7) independent static 3D spherical-KOZ anisotropic cost-sublevel barrier trapping proxy and closed-form global minimizer ($R_{\mathrm{KOZ}} > 0$, $-R_{\mathrm{KOZ}} < c_1 < 0$, $\alpha > 1 + 2(-c_1)/R_{\mathrm{KOZ}}$, $\delta_{\mathrm{gap}} > 0$ satisfying basin non-vacuity $2(-c_1)\delta_{\mathrm{gap}} + (\alpha-1)\delta_{\mathrm{gap}}^2 < (\alpha-1)R_{\mathrm{KOZ}}^2 - 2(-c_1)R_{\mathrm{KOZ}}$, $\Delta_{\mathrm{tr}} < 2\delta_{\mathrm{gap}}$, $r_{\mathrm{seq}}(0)_1 > \delta_{\mathrm{gap}}$, spherical KOZ feasibility $\|r_{\mathrm{seq}}(k)\|^2 \ge R_{\mathrm{KOZ}}^2$, strict barrier-sublevel cap $J(r_{\mathrm{seq}}(0)) < (-\delta_{\mathrm{gap}} - c_1)^2 + \alpha(R_{\mathrm{KOZ}}^2 - \delta_{\mathrm{gap}}^2)$, monotone descent, and step bound $\|r_{\mathrm{seq}}(k+1) - r_{\mathrm{seq}}(k)\| \le \Delta_{\mathrm{tr}}$, trapping all iterates at $r_{\mathrm{seq}}(k)_1 > \delta_{\mathrm{gap}}$ with permanent suboptimality $\ge 4 R_{\mathrm{KOZ}} (-c_1)$ relative to $r^* = [0, -R_{\mathrm{KOZ}}, 0]$). |
| **Corollary 7.1** | `Bounty.target_7` | 7-way summary conjunction combining post-commit passive drift-safety (`target_2`), pointwise lossless convexification (`target_3`), exact spectral-norm directional $C^1$ dual HJB & certified $\Delta v$ lower bound (`target_5`), 550 km LEO certificate (`target_5`), multi-step SCvx safety (`target_6`), and static 3D anisotropic sublevel-barrier trapping with certified global minimizer (`target_6`). |

---

## Centerpiece Case Study: 550 km Starlink-Altitude LEO Conjunction (`tudatpy 1.1.0` + `pygmo 2.19.7` + SLSQP)

Executed in `scripts/tudat_leo_cam_benchmark.py` and recorded in `data/tudat_benchmark_baseline.json` ($a_{\mathrm{orb}} = 6928.137\text{ km}$, $i = 53^\circ$, $n = 0.00109482\text{ rad/s}$, $\mathrm{TCA} = T = 2869.5\text{ s}$, $R_{\mathrm{KOZ}} = 1000\text{ m}$, Earth $J_2$ + Sun cannonball SRP; `pygmo` DE + `SciPy` SLSQP boundary polish; Hall $I_{\mathrm{sp}} = 1640\text{ s}$, Chem $I_{\mathrm{sp}} = 230\text{ s}$, $g_0 = 9.80665\text{ m/s}^2$):

| Metric | Value | Source / Certification |
| :--- | :---: | :--- |
| Unmaneuvered minimum miss distance ($\mathrm{TCA} = 2869.5\text{ s}$) | `45.0 m` (KOZ collision) | `tudatpy 1.1.0` RK4 (`9.565 s`) |
| $r_{\max} = 1100\text{ m}$ 3D $J_2$ + 2-body + SRP + quiet drag $\delta_{\mathrm{pert}}$ | `1.15e-5 m/s^2` (active: `1.48e-5`) | Encloses both converged arcs (`1004.1 m`, `1036.3 m`) |
| Prograde branch ($\Delta v_y \ge 0$, max LVLH res. `4.68e-6 m/s^2`) | `0.103984 m/s` (`1000.0 m` miss) | `pygmo` DE + SLSQP (Hall: `1.6810 g`, Chem: `11.9862 g`) |
| Retrograde branch ($\Delta v_y \le 0$, max LVLH res. `4.47e-6 m/s^2`) | `0.100747 m/s` (`1000.0 m` miss) | `pygmo` DE + SLSQP (Hall: `1.6287 g`, Chem: `11.6131 g`) |
| Branch comparison (retrograde savings / prograde penalty) | `3.11%` savings / `3.21%` penalty | Direct comparison (`0.003237 m/s`) |
| Lean-certified spectral-norm $\Delta v$ lower bound (`1.15e-5 m/s^2`) | `> 0.081 m/s` (exact `0.084437 m/s`, `83.8%`) | `Bounty.target_5` (Lean 4 kernel; active solar: `0.081125 m/s`) |
| Lean-certified lower-bound gap ceiling | `< 0.020 m/s` (exact `0.016310 m/s`) | `Bounty.target_5` (Lean 4 kernel) |

---

## Repository Layout

- `Challenge.lean` — Statement-only specification of `Bounty.target_1..7` with deliberate `sorry` placeholders.
- `Solution.lean` — Pruned, warning-free (`-DwarningAsError=true`), 0-`sorry` Lean 4 + Mathlib proofs.
- `comparator.json` — Palomar comparator manifest (`Bounty.target_1..7`, 34 `def`/`abbrev` definitions, `enable_nanoda: true`).
- `formalization.yaml` — Palomar v0.4 metadata and statement alignment.
- `paper/main.tex`, `paper/main.pdf`, `paper/leo-geo-drift-safe-cam-palomar_arxiv.tar.gz` — Companion arXiv manuscript and clean-room submission tarball.
- `paper/anc/LeoGeoCamCore.lean` — Byte-identical copy of `Solution.lean` with standalone `lakefile.toml` targeting `LeoGeoCamCore` and pinned toolchain/manifest.
- `scripts/tudat_leo_cam_benchmark.py` & `data/tudat_benchmark_baseline.json` — Reproducible `tudatpy 1.1.0` + `pygmo 2.19.7` + SLSQP LEO conjunction benchmark.

---

## Verification

```bash
# Check Solution.lean with warnings-as-errors against a prebuilt v4.35.0-rc2 + Mathlib environment:
lake env lean -DwarningAsError=true Solution.lean

# Re-run the numerical tudatpy + pygmo + SLSQP benchmark (requires tudatpy 1.1.0, pygmo 2.19.7, scipy):
python3 scripts/tudat_leo_cam_benchmark.py
```

---

## License

MIT License (see `LICENSE`).
