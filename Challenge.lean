module

public import Mathlib

/-!
# Perturbed LEO Post-Commit Passive Drift-Safety and Exact 3D / B-Plane Spectral-Norm Dual HJB Fuel Lower Bounds (Challenge Specification)

Statement-only specification of `Bounty.target_1` through `Bounty.target_4` for Palomar Registry
comparison against `Solution.lean`.

## Modeling Scope & Formal/Numerical Separation
Relative orbital motion inside Lean 4 is modeled by linearized Hill-Clohessy-Wiltshire (HCW)
equations in the LVLH Hill frame augmented with an explicit bounded L-infinity perturbation
acceleration `‖d_pert(t)‖ ≤ δ_pert` (`SatisfiesPerturbedHCW`), coupled to variable-mass Tsiolkovsky
propulsion (`n > 0`, `v_e > 0`, `T_max > 0`, `δ_pert ≥ 0`) and Keep-Out Ellipsoid (KOZ) constraints
(`P = Pᵀ`, `0 < λ_min ≤ λ_max`).

**Critical conditional-theorem boundary:** Lean 4 proves conditional theorems *assuming* the
trajectory satisfies `SatisfiesPerturbedHCW` with `‖d_pert(t)‖ ≤ δ_pert`. Lean 4 does **not**
verify that an externally propagated numerical `tudatpy` trajectory satisfies `‖d_pert(t)‖ ≤ δ_pert`;
perturbation budgets (incorporating both differential J2 gravity-gradient and J2 reference-orbit
radius/mean-motion frame effects, radial two-body remainder, solar radiation pressure, and 550 km
atmospheric drag) and nonlinear trajectory residuals are evaluated externally in Python (`tudatpy 1.1.0`).
All four theorem bodies carry intentional `sorry` placeholders here and are proved without `sorry`
in `Solution.lean`.

## Literature Attribution & Novelty Calibration
Several constituent results formalized here are classical or established in the astrodynamics and
control literature---specifically unperturbed HCW coasting dynamics and invariants (Hill 1878;
Clohessy & Wiltshire 1960; `Bounty.target_1` Part 1), variable-mass Tsiolkovsky propellant balance
(Tsiolkovsky 1903; `Bounty.target_1` Part 2), passive drift-safety concepts (Fehse 2003; Breger &
How 2008), smooth HJB verification and convex duality (Vinter 1993; Fleming & Soner 2006;
`Bounty.target_3` Part 1), and classical unperturbed linear reachable-set / B-plane singular-value
limits (Bombardelli & Hernando-Ayuso 2015; Hernando-Ayuso & Bombardelli 2021; Koenig & D'Amico 2018,
arXiv:1804.06099), which are recovered in the unperturbed `δ_pert = 0` subcase of `Bounty.target_3`
and `Bounty.target_4`. Beyond the unperturbed `δ_pert = 0` impulsive limit, this formalization
extends to the `δ_pert > 0` variable-mass continuous finite-thrust regime and provides a
machine-checked Lean 4 package uniting: (1) an exact spectral-norm perturbation integral coasting
tube `I_pert(τ) = δ ∫₀^τ ‖Φ_rv(s)‖₂ ds` and post-commit passive drift-safety invariance theorem;
(2) exact 3D spectral-norm, 1D directional, and 2D encounter B-plane spectral-norm `C¹` dual HJB
subsolution families yielding branch-independent certified fuel lower bounds across differentiable
finite-thrust trajectories with continuous thrust norm on `[0, T]` within the `δ_pert` envelope
(complementing numerical QCQP/Shor SDP relaxations in Vega et al. 2025, arXiv:2510.19058 and CAM
reviews in Pavanello et al. 2025, arXiv:2503.22555); and (3) a kernel-checked 550 km LEO
instantiation aligned with a live `tudatpy` J2 + SRP + exponential-drag benchmark. Wider literature
priority for individual analytical estimates is unknown and not claimed.
-/

public section

namespace Bounty

-- ============================================================================
-- 1. 3D LVLH Vector & Keep-Out Ellipsoid (KOZ) Primitives
-- ============================================================================

/-- 3D vector in the Local-Vertical Local-Horizontal (LVLH) Hill frame:
    index 0 = radial (x), index 1 = along-track (y), index 2 = cross-track (z). -/
abbrev Vec3 := Fin 3 → ℝ

/-- Euclidean inner product on `Vec3`. -/
def vecDot (u v : Vec3) : ℝ :=
  u 0 * v 0 + u 1 * v 1 + u 2 * v 2

/-- Squared Euclidean norm on `Vec3`. -/
def vecNormSq (u : Vec3) : ℝ :=
  vecDot u u

/-- Euclidean norm `‖u‖` on `Vec3`. -/
noncomputable def vecNorm (u : Vec3) : ℝ :=
  Real.sqrt (vecNormSq u)

/-- Componentwise vector addition. -/
def vecAdd (u v : Vec3) : Vec3 :=
  fun i => u i + v i

/-- Componentwise vector subtraction. -/
def vecSub (u v : Vec3) : Vec3 :=
  fun i => u i - v i

/-- Scalar multiplication on `Vec3`. -/
def vecScale (c : ℝ) (u : Vec3) : Vec3 :=
  fun i => c * u i

/-- Zero vector in `Vec3`. -/
def vecZero : Vec3 :=
  fun _ => 0

/-- Quadratic form `dᵀ P d = ‖d‖_P²` defining a Keep-Out Ellipsoid (KOZ). -/
def kozQuad (P : Matrix (Fin 3) (Fin 3) ℝ) (d : Vec3) : ℝ :=
  vecDot d (P.mulVec d)

/-- Symmetric positive-definite KOZ shape matrix with spectral bounds `0 < λ_min ≤ λ_max`. -/
structure KOZMatrix where
  P : Matrix (Fin 3) (Fin 3) ℝ
  lamMin : ℝ
  lamMax : ℝ
  hSymm : P.IsSymm
  hLamMinPos : 0 < lamMin
  hLamOrder : lamMin ≤ lamMax
  hSpecLower : ∀ d : Vec3, lamMin * vecNormSq d ≤ kozQuad P d
  hSpecUpper : ∀ d : Vec3, kozQuad P d ≤ lamMax * vecNormSq d

/-- Non-convex Keep-Out Ellipsoid safety predicate: `‖r - r_deb‖_P ≥ R_KOZ` (squared form). -/
def InKOZSafe (K : KOZMatrix) (R_KOZ : ℝ) (r r_deb : Vec3) : Prop :=
  R_KOZ ^ 2 ≤ kozQuad K.P (vecSub r r_deb)

/-- Ellipsoidal distance `‖r - r_deb‖_P`. -/
noncomputable def kozDist (K : KOZMatrix) (r r_deb : Vec3) : ℝ :=
  Real.sqrt (kozQuad K.P (vecSub r r_deb))

-- ============================================================================
-- 2. Perturbed Clohessy–Wiltshire (HCW) + Tsiolkovsky Dynamics
-- ============================================================================

/-- Physical parameters for perturbed circular-orbit relative motion and finite-thrust propulsion. -/
structure OrbitalParams where
  /-- Effective orbital mean motion `n > 0` (rad/s). -/
  n : ℝ
  /-- Effective exhaust velocity `v_e = I_sp * g_0 > 0` (m/s). -/
  v_e : ℝ
  /-- Maximum available thrust `T_max > 0` (N). -/
  T_max : ℝ
  /-- Uniform bound `δ_pert ≥ 0` on total HCW perturbation residual acceleration (m/s²). -/
  δ_pert : ℝ
  hn : 0 < n
  hve : 0 < v_e
  hTmax : 0 < T_max
  hδ : 0 ≤ δ_pert

/-- Clohessy–Wiltshire (Hill / HCW) relative gravitational + Coriolis acceleration in LVLH. -/
def hcwAccel (n : ℝ) (r v : Vec3) : Vec3 :=
  ![3 * n ^ 2 * r 0 + 2 * n * v 1, -2 * n * v 0, -n ^ 2 * r 2]

/-- Closed-form analytical unperturbed HCW coasting position `r(τ)` from `(r₀, v₀)`. -/
noncomputable def hcwCoastPos (n : ℝ) (r₀ v₀ : Vec3) (τ : ℝ) : Vec3 :=
  ![(4 - 3 * Real.cos (n * τ)) * r₀ 0 + (Real.sin (n * τ) / n) * v₀ 0 +
      (2 / n) * (1 - Real.cos (n * τ)) * v₀ 1,
    6 * (Real.sin (n * τ) - n * τ) * r₀ 0 + r₀ 1 -
      (2 / n) * (1 - Real.cos (n * τ)) * v₀ 0 +
      ((4 * Real.sin (n * τ) - 3 * n * τ) / n) * v₀ 1,
    Real.cos (n * τ) * r₀ 2 + (Real.sin (n * τ) / n) * v₀ 2]

/-- Closed-form analytical unperturbed HCW coasting velocity `v(τ)` from `(r₀, v₀)`. -/
noncomputable def hcwCoastVel (n : ℝ) (r₀ v₀ : Vec3) (τ : ℝ) : Vec3 :=
  ![3 * n * Real.sin (n * τ) * r₀ 0 + Real.cos (n * τ) * v₀ 0 +
      2 * Real.sin (n * τ) * v₀ 1,
    6 * n * (Real.cos (n * τ) - 1) * r₀ 0 - 2 * Real.sin (n * τ) * v₀ 0 +
      (4 * Real.cos (n * τ) - 3) * v₀ 1,
    -n * Real.sin (n * τ) * r₀ 2 + Real.cos (n * τ) * v₀ 2]

/-- Exact conserved HCW relative Jacobi energy along unperturbed coasting motion. -/
noncomputable def hcwEnergy (n : ℝ) (r v : Vec3) : ℝ :=
  (1 / 2) * vecNormSq v - (3 / 2) * n ^ 2 * (r 0) ^ 2 + (1 / 2) * n ^ 2 * (r 2) ^ 2

/-- Exact conserved HCW along-track secular drift invariant `2 n x + ẏ`. -/
def hcwDriftRate (n : ℝ) (r v : Vec3) : ℝ :=
  2 * n * r 0 + v 1

/-- Controlled relative trajectory on `[0, T]` with variable mass and bounded perturbation. -/
structure RelTraj (T : ℝ) where
  r : ℝ → Vec3
  v : ℝ → Vec3
  m : ℝ → ℝ
  u : ℝ → Vec3
  d_pert : ℝ → Vec3

/-- Perturbed HCW + Tsiolkovsky dynamics + thrust/perturbation magnitude bounds on `[0, T]`. -/
def SatisfiesPerturbedHCW (p : OrbitalParams) (T : ℝ) (tr : RelTraj T) : Prop :=
  ∀ t ∈ Set.Icc (0 : ℝ) T,
    0 < tr.m t ∧
    (∀ i : Fin 3, HasDerivAt (fun s => tr.r s i) (tr.v t i) t) ∧
    (∀ i : Fin 3, HasDerivAt (fun s => tr.v s i)
      (hcwAccel p.n (tr.r t) (tr.v t) i + tr.u t i / tr.m t + tr.d_pert t i) t) ∧
    HasDerivAt tr.m (- vecNorm (tr.u t) / p.v_e) t ∧
    vecNorm (tr.u t) ≤ p.T_max ∧
    vecNorm (tr.d_pert t) ≤ p.δ_pert

-- ============================================================================
-- 3. Exact 3D Spectral-Norm & Post-Commit Passive Drift-Safety Primitives
-- ============================================================================

/-- Exact spectral norm (operator 2-norm) `‖Φ_rv(n, τ)‖_2` of the 3×3 HCW velocity-to-position
    transition block `Φ_rv(n, τ) v = hcwCoastPos n vecZero v τ`. -/
noncomputable def hcwSpecNorm (n τ : ℝ) : ℝ :=
  let θ := n * τ
  let a := Real.sin θ
  let b := 2 * (1 - Real.cos θ)
  let d := 4 * Real.sin θ - 3 * θ
  let tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  let det := a * d + b ^ 2
  Real.sqrt ((tr + Real.sqrt (tr ^ 2 - 4 * det ^ 2)) / 2) / n

/-- Running supremum `sup_{s ∈ [0, τ]} ‖Φ_rv(n, s)‖_2` of the HCW spectral norm over `[0, τ]`. -/
noncomputable def hcwSpecSup (n τ : ℝ) : ℝ :=
  sSup (hcwSpecNorm n '' Set.Icc (0 : ℝ) τ)

/-- Exact spectral-norm perturbation drift integral `I_pert(n, δ, τ) = δ · ∫₀^τ ‖Φ_rv(n, s)‖_2 ds`
    bounding position deviation induced by any `L^∞`-bounded perturbation `‖d_pert(s)‖ ≤ δ`. -/
noncomputable def hcwPertDriftIntegral (n δ τ : ℝ) : ℝ :=
  δ * ∫ s in (0 : ℝ)..τ, hcwSpecNorm n s

/-- `coast` is a valid zero-thrust coasting trajectory branching from `tr` at thruster failure
    instant `t_f ∈ [0, T]`. Because `SatisfiesPerturbedHCW p T coast` requires pointwise two-sided
    `HasDerivAt` on `[0, T]`, `coast` is a differentiable (`HasDerivAt`) trajectory on `[0, T]`
    matching `(tr.r t_f, tr.v t_f, tr.m t_f)` at `t_f` with zero thrust on `[t_f, T]` (e.g., a
    differentiable zero-thrust backward extension onto `[0, t_f)`), while only its values on
    `[t_f, T]` are used for post-failure KOZ safety. -/
def IsCoastingFrom (p : OrbitalParams) (T t_f : ℝ) (tr coast : RelTraj T) : Prop :=
  SatisfiesPerturbedHCW p T coast ∧
  coast.r t_f = tr.r t_f ∧
  coast.v t_f = tr.v t_f ∧
  coast.m t_f = tr.m t_f ∧
  ∀ t ∈ Set.Icc t_f T, coast.u t = vecZero

/-- Nominal unperturbed HCW coast clears the exact `I_pert`-inflated Keep-Out Ellipsoid
    over `[t_f, T]` when branching from `(r_f, v_f)` at `t_f`. -/
def SatisfiesDriftBarrier (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (t_f : ℝ) (r_f v_f : Vec3) : Prop :=
  ∀ t ∈ Set.Icc t_f T,
    R_KOZ + Real.sqrt K.lamMax * hcwPertDriftIntegral p.n p.δ_pert (t - t_f) ≤
      kozDist K (hcwCoastPos p.n r_f v_f (t - t_f)) (r_deb t)

-- ============================================================================
-- 4. Dual HJB Verification & 3D Spectral-Norm Fuel Lower-Bound Primitives
-- ============================================================================

/-- A trajectory `tr` is globally feasible for a KOZ conjunction/rendezvous problem
    connecting `(r₀, v₀, m₀)` to terminal state `(r_T, v_T)`. -/
def IsFeasibleCAMTraj (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3) (tr : RelTraj T) : Prop :=
  SatisfiesPerturbedHCW p T tr ∧
  tr.r 0 = r₀ ∧ tr.v 0 = v₀ ∧ tr.m 0 = m₀ ∧
  tr.r T = r_T ∧ tr.v T = v_T ∧
  (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t))

/-- Dual HJB Subsolution (Value Function Certificate) `V(t, r, v, m)` certifying a global
    propellant lower bound across all feasible maneuver branches. -/
def IsDualHJBCertificate (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (V : ℝ → Vec3 → Vec3 → ℝ → ℝ) : Prop :=
  ∀ tr : RelTraj T,
    SatisfiesPerturbedHCW p T tr →
    (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) →
    ∀ t ∈ Set.Icc (0 : ℝ) T,
      ∃ dV : ℝ,
        HasDerivAt (fun s => V s (tr.r s) (tr.v s) (tr.m s)) dV t ∧
        0 ≤ dV + vecNorm (tr.u t) / p.v_e

/-- Explicit analytical certified 3D `Δv` lower bound across all differentiable perturbed-HCW CAM
    trajectories with continuous thrust norm within the `δ_pert` envelope clearing `R_KOZ` at `T`. -/
noncomputable def hcwDualDvLB (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_coast_T r_deb_T : Vec3) : ℝ :=
  ((R_KOZ - kozDist K r_coast_T r_deb_T) / Real.sqrt K.lamMax -
    hcwPertDriftIntegral p.n p.δ_pert T) / hcwSpecSup p.n T

/-- Normalized adjoint HCW phase potential `a(t, r, v)` used in `explicitDualHJB`. -/
noncomputable def dualHJBPhase (p : OrbitalParams) (T : ℝ) (lam : Vec3)
    (t : ℝ) (r v : Vec3) : ℝ :=
  (vecDot lam (hcwCoastPos p.n r v (T - t)) +
    hcwPertDriftIntegral p.n p.δ_pert (T - t)) / (p.v_e * hcwSpecSup p.n T)

/-- Explicit constructive `C¹` (`C^{1,1}`, and `C^∞` away from `t = T`) 3D spectral-norm
    dual HJB subsolution `V(t, r, v, m)`. -/
noncomputable def explicitDualHJB (p : OrbitalParams) (T : ℝ) (lam : Vec3) (a_ref : ℝ)
    (t : ℝ) (r v : Vec3) (m : ℝ) : ℝ :=
  m * (1 - Real.exp (dualHJBPhase p T lam t r v - a_ref))

-- ============================================================================
-- 5. Directional & 2D Encounter B-Plane Spectral-Norm Primitives (target_4)
-- ============================================================================

/-- Adjoint (transpose) action `Φ_rv(n, τ)ᵀ v` of the 3×3 HCW velocity-to-position block. -/
noncomputable def hcwPhiRvTranspose (n τ : ℝ) (v : Vec3) : Vec3 :=
  let θ := n * τ
  let a := Real.sin θ
  let b := 2 * (1 - Real.cos θ)
  let d := 4 * Real.sin θ - 3 * θ
  ![(a * v 0 - b * v 1) / n, (b * v 0 + d * v 1) / n, (a * v 2) / n]

/-- Exact 1D directional HCW velocity-to-position sensitivity `‖Φ_rv(n, τ)ᵀ v_dir‖_2`. -/
noncomputable def hcwDirSens (n : ℝ) (v_dir : Vec3) (τ : ℝ) : ℝ :=
  vecNorm (hcwPhiRvTranspose n τ v_dir)

/-- Running supremum `sup_{s ∈ [0, τ]} ‖Φ_rv(n, s)ᵀ v_dir‖_2` over `[0, τ]`. -/
noncomputable def hcwDirSup (n : ℝ) (v_dir : Vec3) (τ : ℝ) : ℝ :=
  sSup (hcwDirSens n v_dir '' Set.Icc (0 : ℝ) τ)

/-- Exact 1D directional perturbation drift integral `δ · ∫₀^τ ‖Φ_rv(n, s)ᵀ v_dir‖_2 ds`. -/
noncomputable def hcwDirDriftIntegral (n : ℝ) (v_dir : Vec3) (δ τ : ℝ) : ℝ :=
  δ * ∫ s in (0 : ℝ)..τ, hcwDirSens n v_dir s

/-- Normalized 1D directional adjoint HCW phase potential. -/
noncomputable def dirDualHJBPhase (p : OrbitalParams) (T : ℝ) (v_dir : Vec3)
    (t : ℝ) (r v : Vec3) : ℝ :=
  (vecDot v_dir (hcwCoastPos p.n r v (T - t)) +
    hcwDirDriftIntegral p.n v_dir p.δ_pert (T - t)) / (p.v_e * hcwDirSup p.n v_dir T)

/-- Explicit 1D directional dual HJB subsolution `V_dir(t, r, v, m)`. -/
noncomputable def explicitDirDualHJB (p : OrbitalParams) (T : ℝ) (v_dir : Vec3) (a_ref : ℝ)
    (t : ℝ) (r v : Vec3) (m : ℝ) : ℝ :=
  m * (1 - Real.exp (dirDualHJBPhase p T v_dir t r v - a_ref))

/-- Exact 2D encounter B-plane spectral norm `‖[e₁, e₂]ᵀ Φ_rv(n, τ)‖_2` computed as the square root
    of the largest eigenvalue of the 2×2 Gram matrix `G_{ij} = ⟨Φ_rv(n, τ)ᵀ e_i, Φ_rv(n, τ)ᵀ e_j⟩`. -/
noncomputable def hcwBPlaneSpecNorm (n : ℝ) (e₁ e₂ : Vec3) (τ : ℝ) : ℝ :=
  let q₁ := hcwPhiRvTranspose n τ e₁
  let q₂ := hcwPhiRvTranspose n τ e₂
  let g₁₁ := vecNormSq q₁
  let g₂₂ := vecNormSq q₂
  let g₁₂ := vecDot q₁ q₂
  Real.sqrt (((g₁₁ + g₂₂) + Real.sqrt ((g₁₁ - g₂₂) ^ 2 + 4 * g₁₂ ^ 2)) / 2)

/-- Running supremum `sup_{s ∈ [0, τ]} ‖[e₁, e₂]ᵀ Φ_rv(n, s)‖_2` over `[0, τ]`. -/
noncomputable def hcwBPlaneSup (n : ℝ) (e₁ e₂ : Vec3) (τ : ℝ) : ℝ :=
  sSup (hcwBPlaneSpecNorm n e₁ e₂ '' Set.Icc (0 : ℝ) τ)

/-- Exact 2D encounter B-plane perturbation drift integral `δ · ∫₀^τ σ_B(n, e₁, e₂, s) ds`. -/
noncomputable def hcwBPlaneDriftIntegral (n : ℝ) (e₁ e₂ : Vec3) (δ τ : ℝ) : ℝ :=
  δ * ∫ s in (0 : ℝ)..τ, hcwBPlaneSpecNorm n e₁ e₂ s

/-- Orthogonal projection norm `√(⟨e₁, d⟩² + ⟨e₂, d⟩²)` of `d` onto `span(e₁, e₂)`. -/
noncomputable def bPlaneNorm (e₁ e₂ d : Vec3) : ℝ :=
  Real.sqrt ((vecDot e₁ d) ^ 2 + (vecDot e₂ d) ^ 2)

/-- Explicit branch-independent 2D encounter B-plane certified `Δv` lower bound. -/
noncomputable def hcwBPlaneDualDvLB (p : OrbitalParams) (e₁ e₂ : Vec3) (R_B T : ℝ)
    (r_coast_T r_deb_T : Vec3) : ℝ :=
  (R_B - bPlaneNorm e₁ e₂ (vecSub r_coast_T r_deb_T) -
    hcwBPlaneDriftIntegral p.n e₁ e₂ p.δ_pert T) / hcwBPlaneSup p.n e₁ e₂ T

/-- Normalized 2D B-plane adjoint HCW phase potential for direction `c₁ e₁ + c₂ e₂`. -/
noncomputable def bPlaneDualHJBPhase (p : OrbitalParams) (T : ℝ) (e₁ e₂ : Vec3) (c₁ c₂ : ℝ)
    (t : ℝ) (r v : Vec3) : ℝ :=
  (vecDot (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) (hcwCoastPos p.n r v (T - t)) +
    hcwBPlaneDriftIntegral p.n e₁ e₂ p.δ_pert (T - t)) / (p.v_e * hcwBPlaneSup p.n e₁ e₂ T)

/-- Explicit 2D encounter B-plane dual HJB subsolution `V_B(t, r, v, m)`. -/
noncomputable def explicitBPlaneDualHJB (p : OrbitalParams) (T : ℝ) (e₁ e₂ : Vec3)
    (c₁ c₂ a_ref : ℝ) (t : ℝ) (r v : Vec3) (m : ℝ) : ℝ :=
  m * (1 - Real.exp (bPlaneDualHJBPhase p T e₁ e₂ c₁ c₂ t r v - a_ref))

-- ============================================================================
-- Core Certified Theorems (target_1 .. target_4)
-- ============================================================================

/-- **Theorem 2.1 (HCW Coasting Invariants and Variable-Mass Tsiolkovsky Propellant Balance).**
(1) For every `n > 0` and initial LVLH state `(r₀, v₀)`, `(hcwCoastPos, hcwCoastVel)` solves the
unperturbed HCW ODEs for all `τ ∈ ℝ` and conserves `hcwEnergy` and `hcwDriftRate`.
(2) For every `p : OrbitalParams`, `T ≥ 0`, and `tr` satisfying `SatisfiesPerturbedHCW p T tr` with
`ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T)`, exact Tsiolkovsky mass depletion
`m(T) = m(0) exp(-Δv / v_e)`, monotonicity `m(T) ≤ m(0)`, and the thrust-impulse ceiling
`m(0) - m(T) ≤ T_max * T / v_e` hold. -/
theorem target_1 :
    (∀ (n : ℝ) (r₀ v₀ : Vec3), 0 < n →
      hcwCoastPos n r₀ v₀ 0 = r₀ ∧
      hcwCoastVel n r₀ v₀ 0 = v₀ ∧
      (∀ τ : ℝ,
        (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastPos n r₀ v₀ s i) (hcwCoastVel n r₀ v₀ τ i) τ) ∧
        (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastVel n r₀ v₀ s i)
          (hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) i) τ) ∧
        hcwEnergy n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwEnergy n r₀ v₀ ∧
        hcwDriftRate n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwDriftRate n r₀ v₀)) ∧
    (∀ (p : OrbitalParams) (T : ℝ) (tr : RelTraj T),
      0 ≤ T →
      SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc (0 : ℝ) T) →
      let Δv : ℝ := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t
      tr.m T = tr.m 0 * Real.exp (- Δv / p.v_e) ∧
      tr.m 0 - tr.m T = tr.m 0 * (1 - Real.exp (- Δv / p.v_e)) ∧
      tr.m T ≤ tr.m 0 ∧
      tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e) := by
  sorry

/-- **Theorem 3.1 (Exact Spectral-Norm Perturbed Coasting Tube `I_pert`, Post-Commit Passive Drift-Safety Invariance, and Necessity Counterexample).**
(1) For any `p : OrbitalParams`, `0 ≤ t_f ≤ T`, and zero-thrust coasting branch `coast` satisfying
`IsCoastingFrom p T t_f tr coast`, the position deviation from nominal HCW coasting is bounded by
the exact spectral-norm perturbation drift integral `hcwPertDriftIntegral p.n p.δ_pert (t - t_f)`
for all `t ∈ [t_f, T]` (tightening the exponential Grönwall tube by more than 20× on the half-orbit
550 km LEO benchmark).
(2) For `R_KOZ ≥ 0` and minimum commit epoch `0 < t_commit ≤ T`, if `tr` satisfies
`SatisfiesDriftBarrier` (defined with `hcwPertDriftIntegral`) at every post-commit failure epoch
`t_f ∈ [t_commit, T]`, then every zero-thrust post-failure coasting branch `coast`
(`IsCoastingFrom p T t_f tr coast`) remains `InKOZSafe` for all `t ∈ [t_f, T]`.
(3) Necessity counterexample: there exist `p`, `K`, `R_KOZ > 0`, `T > 0`, `r_deb`, `tr`, `coast`,
`t_f ∈ [0, T]`, and `t_hit ∈ [t_f, T]` such that `tr` satisfies `SatisfiesPerturbedHCW` and is
KOZ-safe on `[0, T]`, yet its zero-thrust post-failure coast `coast` violates `InKOZSafe` at `t_hit`. -/
theorem target_2 :
    (∀ (p : OrbitalParams) (T t_f : ℝ) (tr coast : RelTraj T),
      0 ≤ t_f → t_f ≤ T →
      IsCoastingFrom p T t_f tr coast →
      ∀ t ∈ Set.Icc t_f T,
        vecNorm (vecSub (coast.r t) (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f))) ≤
          hcwPertDriftIntegral p.n p.δ_pert (t - t_f)) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ t_commit T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ →
      0 < t_commit →
      t_commit ≤ T →
      (∀ t_f ∈ Set.Icc t_commit T, SatisfiesDriftBarrier p K R_KOZ T r_deb t_f (tr.r t_f) (tr.v t_f)) →
      ∀ t_f ∈ Set.Icc t_commit T, ∀ coast : RelTraj T,
        IsCoastingFrom p T t_f tr coast →
        ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (coast.r t) (r_deb t)) ∧
    (∃ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
        (tr coast : RelTraj T) (t_f t_hit : ℝ),
      0 < R_KOZ ∧ 0 < T ∧
      t_f ∈ Set.Icc (0 : ℝ) T ∧ t_hit ∈ Set.Icc t_f T ∧
      SatisfiesPerturbedHCW p T tr ∧
      (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) ∧
      IsCoastingFrom p T t_f tr coast ∧
      ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit)) := by
  sorry

/-- **Theorem 4.1 (Abstract Dual HJB Verification, 3D Spectral-Norm Dual-HJB Family, Certified Fuel Lower Bound, and 550 km LEO Instantiation).**
(1) For `T ≥ 0`, any `V` satisfying `IsDualHJBCertificate` with terminal upper bound
`V(T, r_T, v_T, m_T) ≤ V_max_T` for all `0 < m_T ≤ m₀` certifies `V(0, r₀, v₀, m₀) - V_max_T ≤ m(0) - m(T)`
across all feasible CAM trajectories (`IsFeasibleCAMTraj`).
(2) For `T > 0` and any `‖lam‖ ≤ 1`, the explicit `C¹` (`C^{1,1}`, `C^∞` away from `t = T`)
function `explicitDualHJB p T lam a_ref` globally satisfies `IsDualHJBCertificate`.
(3) For `R_KOZ ≥ 0`, `T > 0`, and any `tr` satisfying `SatisfiesPerturbedHCW p T tr` with
`ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T)` and terminal `InKOZSafe K R_KOZ (tr.r T) (r_deb T)`,
both `hcwDualDvLB ≤ Δv` and the corresponding Tsiolkovsky propellant lower bound hold.
(4) Conditional instantiation to the 550 km Starlink-altitude LEO parameters using the J2-adjusted
reference mean motion `n_eff = 0.00109640 rad/s`, `T = 2869.5 s`, and the complete quiet-solar
(`F_10.7 = 70`, `r_max = 1100 m`, `v_max = 0.70 m/s`) perturbation envelope `δ_pert = 1.92e-5 m/s²`
(enclosing combined differential J2 + J2 reference-orbit radius/frame mismatch, Coriolis mismatch,
Lagrange radial 2-body remainder, conservative full-SC SRP, and conservative full-SC 550 km drag),
`K.lamMax = 1`, `SatisfiesPerturbedHCW`, `ContinuousOn` thrust norm on `[0, T]`, unmaneuvered miss `≤ 45 m`,
and terminal `InKOZSafe` at `R_KOZ = 1000 m`: certifies `hcwDualDvLB > 0.072 m/s` (external Python
quadrature evaluates the `45 m` miss-boundary value to `≈ 0.076604 m/s`; Lean certifies `> 0.072 m/s`
for all `miss ≤ 45 m`), `Δv > 0.072 m/s`, and the arithmetic suboptimality ceiling
`0.100747 - Δv < 0.029 m/s` (implied by `0.072 < hcwDualDvLB ≤ Δv` relative to the external
fixed-epoch `pygmo`+SLSQP retrograde constant). -/
theorem target_3 :
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
        (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3) (V : ℝ → Vec3 → Vec3 → ℝ → ℝ)
        (V_max_T : ℝ),
      0 ≤ T →
      IsDualHJBCertificate p K R_KOZ T r_deb V →
      (∀ m_T : ℝ, 0 < m_T → m_T ≤ m₀ → V T r_T v_T m_T ≤ V_max_T) →
      ∀ tr : RelTraj T,
        IsFeasibleCAMTraj p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T tr →
        V 0 r₀ v₀ m₀ - V_max_T ≤ tr.m 0 - tr.m T) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (lam : Vec3) (a_ref : ℝ),
      0 < T → vecNorm lam ≤ 1 →
      IsDualHJBCertificate p K R_KOZ T r_deb (explicitDualHJB p T lam a_ref)) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (tr : RelTraj T),
      0 ≤ R_KOZ → 0 < T → SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
      InKOZSafe K R_KOZ (tr.r T) (r_deb T) →
      hcwDualDvLB p K R_KOZ T (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T) ≤
        ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t ∧
      tr.m 0 * (1 - Real.exp (-(hcwDualDvLB p K R_KOZ T
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T)) / p.v_e)) ≤
        tr.m 0 - tr.m T) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (r_deb : ℝ → Vec3)
      (tr : RelTraj (5739 / 2)),
      p.n = 109640 / 100000000 → p.δ_pert = 192 / 10000000 →
      K.lamMax = 1 → SatisfiesPerturbedHCW p (5739 / 2) tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 (5739 / 2)) →
      kozDist K (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ≤ 45 →
      InKOZSafe K 1000 (tr.r (5739 / 2)) (r_deb (5739 / 2)) →
      72 / 1000 < hcwDualDvLB p K 1000 (5739 / 2)
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ∧
        72 / 1000 < ∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t ∧
        100747 / 1000000 - (∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t) <
          29 / 1000) := by
  sorry

/-- **Theorem 5.1 (Directional and 2D Encounter B-Plane Spectral-Norm Dual-HJB Certificates and Dominance Over the 3D Isotropic Bound).**
(1) For `T > 0` and any nonzero projection direction `v_dir ≠ vecZero`, `explicitDirDualHJB p T v_dir a_ref`
globally satisfies `IsDualHJBCertificate`, and every `tr` satisfying `SatisfiesPerturbedHCW p T tr` with
`ContinuousOn` thrust norm on `[0, T]` obeys the 1D directional fuel lower bound
`(⟨v_dir, r(T) - r_coast_T⟩ - I_dir(n, v_dir, δ_pert, T)) / σ̄_dir(n, v_dir, T) ≤ Δv`.
(2) For `T > 0`, any orthonormal encounter B-plane basis `(e₁, e₂)` (`‖e₁‖ = ‖e₂‖ = 1`, `⟨e₁, e₂⟩ = 0`),
and any `(c₁, c₂)` with `c₁² + c₂² ≤ 1`: `explicitBPlaneDualHJB p T e₁ e₂ c₁ c₂ a_ref` globally satisfies
`IsDualHJBCertificate`; moreover, for any `R_B ≥ 0` and any `tr` satisfying `SatisfiesPerturbedHCW p T tr`
with `ContinuousOn` thrust norm on `[0, T]` and B-plane clearance `R_B ≤ bPlaneNorm e₁ e₂ (r(T) - r_deb(T))`, both
`hcwBPlaneDualDvLB ≤ Δv` and the corresponding Tsiolkovsky propellant lower bound hold across all
360-degree B-plane encounter branches.
(3) Dominance over the 3D isotropic spectral norm: for `n > 0`, `T > 0`, `δ ≥ 0`, and any orthonormal
basis `(e₁, e₂)`, pointwise `hcwDirSens n e₁ τ ≤ hcwBPlaneSpecNorm n e₁ e₂ τ ≤ hcwSpecNorm n τ` for
all `τ ∈ ℝ`, and hence `hcwBPlaneSup n e₁ e₂ T ≤ hcwSpecSup n T` and
`hcwBPlaneDriftIntegral n e₁ e₂ δ T ≤ hcwPertDriftIntegral n δ T`. -/
theorem target_4 :
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (v_dir : Vec3) (a_ref : ℝ),
      0 < T → v_dir ≠ vecZero →
      IsDualHJBCertificate p K R_KOZ T r_deb (explicitDirDualHJB p T v_dir a_ref) ∧
      ∀ tr : RelTraj T,
        SatisfiesPerturbedHCW p T tr →
        ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
        (vecDot v_dir (vecSub (tr.r T) (hcwCoastPos p.n (tr.r 0) (tr.v 0) T)) -
          hcwDirDriftIntegral p.n v_dir p.δ_pert T) / hcwDirSup p.n v_dir T ≤
          ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (e₁ e₂ : Vec3),
      0 < T → vecNorm e₁ = 1 → vecNorm e₂ = 1 → vecDot e₁ e₂ = 0 →
      (∀ (c₁ c₂ a_ref : ℝ), c₁ ^ 2 + c₂ ^ 2 ≤ 1 →
        IsDualHJBCertificate p K R_KOZ T r_deb (explicitBPlaneDualHJB p T e₁ e₂ c₁ c₂ a_ref)) ∧
      ∀ (R_B : ℝ) (tr : RelTraj T),
        0 ≤ R_B → SatisfiesPerturbedHCW p T tr →
        ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
        R_B ≤ bPlaneNorm e₁ e₂ (vecSub (tr.r T) (r_deb T)) →
        hcwBPlaneDualDvLB p e₁ e₂ R_B T (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T) ≤
          ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t ∧
        tr.m 0 * (1 - Real.exp (-(hcwBPlaneDualDvLB p e₁ e₂ R_B T
            (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T)) / p.v_e)) ≤
          tr.m 0 - tr.m T) ∧
    (∀ (n T δ : ℝ) (e₁ e₂ : Vec3),
      0 < n → 0 < T → 0 ≤ δ →
      vecNorm e₁ = 1 → vecNorm e₂ = 1 → vecDot e₁ e₂ = 0 →
      (∀ τ : ℝ, hcwDirSens n e₁ τ ≤ hcwBPlaneSpecNorm n e₁ e₂ τ ∧
        hcwBPlaneSpecNorm n e₁ e₂ τ ≤ hcwSpecNorm n τ) ∧
      hcwBPlaneSup n e₁ e₂ T ≤ hcwSpecSup n T ∧
      hcwBPlaneDriftIntegral n e₁ e₂ δ T ≤ hcwPertDriftIntegral n δ T) := by
  sorry

end Bounty

end
