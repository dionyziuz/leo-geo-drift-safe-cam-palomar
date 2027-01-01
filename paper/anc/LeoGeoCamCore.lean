module

public import Mathlib

/-!
# Perturbed LEO Post-Commit Passive Drift-Safety and Exact 3D / B-Plane Spectral-Norm Dual HJB Fuel Lower Bounds

Complete Lean 4 + Mathlib formalization of four core theorems (`Bounty.target_1` through
`Bounty.target_4`) certifying post-commit passive drift-safety (using the exact spectral-norm
perturbation integral `I_pert`) and exact 3D, 1D directional, and 2D encounter B-plane
spectral-norm dual HJB fuel lower bounds under perturbed Hill-Clohessy-Wiltshire (HCW) dynamics
with variable-mass Tsiolkovsky propulsion and Keep-Out Ellipsoid (KOZ) constraints.

All internal auxiliary lemmas are marked `private`. Only the shared statement primitives
and `Bounty.target_1` .. `Bounty.target_4` are public, matching `Challenge.lean`
character-for-character.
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
    `HasDerivAt` on `[0, T]`, `coast` is modeled as a smooth zero-thrust trajectory on `[0, T]`
    matching `(tr.r t_f, tr.v t_f, tr.m t_f)` at `t_f` (equivalently, the smooth zero-thrust backward
    extension of the post-failure coasting arc onto `[0, t_f)`), while only its values on `[t_f, T]`
    are used for post-failure KOZ safety. -/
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
-- Internal Private Auxiliary Lemmas
-- ============================================================================

private lemma p_vecNormSq_nonneg (x : Vec3) : 0 ≤ vecNormSq x := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (x 0), sq_nonneg (x 1), sq_nonneg (x 2)]

private lemma p_vecNorm_nonneg (x : Vec3) : 0 ≤ vecNorm x :=
  Real.sqrt_nonneg _

private lemma p_vecNormSq_eq (x : Vec3) : vecNormSq x = (vecNorm x) ^ 2 :=
  (Real.sq_sqrt (p_vecNormSq_nonneg x)).symm

private lemma p_vecDot_self (x : Vec3) : vecDot x x = vecNormSq x := rfl

private lemma p_vecDot_scale_left (c : ℝ) (x y : Vec3) :
    vecDot (vecScale c x) y = c * vecDot x y := by
  simp only [vecDot, vecScale]; ring

private lemma p_vecDot_zero_left (y : Vec3) : vecDot vecZero y = 0 := by
  simp only [vecDot, vecZero]; norm_num

private lemma p_vecNorm_zero : vecNorm vecZero = 0 := by
  have h : vecNormSq vecZero = 0 := by simp [vecNormSq, vecDot, vecZero]
  simp only [vecNorm, h, Real.sqrt_zero]

private lemma p_vecDot_sub_left (lam a b : Vec3) :
    vecDot lam (vecSub a b) = vecDot lam a - vecDot lam b := by
  simp only [vecDot, vecSub]; ring

private lemma p_vecNorm_scale (c : ℝ) (x : Vec3) : vecNorm (vecScale c x) = |c| * vecNorm x := by
  simp only [vecNorm]
  have hsq : vecNormSq (vecScale c x) = c ^ 2 * vecNormSq x := by
    simp only [vecNormSq, vecDot, vecScale]; ring
  rw [hsq, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

private lemma p_vecDot_sq_le (a b : Vec3) :
    vecDot a b ^ 2 ≤ vecNormSq a * vecNormSq b := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (a 0 * b 1 - a 1 * b 0), sq_nonneg (a 0 * b 2 - a 2 * b 0),
    sq_nonneg (a 1 * b 2 - a 2 * b 1)]

private lemma p_vecDot_le (a b : Vec3) : vecDot a b ≤ vecNorm a * vecNorm b := by
  have h1 : vecDot a b ≤ Real.sqrt (vecNormSq a * vecNormSq b) := by
    have h2 : vecDot a b ≤ |vecDot a b| := le_abs_self _
    have h3 : |vecDot a b| = Real.sqrt (vecDot a b ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    have h4 : Real.sqrt (vecDot a b ^ 2) ≤ Real.sqrt (vecNormSq a * vecNormSq b) :=
      Real.sqrt_le_sqrt (p_vecDot_sq_le a b)
    linarith
  have h5 : Real.sqrt (vecNormSq a * vecNormSq b) = vecNorm a * vecNorm b := by
    simp only [vecNorm]; rw [Real.sqrt_mul (p_vecNormSq_nonneg a)]
  linarith

private lemma p_vecNorm_add_le (x y : Vec3) :
    vecNorm (vecAdd x y) ≤ vecNorm x + vecNorm y := by
  have hsq : vecNormSq (vecAdd x y) ≤ (vecNorm x + vecNorm y) ^ 2 := by
    have hdot := p_vecDot_le x y
    have hx2 : vecNorm x ^ 2 = vecNormSq x := Real.sq_sqrt (p_vecNormSq_nonneg x)
    have hy2 : vecNorm y ^ 2 = vecNormSq y := Real.sq_sqrt (p_vecNormSq_nonneg y)
    have hsum : vecNormSq (vecAdd x y) = vecNormSq x + 2 * vecDot x y + vecNormSq y := by
      simp only [vecNormSq, vecDot, vecAdd]; ring
    nlinarith [hdot, hx2, hy2, hsum]
  have hnn : 0 ≤ vecNorm x + vecNorm y := add_nonneg (p_vecNorm_nonneg _) (p_vecNorm_nonneg _)
  have h := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_sq hnn] at h
  exact h

private lemma p_lamMax_pos (K : KOZMatrix) : 0 < K.lamMax :=
  lt_of_lt_of_le K.hLamMinPos K.hLamOrder

private lemma p_kozInner_cs (K : KOZMatrix) (u v : Vec3) :
    vecDot u (K.P.mulVec v) = vecDot v (K.P.mulVec u) ∧
      vecDot u (K.P.mulVec v) ^ 2 ≤ kozQuad K.P u * kozQuad K.P v := by
  have hsymm : ∀ i j : Fin 3, K.P i j = K.P j i := by
    intro i j
    have h2 := congrFun (congrFun K.hSymm i) j
    simp only [Matrix.transpose_apply] at h2
    exact h2.symm
  have hsym : vecDot u (K.P.mulVec v) = vecDot v (K.P.mulVec u) := by
    simp only [vecDot, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    rw [hsymm 1 0, hsymm 2 0, hsymm 2 1]; ring
  refine ⟨hsym, ?_⟩
  have hquad : ∀ t : ℝ, kozQuad K.P (vecAdd (vecScale t u) v) =
      t ^ 2 * kozQuad K.P u + 2 * t * vecDot u (K.P.mulVec v) + kozQuad K.P v := by
    intro t
    simp only [kozQuad, vecAdd, vecScale, vecDot, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    rw [hsymm 1 0, hsymm 2 0, hsymm 2 1]; ring
  have hge : ∀ x : Vec3, 0 ≤ kozQuad K.P x := fun x =>
    le_trans (mul_nonneg K.hLamMinPos.le (p_vecNormSq_nonneg x)) (K.hSpecLower x)
  by_cases hu : kozQuad K.P u = 0
  · have hinner : vecDot u (K.P.mulVec v) = 0 := by
      by_contra hne
      have h := hge (vecAdd (vecScale (-(kozQuad K.P v + 1) / (2 * vecDot u (K.P.mulVec v))) u) v)
      rw [hquad, hu] at h
      have hcalc : (-(kozQuad K.P v + 1) / (2 * vecDot u (K.P.mulVec v))) ^ 2 * (0 : ℝ)
          + 2 * (-(kozQuad K.P v + 1) / (2 * vecDot u (K.P.mulVec v))) * vecDot u (K.P.mulVec v)
          + kozQuad K.P v = -1 := by field_simp; ring
      rw [hcalc] at h; norm_num at h
    rw [hinner, hu]; simp
  · have hpos : 0 < kozQuad K.P u := lt_of_le_of_ne (hge u) (Ne.symm hu)
    have h := hge (vecAdd (vecScale (-vecDot u (K.P.mulVec v) / kozQuad K.P u) u) v)
    rw [hquad] at h
    have hcalc : (-vecDot u (K.P.mulVec v) / kozQuad K.P u) ^ 2 * kozQuad K.P u
        + 2 * (-vecDot u (K.P.mulVec v) / kozQuad K.P u) * vecDot u (K.P.mulVec v) + kozQuad K.P v
        = kozQuad K.P v - vecDot u (K.P.mulVec v) ^ 2 / kozQuad K.P u := by field_simp; ring
    rw [hcalc] at h
    have hle : vecDot u (K.P.mulVec v) ^ 2 / kozQuad K.P u ≤ kozQuad K.P v := by linarith
    have h2 := (div_le_iff₀ hpos).mp hle
    linarith

private lemma p_kozDist_triangle (K : KOZMatrix) (a b c : Vec3) :
    kozDist K a c ≤ kozDist K b c + Real.sqrt K.lamMax * vecNorm (vecSub a b) := by
  set u := vecSub a b
  set v := vecSub b c
  have hsub : vecSub a c = vecAdd u v := by
    funext i; simp only [u, v, vecSub, vecAdd]; ring
  have hsymm : ∀ i j : Fin 3, K.P i j = K.P j i := by
    intro i j
    have h2 := congrFun (congrFun K.hSymm i) j
    simp only [Matrix.transpose_apply] at h2
    exact h2.symm
  have hge : ∀ x : Vec3, 0 ≤ kozQuad K.P x := fun x =>
    le_trans (mul_nonneg K.hLamMinPos.le (p_vecNormSq_nonneg x)) (K.hSpecLower x)
  have hexpand : kozQuad K.P (vecAdd u v) = kozQuad K.P u + 2 * vecDot u (K.P.mulVec v) + kozQuad K.P v := by
    simp only [kozQuad, vecAdd, vecDot, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    rw [hsymm 1 0, hsymm 2 0, hsymm 2 1]; ring
  have hcs := (p_kozInner_cs K u v).2
  have hcs_sqrt : vecDot u (K.P.mulVec v) ≤ Real.sqrt (kozQuad K.P u) * Real.sqrt (kozQuad K.P v) := by
    have h1 := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (hge u)] at h1
    exact le_trans (le_abs_self _) h1
  have hsq : kozQuad K.P (vecSub a c) ≤ (Real.sqrt (kozQuad K.P u) + Real.sqrt (kozQuad K.P v)) ^ 2 := by
    rw [hsub, hexpand]
    have hu2 : Real.sqrt (kozQuad K.P u) ^ 2 = kozQuad K.P u := Real.sq_sqrt (hge u)
    have hv2 : Real.sqrt (kozQuad K.P v) ^ 2 = kozQuad K.P v := Real.sq_sqrt (hge v)
    nlinarith [hcs_sqrt, hu2, hv2]
  have h1 : kozDist K a c ≤ Real.sqrt (kozQuad K.P u) + kozDist K b c := by
    have hnn : 0 ≤ Real.sqrt (kozQuad K.P u) + Real.sqrt (kozQuad K.P v) :=
      add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hr := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq hnn] at hr
    exact hr
  have h2 : Real.sqrt (kozQuad K.P u) ≤ Real.sqrt K.lamMax * vecNorm u := by
    have hup := K.hSpecUpper u
    have hr := Real.sqrt_le_sqrt hup
    rw [Real.sqrt_mul (p_lamMax_pos K).le] at hr
    exact hr
  linarith

-- ============================================================================
-- Section A: Unperturbed HCW Coasting & Tsiolkovsky Balance (target_1)
-- ============================================================================

private lemma p_hcwCoast_zero (n : ℝ) (r₀ v₀ : Vec3) :
    hcwCoastPos n r₀ v₀ 0 = r₀ ∧ hcwCoastVel n r₀ v₀ 0 = v₀ := by
  constructor
  · funext i
    fin_cases i
    · simp [hcwCoastPos]; ring
    · simp [hcwCoastPos]
    · simp [hcwCoastPos]
  · funext i
    fin_cases i
    · simp [hcwCoastVel]
    · simp [hcwCoastVel]; ring
    · simp [hcwCoastVel]

private lemma p_hcwCoast_hasDerivAt (n : ℝ) (hn : 0 < n) (r₀ v₀ : Vec3) (τ : ℝ) :
    (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastPos n r₀ v₀ s i) (hcwCoastVel n r₀ v₀ τ i) τ) ∧
    (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastVel n r₀ v₀ s i)
      (hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) i) τ) := by
  have hn0 : n ≠ 0 := hn.ne'
  have hθ : HasDerivAt (fun s => n * s) n τ := by simpa using (hasDerivAt_id τ).const_mul n
  have hsin : HasDerivAt (fun s => Real.sin (n * s)) (Real.cos (n * τ) * n) τ :=
    (Real.hasDerivAt_sin _).comp τ hθ
  have hcos : HasDerivAt (fun s => Real.cos (n * s)) (-Real.sin (n * τ) * n) τ :=
    (Real.hasDerivAt_cos _).comp τ hθ
  constructor
  · intro i
    fin_cases i
    · have h1 := ((hcos.const_mul 3).const_sub 4).mul_const (r₀ 0)
      have h2 := (hsin.div_const n).mul_const (v₀ 0)
      have h3 := (((hasDerivAt_const τ (1 : ℝ)).sub hcos).const_mul (2 / n)).mul_const (v₀ 1)
      convert (h1.add h2).add h3 using 1
      · funext s; simp [hcwCoastPos]
      · simp [hcwCoastVel]; field_simp [hn0]
    · have h1 := ((hsin.sub hθ).const_mul 6).mul_const (r₀ 0)
      have h2 := (((hasDerivAt_const τ (1 : ℝ)).sub hcos).const_mul (2 / n)).mul_const (v₀ 0)
      have h3 := (((hsin.const_mul 4).sub (hθ.const_mul 3)).div_const n).mul_const (v₀ 1)
      convert ((h1.add (hasDerivAt_const τ (r₀ 1))).sub h2).add h3 using 1
      · funext s
        simp [hcwCoastPos]
        left
        ring
      · simp [hcwCoastVel]; field_simp [hn0]
    · have h1 := hcos.mul_const (r₀ 2)
      have h2 := (hsin.div_const n).mul_const (v₀ 2)
      convert h1.add h2 using 1
      · funext s; simp [hcwCoastPos]
      · simp [hcwCoastVel]; field_simp [hn0]
  · intro i
    fin_cases i
    · have h1 := (hsin.const_mul (3 * n)).mul_const (r₀ 0)
      have h2 := hcos.mul_const (v₀ 0)
      have h3 := (hsin.const_mul 2).mul_const (v₀ 1)
      convert (h1.add h2).add h3 using 1
      · funext s; simp [hcwCoastVel]
      · simp [hcwAccel, hcwCoastPos, hcwCoastVel]; field_simp [hn0]; ring
    · have h1 := ((hcos.sub_const 1).const_mul (6 * n)).mul_const (r₀ 0)
      have h2 := (hsin.const_mul 2).mul_const (v₀ 0)
      have h3 := ((hcos.const_mul 4).sub_const 3).mul_const (v₀ 1)
      convert (h1.sub h2).add h3 using 1
      · funext s; simp [hcwCoastVel]
      · simp [hcwAccel, hcwCoastPos, hcwCoastVel]; field_simp [hn0]; ring
    · have h1 := (hsin.const_mul (-n)).mul_const (r₀ 2)
      have h2 := hcos.mul_const (v₀ 2)
      convert h1.add h2 using 1
      · funext s; simp [hcwCoastVel]
      · simp [hcwAccel, hcwCoastPos, hcwCoastVel]; field_simp [hn0]; ring

private lemma p_target1_part1 :
    ∀ (n : ℝ) (r₀ v₀ : Vec3), 0 < n →
      hcwCoastPos n r₀ v₀ 0 = r₀ ∧ hcwCoastVel n r₀ v₀ 0 = v₀ ∧
        ∀ (τ : ℝ),
          (∀ (i : Fin 3), HasDerivAt (fun s => hcwCoastPos n r₀ v₀ s i) (hcwCoastVel n r₀ v₀ τ i) τ) ∧
          (∀ (i : Fin 3), HasDerivAt (fun s => hcwCoastVel n r₀ v₀ s i)
            (hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) i) τ) ∧
          hcwEnergy n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwEnergy n r₀ v₀ ∧
          hcwDriftRate n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwDriftRate n r₀ v₀ := by
  intro n r₀ v₀ hn
  obtain ⟨hz1, hz2⟩ := p_hcwCoast_zero n r₀ v₀
  refine ⟨hz1, hz2, fun τ => ?_⟩
  obtain ⟨hpos, hvel⟩ := p_hcwCoast_hasDerivAt n hn r₀ v₀ τ
  refine ⟨hpos, hvel, ?_, ?_⟩
  · have hc2 : Real.cos (n * τ) ^ 2 = 1 - Real.sin (n * τ) ^ 2 := by
      linarith [Real.sin_sq_add_cos_sq (n * τ)]
    unfold hcwEnergy hcwCoastPos hcwCoastVel vecNormSq vecDot
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.tail_cons]
    field_simp [hn.ne']
    ring_nf
    simp only [hc2]
    ring
  · unfold hcwDriftRate hcwCoastPos hcwCoastVel
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [hn.ne']
    ring

private lemma p_target1_part2 :
    ∀ (p : OrbitalParams) (T : ℝ) (tr : RelTraj T),
      0 ≤ T → SatisfiesPerturbedHCW p T tr →
        ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
          let Δv := ∫ (t : ℝ) in 0..T, vecNorm (tr.u t) / tr.m t;
          tr.m T = tr.m 0 * Real.exp (-Δv / p.v_e) ∧
          tr.m 0 - tr.m T = tr.m 0 * (1 - Real.exp (-Δv / p.v_e)) ∧
          tr.m T ≤ tr.m 0 ∧ tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e := by
  intro p T tr hT hsat hcontu
  have hv_e_pos : 0 < p.v_e := p.hve
  have hm_deriv : ∀ t ∈ Set.Icc 0 T, HasDerivAt tr.m (-vecNorm (tr.u t) / p.v_e) t :=
    fun t ht => (hsat t ht).2.2.2.1
  have hm_pos : ∀ t ∈ Set.Icc 0 T, 0 < tr.m t := fun t ht => (hsat t ht).1
  have hu_le : ∀ t ∈ Set.Icc 0 T, vecNorm (tr.u t) ≤ p.T_max := fun t ht => (hsat t ht).2.2.2.2.1
  have hm_cont : ContinuousOn tr.m (Set.Icc 0 T) :=
    fun t ht => (hm_deriv t ht).continuousAt.continuousWithinAt
  have hint : IntervalIntegrable (fun t => vecNorm (tr.u t) / tr.m t) MeasureTheory.volume 0 T :=
    (hcontu.div hm_cont (fun t ht => (hm_pos t ht).ne')).intervalIntegrable_of_Icc hT
  have hF : ∀ t ∈ Set.Icc 0 T,
      HasDerivAt (fun s => -p.v_e * Real.log (tr.m s)) (vecNorm (tr.u t) / tr.m t) t := by
    intro t ht
    convert ((hm_deriv t ht).log (hm_pos t ht).ne').const_mul (-p.v_e) using 1
    field_simp [hv_e_pos.ne']
  have hInt : (∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) =
      -p.v_e * Real.log (tr.m T) - (-p.v_e * Real.log (tr.m 0)) :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (by rw [Set.uIcc_of_le hT]; exact hF) hint
  have hm0_pos : 0 < tr.m 0 := hm_pos 0 ⟨le_rfl, hT⟩
  have hmT_pos : 0 < tr.m T := hm_pos T ⟨hT, le_rfl⟩
  have hΔv_eq : (∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e =
      Real.log (tr.m 0) - Real.log (tr.m T) := by
    rw [hInt]; field_simp [hv_e_pos.ne']; ring
  have hexp : Real.exp (-(∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e) = tr.m T / tr.m 0 := by
    have hneg : -(∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e =
        Real.log (tr.m T) - Real.log (tr.m 0) := by
      rw [neg_div, hΔv_eq]; ring
    rw [hneg, Real.exp_sub, Real.exp_log hmT_pos, Real.exp_log hm0_pos]
  have hmT_eq : tr.m T = tr.m 0 * Real.exp (-(∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e) := by
    rw [hexp]; field_simp [hm0_pos.ne']
  have hg_deriv : ∀ t ∈ Set.Icc 0 T, HasDerivAt (fun s => tr.m s + (p.T_max / p.v_e) * s)
      ((p.T_max - vecNorm (tr.u t)) / p.v_e) t := by
    intro t ht
    have h2 : HasDerivAt (fun s => (p.T_max / p.v_e) * s) (p.T_max / p.v_e) t := by
      simpa using (hasDerivAt_id t).const_mul (p.T_max / p.v_e)
    convert (hm_deriv t ht).add h2 using 1
    ring
  have hmono : MonotoneOn (fun t => tr.m t + (p.T_max / p.v_e) * t) (Set.Icc 0 T) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
      (hm_cont.add (continuousOn_id.const_mul _))
      (fun t ht => (hg_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        rw [(hg_deriv t (interior_subset ht)).deriv]
        exact div_nonneg (sub_nonneg.mpr (hu_le t (interior_subset ht))) hv_e_pos.le)
  have hanti : AntitoneOn tr.m (Set.Icc 0 T) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hm_cont
      (fun t ht => (hm_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        rw [(hm_deriv t (interior_subset ht)).deriv]
        exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (p_vecNorm_nonneg _)) hv_e_pos.le)
  have hm_le : tr.m T ≤ tr.m 0 := hanti ⟨le_rfl, hT⟩ ⟨hT, le_rfl⟩ hT
  have hg_le := hmono ⟨le_rfl, hT⟩ ⟨hT, le_rfl⟩ hT
  have hbound : tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e := by
    have heq : (p.T_max / p.v_e) * T = p.T_max * T / p.v_e := by ring
    dsimp only at hg_le
    rw [heq, mul_zero, add_zero] at hg_le
    linarith
  refine ⟨hmT_eq, ?_, hm_le, hbound⟩
  rw [hmT_eq]; ring

-- ============================================================================
-- Section B: Exact Spectral Norm, Adjoint Derivative & Coasting Tube (target_2)
-- ============================================================================

private lemma p_hcwSpecNorm_nonneg (n τ : ℝ) (hn : 0 < n) : 0 ≤ hcwSpecNorm n τ :=
  div_nonneg (Real.sqrt_nonneg _) hn.le

private lemma p_hcwSpecNorm_pos (n τ : ℝ) (hn : 0 < n) (hτ : 0 < τ) : 0 < hcwSpecNorm n τ := by
  unfold hcwSpecNorm
  set θ := n * τ
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  set det := a * d + b ^ 2
  have hθpos : 0 < θ := mul_pos hn hτ
  have htr_pos : 0 < tr := by
    by_contra hle; push Not at hle
    have ha0 : a = 0 := by nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
    have hd0 : d = 0 := by nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
    have : θ = 0 := by linarith [ha0, hd0]
    linarith
  have hnum_pos : 0 < (tr + Real.sqrt (tr ^ 2 - 4 * det ^ 2)) / 2 := by
    linarith [Real.sqrt_nonneg (tr ^ 2 - 4 * det ^ 2)]
  exact div_pos (Real.sqrt_pos.mpr hnum_pos) hn

private lemma p_hcwSpecNorm_continuous (n : ℝ) : Continuous (hcwSpecNorm n) := by
  unfold hcwSpecNorm; fun_prop

private lemma p_hcwSpecSup_ge (n T τ : ℝ) (hτ0 : 0 ≤ τ) (hτT : τ ≤ T) :
    hcwSpecNorm n τ ≤ hcwSpecSup n T :=
  le_csSup (isCompact_Icc.image (p_hcwSpecNorm_continuous n)).bddAbove ⟨τ, ⟨hτ0, hτT⟩, rfl⟩

private lemma p_hcwSpecSup_pos (n T : ℝ) (hn : 0 < n) (hT : 0 < T) : 0 < hcwSpecSup n T :=
  lt_of_lt_of_le (p_hcwSpecNorm_pos n T hn hT) (p_hcwSpecSup_ge n T T hT.le le_rfl)

private lemma p_hcw_sens_bound (n τ : ℝ) (hn : 0 < n) (w : Vec3) :
    vecNorm (hcwCoastPos n vecZero w τ) ≤ hcwSpecNorm n τ * vecNorm w := by
  set θ := n * τ
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  set det := a * d + b ^ 2
  set disc := tr ^ 2 - 4 * det ^ 2
  set lam := (tr + Real.sqrt disc) / 2
  have hdisc_nn : 0 ≤ disc := by
    have hdisc_eq : disc = (a - d) ^ 2 * ((a + d) ^ 2 + 4 * b ^ 2) := by
      dsimp only [disc, tr, det]; ring
    rw [hdisc_eq]
    exact mul_nonneg (sq_nonneg _) (by nlinarith [sq_nonneg (a + d), sq_nonneg b])
  have hsqrt_sq : Real.sqrt disc ^ 2 = disc := Real.sq_sqrt hdisc_nn
  have hchar : lam ^ 2 - tr * lam + det ^ 2 = 0 := by dsimp only [lam]; nlinarith [hsqrt_sq]
  have hlam_nn : 0 ≤ lam := by
    have htr_nn : 0 ≤ tr := by dsimp only [tr]; nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
    dsimp only [lam]; linarith [Real.sqrt_nonneg disc]
  set p := lam - (a ^ 2 + b ^ 2)
  set r := lam - (b ^ 2 + d ^ 2)
  set q := b * (a - d)
  have hpr_eq : p * r - q ^ 2 = 0 := by
    have h1 : p * r - q ^ 2 = lam ^ 2 - tr * lam + det ^ 2 := by dsimp only [p, r, q, tr, det]; ring
    rw [h1, hchar]
  have hpr_sum : 0 ≤ p + r := by
    have h1 : p + r = Real.sqrt disc := by dsimp only [p, r, lam, tr]; ring
    rw [h1]; exact Real.sqrt_nonneg _
  have hp_nn : 0 ≤ p := by
    by_contra hp; push Not at hp
    have hr_pos : 0 < r := by linarith
    nlinarith [sq_nonneg q, hpr_eq]
  have hr_nn : 0 ≤ r := by
    by_contra hr; push Not at hr
    have hp_pos : 0 < p := by linarith
    nlinarith [sq_nonneg q, hpr_eq]
  have hquad2 : (a * w 0 + b * w 1) ^ 2 + (-b * w 0 + d * w 1) ^ 2 ≤ lam * (w 0 ^ 2 + w 1 ^ 2) := by
    have hdiff : lam * (w 0 ^ 2 + w 1 ^ 2) -
        ((a * w 0 + b * w 1) ^ 2 + (-b * w 0 + d * w 1) ^ 2) =
        p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2 := by dsimp only [p, r, q]; ring
    have hnn : 0 ≤ p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2 := by
      rcases eq_or_lt_of_le hp_nn with hp0 | hppos
      · have hq0 : q = 0 := sq_eq_zero_iff.mp (by rw [← hp0, zero_mul] at hpr_eq; linarith)
        rw [← hp0, hq0]; nlinarith [mul_nonneg hr_nn (sq_nonneg (w 1))]
      · have hmul : p * (p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2) =
            (p * w 0 - q * w 1) ^ 2 + (p * r - q ^ 2) * w 1 ^ 2 := by ring
        rw [hpr_eq, zero_mul, add_zero] at hmul
        exact nonneg_of_mul_nonneg_right (by rw [hmul]; exact sq_nonneg _) hppos
    linarith
  have ha_le_lam : a ^ 2 ≤ lam := by dsimp only [p] at hp_nn; nlinarith [sq_nonneg b]
  have hsum : n ^ 2 * vecNormSq (hcwCoastPos n vecZero w τ) =
      (a * w 0 + b * w 1) ^ 2 + (-b * w 0 + d * w 1) ^ 2 + (a * w 2) ^ 2 := by
    dsimp only [a, b, d, θ]
    simp only [vecNormSq, vecDot, hcwCoastPos, vecZero,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.tail_cons, mul_zero, add_zero, zero_add]
    field_simp [hn.ne']; ring
  have hw : vecNormSq w = w 0 ^ 2 + w 1 ^ 2 + w 2 ^ 2 := by simp only [vecNormSq, vecDot]; ring
  have h3 : (a * w 2) ^ 2 ≤ lam * w 2 ^ 2 := by
    have : (a * w 2) ^ 2 = a ^ 2 * w 2 ^ 2 := by ring
    rw [this]; exact mul_le_mul_of_nonneg_right ha_le_lam (sq_nonneg _)
  have hsq : vecNormSq (hcwCoastPos n vecZero w τ) ≤ (Real.sqrt lam / n) ^ 2 * vecNormSq w := by
    apply le_of_mul_le_mul_left _ (pow_pos hn 2)
    rw [hsum, hw]
    have heq : n ^ 2 * ((Real.sqrt lam / n) ^ 2 * (w 0 ^ 2 + w 1 ^ 2 + w 2 ^ 2)) =
        lam * (w 0 ^ 2 + w 1 ^ 2) + lam * w 2 ^ 2 := by
      rw [div_pow, Real.sq_sqrt hlam_nn]; field_simp [hn.ne']
    rw [heq]; linarith
  have hbound : hcwSpecNorm n τ = Real.sqrt lam / n := rfl
  rw [hbound]; simp only [vecNorm]
  have hSn : 0 ≤ Real.sqrt lam / n := div_nonneg (Real.sqrt_nonneg _) hn.le
  rw [← Real.sqrt_sq hSn, ← Real.sqrt_mul (sq_nonneg _)]
  exact Real.sqrt_le_sqrt hsq

private lemma p_hcw_adj_deriv (p : OrbitalParams) (T t_tgt : ℝ) (tr : RelTraj T)
    (htr : SatisfiesPerturbedHCW p T tr) (t : ℝ) (ht : t ∈ Set.Icc 0 T) (i : Fin 3) :
    HasDerivAt (fun s => hcwCoastPos p.n (tr.r s) (tr.v s) (t_tgt - s) i)
      (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (t_tgt - t) i) t := by
  have ht' := htr t ht
  have hm0 : tr.m t ≠ 0 := ht'.1.ne'
  have hn0 : p.n ≠ 0 := p.hn.ne'
  have hr := ht'.2.1
  have hv := ht'.2.2.1
  have ha0 : hcwAccel p.n (tr.r t) (tr.v t) 0 = 3 * p.n ^ 2 * tr.r t 0 + 2 * p.n * tr.v t 1 := by
    simp [hcwAccel]
  have ha1 : hcwAccel p.n (tr.r t) (tr.v t) 1 = -2 * p.n * tr.v t 0 := by simp [hcwAccel]
  have ha2 : hcwAccel p.n (tr.r t) (tr.v t) 2 = -p.n ^ 2 * tr.r t 2 := by simp [hcwAccel]
  have hθ : HasDerivAt (fun s => p.n * (t_tgt - s)) (-p.n) t := by
    simpa using ((hasDerivAt_id t).const_sub t_tgt).const_mul p.n
  have hsin : HasDerivAt (fun s => Real.sin (p.n * (t_tgt - s)))
      (Real.cos (p.n * (t_tgt - t)) * (-p.n)) t := (Real.hasDerivAt_sin _).comp t hθ
  have hcos : HasDerivAt (fun s => Real.cos (p.n * (t_tgt - s)))
      (-Real.sin (p.n * (t_tgt - t)) * (-p.n)) t := (Real.hasDerivAt_cos _).comp t hθ
  fin_cases i
  · have hA := ((hcos.const_mul 3).const_sub 4).mul (hr 0)
    have hB := (hsin.div_const p.n).mul (hv 0)
    have hC := (((hasDerivAt_const t (1 : ℝ)).sub hcos).const_mul (2 / p.n)).mul (hv 1)
    convert (hA.add hB).add hC using 1
    · funext s; simp [hcwCoastPos]
    · simp only [Pi.sub_apply]; rw [ha0, ha1]
      simp [hcwCoastPos, vecAdd, vecScale, vecZero]; field_simp [hn0, hm0]; ring_nf
  · have hA := ((hsin.sub hθ).const_mul 6).mul (hr 0)
    have hB := (((hasDerivAt_const t (1 : ℝ)).sub hcos).const_mul (2 / p.n)).mul (hv 0)
    have hC := (((hsin.const_mul 4).sub (hθ.const_mul 3)).div_const p.n).mul (hv 1)
    convert ((hA.add (hr 1)).sub hB).add hC using 1
    · funext s; simp [hcwCoastPos]; field_simp [hn0]; ring_nf; simp
    · simp only [Pi.sub_apply]; rw [ha0, ha1]
      simp [hcwCoastPos, vecAdd, vecScale, vecZero]; field_simp [hn0, hm0]; ring_nf
  · have hA := hcos.mul (hr 2)
    have hB := (hsin.div_const p.n).mul (hv 2)
    convert hA.add hB using 1
    · funext s; simp [hcwCoastPos]
    · rw [ha2]; simp [hcwCoastPos, vecAdd, vecScale, vecZero]; field_simp [hn0, hm0]; ring_nf

private lemma p_drift_integral_deriv (f : ℝ → ℝ) (hf : Continuous f) (δ t_tgt t : ℝ) :
    HasDerivAt (fun s => δ * ∫ u in (0 : ℝ)..(t_tgt - s), f u) (-δ * f (t_tgt - t)) t := by
  have hint : HasDerivAt (fun v => ∫ u in (0 : ℝ)..v, f u) (f (t_tgt - t)) (t_tgt - t) :=
    intervalIntegral.integral_hasDerivAt_right
      (hf.intervalIntegrable _ _) (hf.stronglyMeasurableAtFilter _ _) hf.continuousAt
  have hsub : HasDerivAt (fun s => t_tgt - s) (-1) t := (hasDerivAt_id t).const_sub t_tgt
  refine ((hint.comp t hsub).const_mul δ).congr_deriv ?_
  ring

private lemma p_target2_part1_ipert_tube :
    ∀ (p : OrbitalParams) (T t_f : ℝ) (tr coast : RelTraj T),
      0 ≤ t_f → t_f ≤ T → IsCoastingFrom p T t_f tr coast →
      ∀ t ∈ Set.Icc t_f T,
        vecNorm (vecSub (coast.r t) (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f))) ≤
          hcwPertDriftIntegral p.n p.δ_pert (t - t_f) := by
  intro p T t_f tr coast htf0 htfT hcoast t ht
  obtain ⟨hcs, hrf, hvf, _hmf, hu0⟩ := hcoast
  set e : Vec3 := vecSub (coast.r t) (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f))
  set lam : Vec3 := if vecNorm e = 0 then vecZero else vecScale (1 / vecNorm e) e
  have hlam_norm : vecNorm lam ≤ 1 := by
    by_cases hz : vecNorm e = 0
    · simp [lam, hz, p_vecNorm_zero]
    · have hpos : 0 < vecNorm e := lt_of_le_of_ne (p_vecNorm_nonneg e) (Ne.symm hz)
      have h1 : vecNorm lam = 1 := by
        simp only [lam, hz, ↓reduceIte]
        rw [p_vecNorm_scale, abs_of_pos (one_div_pos.mpr hpos), one_div_mul_cancel hz]
      rw [h1]
  have hdot_e : vecDot lam e = vecNorm e := by
    by_cases hz : vecNorm e = 0
    · simp [lam, hz, p_vecDot_zero_left]
    · have h1 : vecDot lam e = (1 / vecNorm e) * vecDot e e := by
        simp [lam, hz, p_vecDot_scale_left]
      rw [h1, p_vecDot_self, p_vecNormSq_eq]; field_simp [hz]
  set g : ℝ → ℝ := fun s =>
    vecDot lam (hcwCoastPos p.n (coast.r s) (coast.v s) (t - s)) +
      hcwPertDriftIntegral p.n p.δ_pert (t - s)
  have hg_deriv : ∀ s ∈ Set.Icc t_f t,
      HasDerivAt g (vecDot lam (hcwCoastPos p.n vecZero (coast.d_pert s) (t - s)) +
        (-p.δ_pert * hcwSpecNorm p.n (t - s))) s := by
    intro s hs
    have hs0T : s ∈ Set.Icc 0 T := ⟨le_trans htf0 hs.1, le_trans hs.2 ht.2⟩
    have hstfT : s ∈ Set.Icc t_f T := ⟨hs.1, le_trans hs.2 ht.2⟩
    have hus : coast.u s = vecZero := hu0 s hstfT
    have hzero : vecAdd (vecScale (1 / coast.m s) (coast.u s)) (coast.d_pert s) = coast.d_pert s := by
      funext i; simp [vecAdd, vecScale, hus, vecZero]
    have h0 := p_hcw_adj_deriv p T t coast hcs s hs0T 0
    have h1 := p_hcw_adj_deriv p T t coast hcs s hs0T 1
    have h2 := p_hcw_adj_deriv p T t coast hcs s hs0T 2
    rw [hzero] at h0 h1 h2
    have hvec : HasDerivAt (fun x => vecDot lam (hcwCoastPos p.n (coast.r x) (coast.v x) (t - x)))
        (vecDot lam (hcwCoastPos p.n vecZero (coast.d_pert s) (t - s))) s := by
      convert ((h0.const_mul (lam 0)).add (h1.const_mul (lam 1))).add (h2.const_mul (lam 2)) using 1
      · funext x; simp [vecDot]
      · simp [vecDot]
    have hdrift : HasDerivAt (fun x => hcwPertDriftIntegral p.n p.δ_pert (t - x))
        (-p.δ_pert * hcwSpecNorm p.n (t - s)) s :=
      p_drift_integral_deriv (hcwSpecNorm p.n) (p_hcwSpecNorm_continuous p.n) p.δ_pert t s
    exact hvec.add hdrift
  have hg_anti : AntitoneOn g (Set.Icc t_f t) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc t_f t)
    · exact fun s hs => (hg_deriv s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (hg_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hsI : s ∈ Set.Icc t_f t := interior_subset hs
      have hs0T : s ∈ Set.Icc 0 T := ⟨le_trans htf0 hsI.1, le_trans hsI.2 ht.2⟩
      rw [(hg_deriv s hsI).deriv]
      have hdot : vecDot lam (hcwCoastPos p.n vecZero (coast.d_pert s) (t - s)) ≤
          vecNorm (hcwCoastPos p.n vecZero (coast.d_pert s) (t - s)) :=
        le_trans (p_vecDot_le lam _) (mul_le_of_le_one_left (p_vecNorm_nonneg _) hlam_norm)
      have hsens := p_hcw_sens_bound p.n (t - s) p.hn (coast.d_pert s)
      have hdle : vecNorm (coast.d_pert s) ≤ p.δ_pert := (hcs s hs0T).2.2.2.2.2
      have hsnn := p_hcwSpecNorm_nonneg p.n (t - s) p.hn
      have hmul := mul_le_mul_of_nonneg_left hdle hsnn
      linarith
  have hle : g t ≤ g t_f := hg_anti ⟨le_rfl, ht.1⟩ ⟨ht.1, le_rfl⟩ ht.1
  have hgt : g t = vecDot lam (coast.r t) := by
    simp only [g, sub_self, (p_hcwCoast_zero p.n _ _).1, hcwPertDriftIntegral,
      intervalIntegral.integral_same, mul_zero, add_zero]
  have hgtf : g t_f = vecDot lam (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f)) +
      hcwPertDriftIntegral p.n p.δ_pert (t - t_f) := by
    simp only [g, hrf, hvf]
  rw [hgt, hgtf] at hle
  have hsub : vecDot lam e = vecDot lam (coast.r t) -
      vecDot lam (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f)) := p_vecDot_sub_left lam _ _
  linarith [hdot_e, hsub, hle]

private lemma p_target2_part2_drift_safe :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ t_commit T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ → 0 < t_commit → t_commit ≤ T →
      (∀ t_f ∈ Set.Icc t_commit T, SatisfiesDriftBarrier p K R_KOZ T r_deb t_f (tr.r t_f) (tr.v t_f)) →
      ∀ t_f ∈ Set.Icc t_commit T, ∀ coast : RelTraj T,
        IsCoastingFrom p T t_f tr coast →
        ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (coast.r t) (r_deb t) := by
  intro p K R_KOZ t_commit T r_deb tr hR htc _htcT hbar t_f htf coast hcoast t ht
  have htube := p_target2_part1_ipert_tube p T t_f tr coast
    (le_trans htc.le htf.1) htf.2 hcoast t ht
  have hbar_t := hbar t_f htf t ht
  have htri := p_kozDist_triangle K
    (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f)) (coast.r t) (r_deb t)
  have hnorm_sym : vecNorm (vecSub (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f)) (coast.r t)) =
      vecNorm (vecSub (coast.r t) (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f))) := by
    simp only [vecNorm, vecNormSq, vecDot, vecSub]; congr 1; ring
  have hmul := mul_le_mul_of_nonneg_left htube (Real.sqrt_nonneg K.lamMax)
  rw [hnorm_sym] at htri
  have hdist_ge : R_KOZ ≤ kozDist K (coast.r t) (r_deb t) := by
    linarith [htri, hbar_t, hmul]
  have hquad_nn : 0 ≤ kozQuad K.P (vecSub (coast.r t) (r_deb t)) :=
    le_trans (mul_nonneg K.hLamMinPos.le (p_vecNormSq_nonneg _)) (K.hSpecLower _)
  have hdist_sq : (kozDist K (coast.r t) (r_deb t)) ^ 2 = kozQuad K.P (vecSub (coast.r t) (r_deb t)) :=
    Real.sq_sqrt hquad_nn
  show R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (coast.r t) (r_deb t))
  rw [← hdist_sq]
  exact pow_le_pow_left₀ hR hdist_ge 2

private lemma p_target2_part3_witness :
    ∃ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
        (tr coast : RelTraj T) (t_f t_hit : ℝ),
      0 < R_KOZ ∧ 0 < T ∧
      t_f ∈ Set.Icc (0 : ℝ) T ∧ t_hit ∈ Set.Icc t_f T ∧
      SatisfiesPerturbedHCW p T tr ∧
      (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) ∧
      IsCoastingFrom p T t_f tr coast ∧
      ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit) := by
  have hquad1 : ∀ d : Vec3, kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ) d = vecNormSq d := by
    intro d; simp only [kozQuad, Matrix.one_mulVec, vecNormSq]
  refine ⟨⟨1, 10, 10, 0, by norm_num, by norm_num, by norm_num, by norm_num⟩,
    ⟨1, 1, 1, by simp [Matrix.IsSymm], by norm_num, by norm_num,
      fun d => by rw [hquad1]; simp, fun d => by rw [hquad1]; simp⟩,
    1, 2, fun _ => vecZero,
    ⟨fun _ => ![0, 0, 2], fun _ => vecZero, fun t => Real.exp (-t / 5),
      fun t => ![0, 0, 2 * Real.exp (-t / 5)], fun _ => vecZero⟩,
    ⟨fun t => ![0, 0, 2 * Real.cos t], fun t => ![0, 0, -2 * Real.sin t],
      fun _ => 1, fun _ => vecZero, fun _ => vecZero⟩,
    0, Real.pi / 2,
    by norm_num, by norm_num, ⟨le_rfl, by norm_num⟩,
    ⟨by linarith [Real.pi_pos], by linarith [Real.pi_lt_four]⟩, ?_, ?_, ?_, ?_⟩
  · intro t ht
    have hexp_pos : 0 < Real.exp (-t / 5) := Real.exp_pos _
    have hnorm_u : vecNorm (![0, 0, 2 * Real.exp (-t / 5)] : Vec3) = 2 * Real.exp (-t / 5) := by
      have h1 : vecNormSq (![0, 0, 2 * Real.exp (-t / 5)] : Vec3) = (2 * Real.exp (-t / 5)) ^ 2 := by
        simp [vecNormSq, vecDot, pow_two]
      simp [vecNorm, h1, Real.sqrt_sq (by positivity : (0 : ℝ) ≤ 2 * Real.exp (-t / 5))]
    refine ⟨hexp_pos, ?_, ?_, ?_, ?_, ?_⟩
    · intro i; fin_cases i <;> simpa [vecZero] using hasDerivAt_const t _
    · intro i; fin_cases i
      · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
      · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
      · have h2 : (2 * Real.exp (-t / 5)) / Real.exp (-t / 5) = 2 := by field_simp [hexp_pos.ne']
        simpa [hcwAccel, vecZero, h2] using hasDerivAt_const t (0 : ℝ)
    · have hder : HasDerivAt (fun s : ℝ => Real.exp (-s / 5)) (Real.exp (-t / 5) * (-1 / 5)) t := by
        simpa using ((hasDerivAt_id t).neg.div_const 5).exp
      rw [hnorm_u]; convert hder using 1; field_simp; ring
    · rw [hnorm_u]
      have hexp_le : Real.exp (-t / 5) ≤ 1 := by
        rw [← Real.exp_zero]; exact Real.exp_le_exp.mpr (by linarith [ht.1])
      linarith
    · simp [vecNorm, vecNormSq, vecDot, vecZero]
  · intro t _
    show (1 : ℝ) ^ 2 ≤ kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ) (vecSub ![0, 0, 2] vecZero)
    rw [hquad1]; norm_num [vecNormSq, vecDot, vecSub, vecZero, pow_two]
  · refine ⟨?_, by funext i; fin_cases i <;> simp, by funext i; fin_cases i <;> simp [vecZero],
      by simp, fun _ _ => rfl⟩
    intro t _
    refine ⟨by norm_num, ?_, ?_,
      by simpa [vecNorm, vecNormSq, vecDot, vecZero] using hasDerivAt_const t (1 : ℝ),
      by simp [vecNorm, vecNormSq, vecDot, vecZero],
      by simp [vecNorm, vecNormSq, vecDot, vecZero]⟩
    · intro i; fin_cases i
      · simpa using hasDerivAt_const t (0 : ℝ)
      · simpa using hasDerivAt_const t (0 : ℝ)
      · simpa using (Real.hasDerivAt_cos t).const_mul 2
    · intro i; fin_cases i
      · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
      · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
      · simpa [hcwAccel, vecZero] using (Real.hasDerivAt_sin t).const_mul (-2)
  · show ¬ (1 : ℝ) ^ 2 ≤ kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ)
      (vecSub ![0, 0, 2 * Real.cos (Real.pi / 2)] vecZero)
    rw [hquad1]; norm_num [vecNormSq, vecDot, vecSub, vecZero, Real.cos_pi_div_two]

-- ============================================================================
-- Section C: Abstract Dual HJB & 3D Spectral-Norm Lower Bound (target_3)
-- ============================================================================

private lemma p_target3_part1_abstract_hjb :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3) (V : ℝ → Vec3 → Vec3 → ℝ → ℝ) (V_max_T : ℝ),
      0 ≤ T → IsDualHJBCertificate p K R_KOZ T r_deb V →
      (∀ m_T : ℝ, 0 < m_T → m_T ≤ m₀ → V T r_T v_T m_T ≤ V_max_T) →
      ∀ tr : RelTraj T, IsFeasibleCAMTraj p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T tr →
        V 0 r₀ v₀ m₀ - V_max_T ≤ tr.m 0 - tr.m T := by
  intro p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T V V_max_T hT hcert hterm tr hfeas
  obtain ⟨hsat_tr, hr0, hv0, hm0eq, hrT, hvT, hsafe⟩ := hfeas
  have hmpos : ∀ t ∈ Set.Icc 0 T, 0 < tr.m t := fun t ht => (hsat_tr t ht).1
  have hm : ∀ t ∈ Set.Icc 0 T, HasDerivAt tr.m (-vecNorm (tr.u t) / p.v_e) t :=
    fun t ht => (hsat_tr t ht).2.2.2.1
  have hψmono : MonotoneOn (fun t => V t (tr.r t) (tr.v t) (tr.m t) - tr.m t) (Set.Icc 0 T) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    · intro t ht; obtain ⟨_, hdV, _⟩ := hcert tr hsat_tr hsafe t ht
      exact (hdV.sub (hm t ht)).continuousAt.continuousWithinAt
    · intro t ht; obtain ⟨_, hdV, _⟩ := hcert tr hsat_tr hsafe t (interior_subset ht)
      exact (hdV.sub (hm t (interior_subset ht))).differentiableAt.differentiableWithinAt
    · intro t ht; obtain ⟨dV, hdV, hdVge⟩ := hcert tr hsat_tr hsafe t (interior_subset ht)
      have hderiv := hdV.sub (hm t (interior_subset ht))
      simp only [Pi.sub_def] at hderiv
      rw [hderiv.deriv]
      have heq : dV - (-vecNorm (tr.u t) / p.v_e) = dV + vecNorm (tr.u t) / p.v_e := by ring
      rw [heq]; exact hdVge
  have hnegmono : AntitoneOn tr.m (Set.Icc 0 T) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 T)
      (fun t ht => (hm t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hm t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        rw [(hm t (interior_subset ht)).deriv]
        exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (p_vecNorm_nonneg _)) p.hve.le)
  have hψle := hψmono ⟨le_rfl, hT⟩ ⟨hT, le_rfl⟩ hT
  have hmle : tr.m T ≤ m₀ := by rw [← hm0eq]; exact hnegmono ⟨le_rfl, hT⟩ ⟨hT, le_rfl⟩ hT
  have hterm' := hterm (tr.m T) (hmpos T ⟨hT, le_rfl⟩) hmle
  dsimp only at hψle
  rw [hr0, hv0, hm0eq, hrT, hvT] at hψle
  linarith

private lemma p_exp_hjb_from_phase (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (phase : ℝ → Vec3 → Vec3 → ℝ) (a_ref : ℝ)
    (hphase : ∀ (tr : RelTraj T), SatisfiesPerturbedHCW p T tr → ∀ t ∈ Set.Icc 0 T,
      ∃ a' : ℝ, HasDerivAt (fun s => phase s (tr.r s) (tr.v s)) a' t ∧
        a' ≤ vecNorm (tr.u t) / (p.v_e * tr.m t)) :
    IsDualHJBCertificate p K R_KOZ T r_deb
      (fun t r v m => m * (1 - Real.exp (phase t r v - a_ref))) := by
  intro tr htr _hsafe t ht
  have hmpos : 0 < tr.m t := (htr t ht).1
  have hmderiv := (htr t ht).2.2.2.1
  obtain ⟨a', ha', ha'le⟩ := hphase tr htr t ht
  have hexp : HasDerivAt (fun s => Real.exp (phase s (tr.r s) (tr.v s) - a_ref))
      (Real.exp (phase t (tr.r t) (tr.v t) - a_ref) * a') t :=
    (Real.hasDerivAt_exp _).comp t (ha'.sub_const a_ref)
  have hV' : HasDerivAt (fun s => tr.m s * (1 - Real.exp (phase s (tr.r s) (tr.v s) - a_ref)))
      ((-vecNorm (tr.u t) / p.v_e) -
        ((-vecNorm (tr.u t) / p.v_e) * Real.exp (phase t (tr.r t) (tr.v t) - a_ref) +
          tr.m t * (Real.exp (phase t (tr.r t) (tr.v t) - a_ref) * a'))) t := by
    convert hmderiv.sub (hmderiv.mul hexp) using 1
    funext s; simp only [Pi.sub_apply, Pi.mul_apply]; ring
  refine ⟨_, hV', ?_⟩
  have hma : tr.m t * a' ≤ vecNorm (tr.u t) / p.v_e := by
    have h1 := mul_le_mul_of_nonneg_left ha'le hmpos.le
    have heq : tr.m t * (vecNorm (tr.u t) / (p.v_e * tr.m t)) = vecNorm (tr.u t) / p.v_e := by
      field_simp [p.hve.ne', hmpos.ne']
    rw [heq] at h1; exact h1
  have heq : ((-vecNorm (tr.u t) / p.v_e) -
        ((-vecNorm (tr.u t) / p.v_e) * Real.exp (phase t (tr.r t) (tr.v t) - a_ref) +
          tr.m t * (Real.exp (phase t (tr.r t) (tr.v t) - a_ref) * a'))) +
        vecNorm (tr.u t) / p.v_e =
      Real.exp (phase t (tr.r t) (tr.v t) - a_ref) * (vecNorm (tr.u t) / p.v_e - tr.m t * a') := by
    ring
  rw [heq]
  exact mul_nonneg (Real.exp_pos _).le (by linarith)

private lemma p_dv_from_phase_cert (p : OrbitalParams) (K : KOZMatrix) (T : ℝ) (r_deb : ℝ → Vec3)
    (tr : RelTraj T) (phase : ℝ → Vec3 → Vec3 → ℝ)
    (hT : 0 < T) (htr : SatisfiesPerturbedHCW p T tr)
    (hcont : ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T))
    (hcert : IsDualHJBCertificate p K 0 T r_deb
      (fun t r v m => m * (1 - Real.exp (phase t r v - phase T (tr.r T) (tr.v T))))) :
    p.v_e * (phase T (tr.r T) (tr.v T) - phase 0 (tr.r 0) (tr.v 0)) ≤
      ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t := by
  set a : ℝ → ℝ := fun s => phase s (tr.r s) (tr.v s)
  set V : ℝ → Vec3 → Vec3 → ℝ → ℝ := fun t r v m => m * (1 - Real.exp (phase t r v - a T))
  have hterm : ∀ m_T : ℝ, 0 < m_T → m_T ≤ tr.m 0 → V T (tr.r T) (tr.v T) m_T ≤ 0 := by
    intro m_T _ _; simp [V, a]
  have hfeas0 : IsFeasibleCAMTraj p K 0 T r_deb (tr.r 0) (tr.v 0) (tr.m 0) (tr.r T) (tr.v T) tr := by
    refine ⟨htr, rfl, rfl, rfl, rfl, rfl, fun t _ => ?_⟩
    unfold InKOZSafe
    have hnn := mul_nonneg K.hLamMinPos.le (p_vecNormSq_nonneg (vecSub (tr.r t) (r_deb t)))
    linarith [K.hSpecLower (vecSub (tr.r t) (r_deb t))]
  have hdual := p_target3_part1_abstract_hjb p K 0 T r_deb (tr.r 0) (tr.v 0) (tr.m 0)
    (tr.r T) (tr.v T) V 0 hT.le hcert hterm tr hfeas0
  set Δv := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t
  have hmT_eq : tr.m T = tr.m 0 * Real.exp (-Δv / p.v_e) := (p_target1_part2 p T tr hT.le htr hcont).1
  have hm0pos : 0 < tr.m 0 := (htr 0 ⟨le_rfl, hT.le⟩).1
  have h1 : tr.m 0 * (1 - Real.exp (a 0 - a T)) ≤ tr.m 0 * (1 - Real.exp (-Δv / p.v_e)) := by
    simp only [V, sub_zero] at hdual
    change tr.m 0 * (1 - Real.exp (a 0 - a T)) ≤ tr.m 0 - tr.m T at hdual
    rw [hmT_eq] at hdual; linarith
  have h2 := le_of_mul_le_mul_left h1 hm0pos
  have h4 := Real.exp_le_exp.mp (by linarith : Real.exp (-Δv / p.v_e) ≤ Real.exp (a 0 - a T))
  have ha_le : a T - a 0 ≤ Δv / p.v_e := by rw [neg_div] at h4; linarith
  have hmul := mul_le_mul_of_nonneg_left ha_le p.hve.le
  have heq : p.v_e * (Δv / p.v_e) = Δv := by field_simp [p.hve.ne']
  rw [heq] at hmul; exact hmul

private lemma p_mass_lb_from_dv_lb (p : OrbitalParams) (T : ℝ) (tr : RelTraj T) (dv_lb : ℝ)
    (hT : 0 ≤ T) (htr : SatisfiesPerturbedHCW p T tr)
    (hcont : ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T))
    (hdv : dv_lb ≤ ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) :
    tr.m 0 * (1 - Real.exp (-dv_lb / p.v_e)) ≤ tr.m 0 - tr.m T := by
  set Δv := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t
  have hmT_eq := (p_target1_part2 p T tr hT htr hcont).1
  have hm0pos : 0 < tr.m 0 := (htr 0 ⟨le_rfl, hT⟩).1
  have hexp : Real.exp (-Δv / p.v_e) ≤ Real.exp (-dv_lb / p.v_e) := by
    apply Real.exp_le_exp.mpr
    have hdiv : dv_lb / p.v_e ≤ Δv / p.v_e := div_le_div_of_nonneg_right hdv p.hve.le
    rw [neg_div, neg_div]; linarith
  have hmass := mul_le_mul_of_nonneg_left (by linarith : 1 - Real.exp (-dv_lb / p.v_e) ≤ 1 - Real.exp (-Δv / p.v_e)) hm0pos.le
  rw [hmT_eq]; linarith

private lemma p_target3_part2_explicit_hjb :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (lam : Vec3) (a_ref : ℝ),
      0 < T → vecNorm lam ≤ 1 →
      IsDualHJBCertificate p K R_KOZ T r_deb (explicitDualHJB p T lam a_ref) := by
  intro p K R_KOZ T r_deb lam a_ref hT hlam
  apply p_exp_hjb_from_phase p K R_KOZ T r_deb (dualHJBPhase p T lam) a_ref
  intro tr htr t ht
  have hmpos : 0 < tr.m t := (htr t ht).1
  have hΦ0 := p_hcw_adj_deriv p T T tr htr t ht 0
  have hΦ1 := p_hcw_adj_deriv p T T tr htr t ht 1
  have hΦ2 := p_hcw_adj_deriv p T T tr htr t ht 2
  have hvec : HasDerivAt (fun s => vecDot lam (hcwCoastPos p.n (tr.r s) (tr.v s) (T - s)))
      (vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t))) t := by
    convert ((hΦ0.const_mul (lam 0)).add (hΦ1.const_mul (lam 1))).add (hΦ2.const_mul (lam 2)) using 1
    · funext s; simp [vecDot]
    · simp [vecDot]
  have hdrift := p_drift_integral_deriv (hcwSpecNorm p.n) (p_hcwSpecNorm_continuous p.n) p.δ_pert T t
  refine ⟨_, (hvec.add hdrift).div_const (p.v_e * hcwSpecSup p.n T), ?_⟩
  have hTt : 0 ≤ T - t := by linarith [ht.2]
  have hTt_le : T - t ≤ T := by linarith [ht.1]
  have hST_pos : 0 < hcwSpecSup p.n T := p_hcwSpecSup_pos p.n T p.hn hT
  have hSTt_nn : 0 ≤ hcwSpecNorm p.n (T - t) := p_hcwSpecNorm_nonneg p.n (T - t) p.hn
  have hdot : vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) ≤
      vecNorm (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) :=
    le_trans (p_vecDot_le lam _) (mul_le_of_le_one_left (p_vecNorm_nonneg _) hlam)
  have hΦnorm := p_hcw_sens_bound p.n (T - t) p.hn (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t))
  have hw_norm : vecNorm (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) ≤
      vecNorm (tr.u t) / tr.m t + p.δ_pert := by
    have h1 := p_vecNorm_add_le (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)
    have h2 : vecNorm (vecScale (1 / tr.m t) (tr.u t)) = vecNorm (tr.u t) / tr.m t := by
      rw [p_vecNorm_scale, abs_of_pos (one_div_pos.mpr hmpos)]; ring
    linarith [h1, h2, (htr t ht).2.2.2.2.2]
  have hnum_le : vecDot lam (hcwCoastPos p.n vecZero
      (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
      -p.δ_pert * hcwSpecNorm p.n (T - t) ≤
      hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t) := by
    have hmul := mul_le_mul_of_nonneg_left hw_norm hSTt_nn
    linarith
  have hmono : hcwSpecNorm p.n (T - t) ≤ hcwSpecSup p.n T := p_hcwSpecSup_ge p.n T (T - t) hTt hTt_le
  have hU : 0 ≤ vecNorm (tr.u t) / tr.m t := div_nonneg (p_vecNorm_nonneg _) hmpos.le
  have hstep : hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t) ≤
      hcwSpecSup p.n T * (vecNorm (tr.u t) / tr.m t) := mul_le_mul_of_nonneg_right hmono hU
  have hden_pos : 0 < p.v_e * hcwSpecSup p.n T := mul_pos p.hve hST_pos
  calc (vecDot lam (hcwCoastPos p.n vecZero
          (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
          -p.δ_pert * hcwSpecNorm p.n (T - t)) / (p.v_e * hcwSpecSup p.n T)
      ≤ (hcwSpecSup p.n T * (vecNorm (tr.u t) / tr.m t)) / (p.v_e * hcwSpecSup p.n T) :=
        div_le_div_of_nonneg_right (le_trans hnum_le hstep) hden_pos.le
    _ = vecNorm (tr.u t) / (p.v_e * tr.m t) := by field_simp [p.hve.ne', hmpos.ne', hST_pos.ne']

private lemma p_target3_part3_dv_lb :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ → 0 < T → SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
      InKOZSafe K R_KOZ (tr.r T) (r_deb T) →
      hcwDualDvLB p K R_KOZ T (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T) ≤
        ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t ∧
      tr.m 0 * (1 - Real.exp (-(hcwDualDvLB p K R_KOZ T
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T)) / p.v_e)) ≤
        tr.m 0 - tr.m T := by
  intro p K R_KOZ T r_deb tr hR hT htr hcont hsafeT
  set r_coast_T := hcwCoastPos p.n (tr.r 0) (tr.v 0) T
  set diff := vecSub (tr.r T) r_coast_T
  set lam : Vec3 := if vecNorm diff = 0 then vecZero else vecScale (1 / vecNorm diff) diff
  have hlam_norm : vecNorm lam ≤ 1 := by
    by_cases hz : vecNorm diff = 0
    · simp [lam, hz, p_vecNorm_zero]
    · have hpos : 0 < vecNorm diff := lt_of_le_of_ne (p_vecNorm_nonneg diff) (Ne.symm hz)
      simp only [lam, hz, ↓reduceIte]
      rw [p_vecNorm_scale, abs_of_pos (one_div_pos.mpr hpos), one_div_mul_cancel hz]
  have hdotdiff : vecDot lam diff = vecNorm diff := by
    by_cases hz : vecNorm diff = 0
    · simp [lam, hz, p_vecDot_zero_left]
    · have h1 : vecDot lam diff = (1 / vecNorm diff) * vecDot diff diff := by
        simp [lam, hz, p_vecDot_scale_left]
      rw [h1, p_vecDot_self, p_vecNormSq_eq]; field_simp [hz]
  have hcert := p_target3_part2_explicit_hjb p K 0 T r_deb lam
    (dualHJBPhase p T lam T (tr.r T) (tr.v T)) hT hlam_norm
  have hdv := p_dv_from_phase_cert p K T r_deb tr (dualHJBPhase p T lam) hT htr hcont hcert
  have hST_pos := p_hcwSpecSup_pos p.n T p.hn hT
  have hphase_eq : p.v_e * (dualHJBPhase p T lam T (tr.r T) (tr.v T) -
      dualHJBPhase p T lam 0 (tr.r 0) (tr.v 0)) =
      (vecNorm diff - hcwPertDriftIntegral p.n p.δ_pert T) / hcwSpecSup p.n T := by
    have hdot' : vecDot lam (tr.r T) - vecDot lam r_coast_T = vecNorm diff := by
      rw [← p_vecDot_sub_left]; exact hdotdiff
    simp only [dualHJBPhase, sub_self, sub_zero, (p_hcwCoast_zero p.n _ _).1,
      hcwPertDriftIntegral, intervalIntegral.integral_same, mul_zero, add_zero]
    field_simp [p.hve.ne', hST_pos.ne']
    linarith [hdot']
  rw [hphase_eq] at hdv
  have hRle : R_KOZ ≤ kozDist K (tr.r T) (r_deb T) := by
    have h := Real.sqrt_le_sqrt hsafeT; rw [Real.sqrt_sq hR] at h; exact h
  have htri := p_kozDist_triangle K (tr.r T) r_coast_T (r_deb T)
  have hsqrtpos : 0 < Real.sqrt K.lamMax := Real.sqrt_pos.mpr (p_lamMax_pos K)
  have hnormdiff_ge : (R_KOZ - kozDist K r_coast_T (r_deb T)) / Real.sqrt K.lamMax ≤ vecNorm diff := by
    rw [div_le_iff₀ hsqrtpos]; linarith
  have hlb_le : hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T) ≤
      ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t := by
    refine le_trans ?_ hdv
    unfold hcwDualDvLB
    gcongr
  exact ⟨hlb_le, p_mass_lb_from_dv_lb p T tr _ hT.le htr hcont hlb_le⟩

-- Elementary half-orbit spectral-norm bounds for 550 km LEO instantiation (target_3 part 4)

private lemma p_one_sub_cos_le (θ : ℝ) : 1 - Real.cos θ ≤ θ ^ 2 / 2 := by
  have h1 : 1 - Real.cos θ = 2 * Real.sin (θ / 2) ^ 2 := by
    have hc := Real.cos_two_mul (θ / 2)
    have hs := Real.sin_sq_add_cos_sq (θ / 2)
    have heq : 2 * (θ / 2) = θ := by ring
    rw [heq] at hc; nlinarith
  have h2 : |Real.sin (θ / 2)| ≤ |θ / 2| := Real.abs_sin_le_abs
  have h3 : Real.sin (θ / 2) ^ 2 ≤ (θ / 2) ^ 2 := by
    nlinarith [sq_abs (Real.sin (θ / 2)), sq_abs (θ / 2),
      abs_nonneg (Real.sin (θ / 2)), abs_nonneg (θ / 2)]
  nlinarith

private lemma p_cos_le_quad (u : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ Real.pi / 2) :
    Real.cos u ≤ 1 - (3 / 10 : ℝ) * u ^ 2 := by
  set f : ℝ → ℝ := fun x => 1 - (3 / 10 : ℝ) * x ^ 2 - Real.cos x
  have hderiv : ∀ x ∈ Set.Icc (0 : ℝ) (Real.pi / 2), HasDerivAt f (Real.sin x - (3 / 5 : ℝ) * x) x := by
    intro x _
    have hp : HasDerivAt (fun y : ℝ => (3 / 10 : ℝ) * y ^ 2) ((3 / 10 : ℝ) * (2 * x)) x := by
      simpa using (hasDerivAt_pow 2 x).const_mul (3 / 10 : ℝ)
    convert ((hasDerivAt_const x (1 : ℝ)).sub hp).sub (Real.hasDerivAt_cos x) using 1; ring
  have hmono : MonotoneOn f (Set.Icc (0 : ℝ) (Real.pi / 2)) :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun x hx => (hderiv x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hderiv x (interior_subset hx)).differentiableAt.differentiableWithinAt)
      (fun x hx => by
        have hx' := interior_subset hx
        rw [(hderiv x hx').deriv]
        have hsin := Real.mul_le_sin hx'.1 hx'.2
        have hpi := Real.pi_lt_d4
        have hcoef : (3 / 5 : ℝ) ≤ 2 / Real.pi := by rw [le_div_iff₀ Real.pi_pos]; linarith
        nlinarith [hx'.1])
  have hfu := hmono ⟨le_rfl, by positivity⟩ ⟨hu0, hu1⟩ hu0
  dsimp only [f] at hfu; simp only [zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    mul_zero, sub_zero, Real.cos_zero, sub_self] at hfu
  linarith

private lemma p_spec_le_frob (n τ : ℝ) (hn : 0 < n) :
    hcwSpecNorm n τ ≤
      Real.sqrt (Real.sin (n * τ) ^ 2 + 2 * (2 * (1 - Real.cos (n * τ))) ^ 2 +
        (4 * Real.sin (n * τ) - 3 * (n * τ)) ^ 2) / n := by
  unfold hcwSpecNorm
  set θ := n * τ
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  set det := a * d + b ^ 2
  have htr_nn : 0 ≤ tr := by dsimp only [tr]; nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
  have hsq_le : Real.sqrt (tr ^ 2 - 4 * det ^ 2) ≤ tr := by
    rw [Real.sqrt_le_left htr_nn]; nlinarith [sq_nonneg det]
  exact div_le_div_of_nonneg_right (Real.sqrt_le_sqrt (by linarith)) hn.le

private lemma p_spec_bound_first_half (n τ : ℝ) (hn : 0 < n)
    (hθ0 : 0 ≤ n * τ) (hθ1 : n * τ ≤ Real.pi / 2) :
    hcwSpecNorm n τ ≤ ((3 / 2 : ℝ) * (n * τ) + (4 / 5 : ℝ) * (n * τ) ^ 2) / n := by
  set θ := n * τ
  have hsin_le := Real.sin_le hθ0
  have hsin_ge := Real.mul_le_sin hθ0 hθ1
  have hsin_nn := Real.sin_nonneg_of_nonneg_of_le_pi hθ0 (by linarith [Real.pi_pos])
  have hcos_le := p_one_sub_cos_le θ
  have hcos_nn : 0 ≤ 1 - Real.cos θ := by linarith [Real.cos_le_one θ]
  have hpi := Real.pi_lt_d4
  have h2pi : (1 / 2 : ℝ) ≤ 2 / Real.pi := by rw [le_div_iff₀ Real.pi_pos]; linarith
  have hd_lo : -θ ≤ 4 * Real.sin θ - 3 * θ := by nlinarith
  have hd_hi : 4 * Real.sin θ - 3 * θ ≤ θ := by linarith
  have htr_le : Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 + (4 * Real.sin θ - 3 * θ) ^ 2 ≤
      ((3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2) ^ 2 := by
    have hθ_ub : θ ≤ 1.571 := by linarith
    have hpoly : 2 * θ ^ 2 + 2 * θ ^ 4 ≤ ((3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2) ^ 2 := by
      have hdiff : ((3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2) ^ 2 - (2 * θ ^ 2 + 2 * θ ^ 4) =
          θ ^ 2 * ((1 / 4 : ℝ) + (12 / 5 : ℝ) * θ - (34 / 25 : ℝ) * θ ^ 2) := by ring
      have hfac : 0 ≤ (1 / 4 : ℝ) + (12 / 5 : ℝ) * θ - (34 / 25 : ℝ) * θ ^ 2 := by nlinarith
      nlinarith [sq_nonneg θ]
    nlinarith
  have hrhs_nn : 0 ≤ (3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2 := by nlinarith [sq_nonneg θ]
  exact le_trans (p_spec_le_frob n τ hn)
    (div_le_div_of_nonneg_right ((Real.sqrt_le_left hrhs_nn).mpr htr_le) hn.le)

private lemma p_spec_cap_from_tr_det (tr det C : ℝ) (htr2C : tr ≤ 2 * C)
    (hpoly : C * tr ≤ C ^ 2 + det ^ 2) :
    (tr + Real.sqrt (tr ^ 2 - 4 * det ^ 2)) / 2 ≤ C := by
  have hsqrt_le : Real.sqrt (tr ^ 2 - 4 * det ^ 2) ≤ 2 * C - tr := by
    rw [Real.sqrt_le_left (by linarith)]
    have hdiff : (2 * C - tr) ^ 2 - (tr ^ 2 - 4 * det ^ 2) = 4 * (C ^ 2 + det ^ 2 - C * tr) := by ring
    linarith
  linarith

private lemma p_spec_bound_second_half (n τ : ℝ) (hn : 0 < n)
    (hθ0 : Real.pi / 2 ≤ n * τ) (hθ1 : n * τ ≤ Real.pi) :
    hcwSpecNorm n τ ≤ (11 - (22 / 5 : ℝ) * (Real.pi - n * τ)) / n ∧
    hcwSpecNorm n τ ≤ (1093 / 100 : ℝ) / n := by
  set θ := n * τ
  set u := Real.pi - θ
  set tr := Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 + (4 * Real.sin θ - 3 * θ) ^ 2
  set det := Real.sin θ * (4 * Real.sin θ - 3 * θ) + (2 * (1 - Real.cos θ)) ^ 2
  have hu0 : 0 ≤ u := by linarith
  have hu1 : u ≤ Real.pi / 2 := by linarith
  have hu_ub : u ≤ 1.571 := by linarith [Real.pi_lt_d4]
  have hsin_eq : Real.sin θ = Real.sin u := by
    have : θ = Real.pi - u := by dsimp only [u]; ring
    rw [this, Real.sin_pi_sub]
  have hcos_eq : Real.cos θ = -Real.cos u := by
    have : θ = Real.pi - u := by dsimp only [u]; ring
    rw [this, Real.cos_pi_sub]
  have ha_nn : 0 ≤ Real.sin θ := by rw [hsin_eq]; exact Real.sin_nonneg_of_nonneg_of_le_pi hu0 (by linarith [Real.pi_pos])
  have ha_le : Real.sin θ ≤ u := by rw [hsin_eq]; exact Real.sin_le hu0
  have ha_ge : (2 / Real.pi) * u ≤ Real.sin θ := by rw [hsin_eq]; exact Real.mul_le_sin hu0 hu1
  have hcos_u_le := p_cos_le_quad u hu0 hu1
  have hcos_u_ge : 1 - u ^ 2 / 2 ≤ Real.cos u := by linarith [p_one_sub_cos_le u]
  have hb_eq : 2 * (1 - Real.cos θ) = 2 * (1 + Real.cos u) := by rw [hcos_eq]; ring
  have hb_le : 2 * (1 - Real.cos θ) ≤ 4 - (3 / 5 : ℝ) * u ^ 2 := by linarith
  have hb_ge : 4 - u ^ 2 ≤ 2 * (1 - Real.cos θ) := by linarith
  have hb_nn : 0 ≤ 2 * (1 - Real.cos θ) := by linarith [Real.cos_le_one θ]
  have hpi_lt := Real.pi_lt_d4
  have hpi_gt := Real.pi_gt_d4
  have h8pi : (5546 / 1000 : ℝ) ≤ 3 + 8 / Real.pi := by
    have : (2546 / 1000 : ℝ) ≤ 8 / Real.pi := by rw [le_div_iff₀ Real.pi_pos]; linarith
    linarith
  have hd_neg : 4 * Real.sin θ - 3 * θ ≤ 0 := by linarith [Real.sin_le_one θ]
  have hd_abs_le : -(4 * Real.sin θ - 3 * θ) ≤ 9425 / 1000 - (5546 / 1000) * u := by
    have h1 : -(4 * Real.sin θ - 3 * θ) = 3 * Real.pi - 3 * u - 4 * Real.sin θ := by dsimp only [u]; ring
    have h2 : 4 * ((2 / Real.pi) * u) ≤ 4 * Real.sin θ := by linarith
    have h3 : 3 * u + 4 * ((2 / Real.pi) * u) = (3 + 8 / Real.pi) * u := by ring
    nlinarith
  have htr_ub : tr ≤ u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 +
      (9425 / 1000 - (5546 / 1000) * u) ^ 2 := by
    have h1 := pow_le_pow_left₀ ha_nn ha_le 2
    have h2 := pow_le_pow_left₀ hb_nn hb_le 2
    have h3 : (4 * Real.sin θ - 3 * θ) ^ 2 ≤ (9425 / 1000 - (5546 / 1000) * u) ^ 2 := by
      have : (4 * Real.sin θ - 3 * θ) ^ 2 = (-(4 * Real.sin θ - 3 * θ)) ^ 2 := by ring
      rw [this]; exact pow_le_pow_left₀ (by linarith) hd_abs_le 2
    dsimp only [tr]; linarith
  have htr_quad : u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 +
      (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤
      u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) + (9425 / 1000 - (5546 / 1000) * u) ^ 2 := by
    have hu2 : u ^ 2 ≤ 247 / 100 := le_trans (pow_le_pow_left₀ hu0 hu_ub 2) (by norm_num)
    have hu4 : u ^ 4 ≤ (247 / 100 : ℝ) * u ^ 2 := by
      calc u ^ 4 = u ^ 2 * u ^ 2 := by ring
        _ ≤ (247 / 100 : ℝ) * u ^ 2 := mul_le_mul_of_nonneg_right hu2 (sq_nonneg u)
    have hdiff : (u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) + (9425 / 1000 - (5546 / 1000) * u) ^ 2) -
        (u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 + (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
        (178 / 100 : ℝ) * u ^ 2 - (18 / 25 : ℝ) * u ^ 4 := by ring
    linarith
  have hpoly_q : u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) +
      (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤ (11 - (22 / 5 : ℝ) * u) ^ 2 := by
    have hdiff : (11 - (22 / 5 : ℝ) * u) ^ 2 -
        (u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) + (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
        271 / 1600 + u * (77421 / 10000 - (1144529 / 250000) * u) := by ring
    have hprod : 0 ≤ u * (77421 / 10000 - (1144529 / 250000 : ℝ) * u) :=
      mul_nonneg hu0 (by linarith)
    linarith
  constructor
  · have hrhs_nn : 0 ≤ 11 - (22 / 5 : ℝ) * u := by linarith
    exact le_trans (p_spec_le_frob n τ hn)
      (div_le_div_of_nonneg_right ((Real.sqrt_le_left hrhs_nn).mpr
        (le_trans htr_ub (le_trans htr_quad hpoly_q))) hn.le)
  · unfold hcwSpecNorm
    apply div_le_div_of_nonneg_right _ hn.le
    rw [Real.sqrt_le_left (by norm_num : (0 : ℝ) ≤ 1093 / 100)]
    set C : ℝ := (109 / 10 : ℝ) ^ 2
    have hC_le : C ≤ (1093 / 100 : ℝ) ^ 2 := by dsimp only [C]; norm_num
    refine le_trans ?_ hC_le
    have hCpos : 0 ≤ C := by dsimp only [C]; norm_num
    have htr_le_2C : tr ≤ 2 * C := by
      have hle11 : 11 - (22 / 5 : ℝ) * u ≤ 11 := by linarith only [hu0]
      have h1 : (11 - (22 / 5 : ℝ) * u) ^ 2 ≤ 121 :=
        le_trans (pow_le_pow_left₀ (by linarith only [hu_ub]) hle11 2) (by norm_num)
      exact le_trans (le_trans htr_ub (le_trans htr_quad (le_trans hpoly_q h1)))
        (by dsimp only [C]; norm_num)
    apply p_spec_cap_from_tr_det tr det C htr_le_2C
    by_cases hcase : u ≤ 1 / 2
    · have hu2 : u ^ 2 ≤ 1 / 4 := le_trans (pow_le_pow_left₀ hu0 hcase 2) (by norm_num)
      have hu4 : u ^ 4 ≤ (1 / 4 : ℝ) * u ^ 2 := by
        calc u ^ 4 = u ^ 2 * u ^ 2 := by ring
          _ ≤ (1 / 4 : ℝ) * u ^ 2 := mul_le_mul_of_nonneg_right hu2 (sq_nonneg u)
      have htr_small : tr ≤ 12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2 := by
        have hdiff : (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) -
            (u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 + (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
            3 / 320 + (421 / 10000) * u + (60471 / 250000) * u ^ 2 - (18 / 25) * u ^ 4 := by ring
        linarith [htr_ub, hdiff, hu4, mul_nonneg (by norm_num : (0 : ℝ) ≤ 421 / 10000) hu0,
          mul_nonneg (by norm_num : (0 : ℝ) ≤ 15471 / 250000) (sq_nonneg u)]
      have hdet_ge : 16 - (107 / 10 : ℝ) * u ≤ det := by
        have h1 := pow_le_pow_left₀ (by linarith : 0 ≤ 4 - u ^ 2) hb_ge 2
        have h2 : -(u * (9425 / 1000 - (5546 / 1000) * u)) ≤ Real.sin θ * (4 * Real.sin θ - 3 * θ) := by
          have hm := mul_le_mul ha_le hd_abs_le (by linarith) hu0; linarith
        have hdiff : ((4 - u ^ 2) ^ 2 - u * (9425 / 1000 - (5546 / 1000) * u)) -
            (16 - (107 / 10 : ℝ) * u) = u * (1275 / 1000 - (2454 / 1000) * u) + u ^ 4 := by ring
        have hprod := mul_nonneg hu0 (by linarith : 0 ≤ 1275 / 1000 - (2454 / 1000 : ℝ) * u)
        dsimp only [det]; linarith [h1, h2, hdiff, hprod, sq_nonneg (u ^ 2)]
      have hdet_sq := pow_le_pow_left₀ (by linarith : (0 : ℝ) ≤ 16 - (107 / 10 : ℝ) * u) hdet_ge 2
      have hcomb : C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) ≤
          C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 := by
        have hdiff : C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 -
            C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) =
            148157 / 10000 + u * (2414649 / 200 - (1273427 / 500) * u) := by dsimp only [C]; ring
        have hprod := mul_nonneg hu0 (by linarith : 0 ≤ 2414649 / 200 - (1273427 / 500 : ℝ) * u)
        linarith
      calc C * tr ≤ C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) :=
            mul_le_mul_of_nonneg_left htr_small hCpos
        _ ≤ C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 := hcomb
        _ ≤ C ^ 2 + det ^ 2 := by gcongr
    · push Not at hcase
      have htr_small : tr ≤ C := by
        have hdiff : C - (u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) +
            (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
            -3233 / 1600 + u * (1045421 / 10000 - (5984529 / 250000) * u) := by dsimp only [C]; ring
        have hfac : 66 ≤ 1045421 / 10000 - (5984529 / 250000 : ℝ) * u := by linarith only [hu_ub]
        have hprod : 33 ≤ u * (1045421 / 10000 - (5984529 / 250000 : ℝ) * u) := by nlinarith only [hcase, hfac]
        have hBC : u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) +
            (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤ C := by linarith only [hdiff, hprod]
        exact le_trans (le_trans htr_ub htr_quad) hBC
      have hCtr : C * tr ≤ C ^ 2 := by simpa [sq] using mul_le_mul_of_nonneg_left htr_small hCpos
      exact le_trans hCtr (le_add_of_nonneg_right (sq_nonneg det))

private lemma p_spec_bound_past_pi (n τ : ℝ) (hn : 0 < n)
    (hθ0 : Real.pi ≤ n * τ) (hθ1 : n * τ ≤ Real.pi + 1 / 200) :
    hcwSpecNorm n τ ≤ (1093 / 100 : ℝ) / n := by
  set θ := n * τ
  set v := θ - Real.pi
  have hv0 : 0 ≤ v := by linarith
  have hv1 : v ≤ 1 / 200 := by linarith
  have hsin_eq : Real.sin θ = -Real.sin v := by
    have : θ = v + Real.pi := by dsimp only [v]; ring
    rw [this, Real.sin_add_pi]
  have hcos_eq : Real.cos θ = -Real.cos v := by
    have : θ = v + Real.pi := by dsimp only [v]; ring
    rw [this, Real.cos_add_pi]
  have hsin_nn : 0 ≤ Real.sin v := Real.sin_nonneg_of_nonneg_of_le_pi hv0 (by linarith [Real.pi_gt_three])
  have hsin_le : Real.sin v ≤ v := Real.sin_le hv0
  have hcos_ge : 1 - v ^ 2 / 2 ≤ Real.cos v := by linarith [p_one_sub_cos_le v]
  have hcos_le : Real.cos v ≤ 1 := Real.cos_le_one v
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  set det := a * d + b ^ 2
  have ha_eq : a = -Real.sin v := hsin_eq
  have ha_sq : a ^ 2 ≤ (1 / 200 : ℝ) ^ 2 := by
    have h1 : a ^ 2 = Real.sin v ^ 2 := by rw [ha_eq]; ring
    rw [h1]; exact pow_le_pow_left₀ hsin_nn (le_trans hsin_le hv1) 2
  have hb_eq : b = 2 * (1 + Real.cos v) := by
    change 2 * (1 - Real.cos θ) = 2 * (1 + Real.cos v); rw [hcos_eq]; ring
  have hb_le : b ≤ 4 := by linarith
  have hb_ge : 3999 / 1000 ≤ b := by nlinarith [sq_nonneg v]
  have hd_eq : d = -4 * Real.sin v - 3 * Real.pi - 3 * v := by
    change 4 * a - 3 * θ = -4 * Real.sin v - 3 * Real.pi - 3 * v
    rw [ha_eq]; dsimp only [v]; ring
  have hd_abs : -d ≤ 946 / 100 := by
    have hpi := Real.pi_lt_d4
    linarith [hd_eq, hsin_le, hv1]
  have hd_neg : d ≤ 0 := by linarith [hd_eq, hsin_nn, Real.pi_pos, hv0]
  have hd_sq : d ^ 2 ≤ (946 / 100 : ℝ) ^ 2 := by
    have : d ^ 2 = (-d) ^ 2 := by ring
    rw [this]; exact pow_le_pow_left₀ (by linarith) hd_abs 2
  have htr_le : tr ≤ 1215 / 10 := by
    have hb_sq : b ^ 2 ≤ 16 := le_trans (pow_le_pow_left₀ (by linarith) hb_le 2) (by norm_num)
    dsimp only [tr]; linarith
  have hdet_ge : 1599 / 100 ≤ det := by
    have had : 0 ≤ a * d := by
      have : a * d = Real.sin v * (-d) := by rw [ha_eq]; ring
      rw [this]; exact mul_nonneg hsin_nn (by linarith)
    have hb2 : (3999 / 1000 : ℝ) ^ 2 ≤ b ^ 2 := pow_le_pow_left₀ (by norm_num) hb_ge 2
    dsimp only [det]; linarith
  have hdet_sq : (1599 / 100 : ℝ) ^ 2 ≤ det ^ 2 := pow_le_pow_left₀ (by norm_num) hdet_ge 2
  unfold hcwSpecNorm
  apply div_le_div_of_nonneg_right _ hn.le
  rw [Real.sqrt_le_left (by norm_num : (0 : ℝ) ≤ 1093 / 100)]
  set C : ℝ := (1093 / 100 : ℝ) ^ 2
  apply p_spec_cap_from_tr_det tr det C (by dsimp only [C]; linarith)
  dsimp only [C]; nlinarith

private lemma p_target3_part4_leo :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (r_deb : ℝ → Vec3) (tr : RelTraj (5739 / 2)),
      p.n = 109640 / 100000000 → p.δ_pert = 192 / 10000000 →
      K.lamMax = 1 → SatisfiesPerturbedHCW p (5739 / 2) tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 (5739 / 2)) →
      kozDist K (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ≤ 45 →
      InKOZSafe K 1000 (tr.r (5739 / 2)) (r_deb (5739 / 2)) →
      72 / 1000 < hcwDualDvLB p K 1000 (5739 / 2)
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ∧
        72 / 1000 < ∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t ∧
        100747 / 1000000 - (∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t) <
          29 / 1000 := by
  intro p K r_deb tr hn_eq hδ_eq hKlam htr hcont hkoz hsafe
  let T : ℝ := 5739 / 2
  have hTpos : 0 < T := by norm_num [T]
  have hlb_le := (p_target3_part3_dv_lb p K 1000 T r_deb tr (by norm_num) hTpos htr hcont hsafe).1
  have hn_pos : 0 < p.n := p.hn
  have hpi_lb : 3.14159 < Real.pi := by linarith [Real.pi_gt_d6]
  have hpi_ub : Real.pi < 3.1416 := Real.pi_lt_d4
  have hnT_ge_pi : Real.pi ≤ p.n * T := by rw [hn_eq]; norm_num [T]; linarith
  have hnT_le_pi_ext : p.n * T ≤ Real.pi + 1 / 200 := by rw [hn_eq]; norm_num [T]; linarith
  have hS_ub : hcwSpecSup p.n T ≤ (1093 / 100 : ℝ) / p.n := by
    apply csSup_le
    · exact ⟨hcwSpecNorm p.n 0, ⟨0, ⟨le_rfl, hTpos.le⟩, rfl⟩⟩
    · rintro _ ⟨s, ⟨hs0, hsT⟩, rfl⟩
      have hθ0 : 0 ≤ p.n * s := mul_nonneg hn_pos.le hs0
      have hθT : p.n * s ≤ Real.pi + 1 / 200 :=
        le_trans (mul_le_mul_of_nonneg_left hsT hn_pos.le) hnT_le_pi_ext
      by_cases h1 : p.n * s ≤ Real.pi / 2
      · have h := p_spec_bound_first_half p.n s hn_pos hθ0 h1
        have hθ_ub : p.n * s ≤ 1.571 := by linarith
        have h2 : (3 / 2 : ℝ) * (p.n * s) + (4 / 5 : ℝ) * (p.n * s) ^ 2 ≤ 1093 / 100 := by nlinarith
        exact le_trans h (div_le_div_of_nonneg_right h2 hn_pos.le)
      · push Not at h1
        by_cases h2 : p.n * s ≤ Real.pi
        · exact (p_spec_bound_second_half p.n s hn_pos h1.le h2).2
        · push Not at h2
          exact p_spec_bound_past_pi p.n s hn_pos h2.le hθT
  set T_mid : ℝ := Real.pi / (2 * p.n)
  set T_pi : ℝ := Real.pi / p.n
  have hT_ge_Tpi : T_pi ≤ T := by rw [div_le_iff₀ hn_pos]; linarith
  have hTmid_nn : 0 ≤ T_mid := by positivity
  have hcont_s := p_hcwSpecNorm_continuous p.n
  have hsplit_all : ∫ s in (0 : ℝ)..T, hcwSpecNorm p.n s =
      ((∫ s in (0 : ℝ)..T_mid, hcwSpecNorm p.n s) + (∫ s in T_mid..T_pi, hcwSpecNorm p.n s)) +
      (∫ s in T_pi..T, hcwSpecNorm p.n s) := by
    have h1 := intervalIntegral.integral_add_adjacent_intervals
      (hcont_s.intervalIntegrable (μ := MeasureTheory.volume) 0 T_mid)
      (hcont_s.intervalIntegrable (μ := MeasureTheory.volume) T_mid T_pi)
    have h2 := intervalIntegral.integral_add_adjacent_intervals
      (hcont_s.intervalIntegrable (μ := MeasureTheory.volume) 0 T_pi)
      (hcont_s.intervalIntegrable (μ := MeasureTheory.volume) T_pi T)
    linarith
  have hint1 : ∫ s in (0 : ℝ)..T_mid, hcwSpecNorm p.n s ≤
      ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3) / p.n ^ 2 := by
    set g1 : ℝ → ℝ := fun s => ((3 / 2 : ℝ) * (p.n * s) + (4 / 5 : ℝ) * (p.n * s) ^ 2) / p.n
    have hg1_cont : Continuous g1 := by dsimp only [g1]; fun_prop
    have hle : ∫ s in (0 : ℝ)..T_mid, hcwSpecNorm p.n s ≤ ∫ s in (0 : ℝ)..T_mid, g1 s := by
      apply intervalIntegral.integral_mono_on hTmid_nn
        (hcont_s.intervalIntegrable 0 T_mid) (hg1_cont.intervalIntegrable 0 T_mid)
      intro s hs
      have hθ1 : p.n * s ≤ Real.pi / 2 := by
        have := mul_le_mul_of_nonneg_left hs.2 hn_pos.le
        have : p.n * T_mid = Real.pi / 2 := by dsimp only [T_mid]; field_simp [hn_pos.ne']
        linarith
      exact p_spec_bound_first_half p.n s hn_pos (mul_nonneg hn_pos.le hs.1) hθ1
    set G1 : ℝ → ℝ := fun s => ((3 / 4 : ℝ) * (p.n * s) ^ 2 + (4 / 15 : ℝ) * (p.n * s) ^ 3) / p.n ^ 2
    have hFTC : ∫ s in (0 : ℝ)..T_mid, g1 s = G1 T_mid - G1 0 := by
      apply intervalIntegral.integral_eq_sub_of_hasDerivAt
      · intro s _
        have hlin : HasDerivAt (fun x : ℝ => p.n * x) p.n s := by simpa using (hasDerivAt_id s).const_mul p.n
        have hd1 : HasDerivAt (fun x : ℝ => (p.n * x) ^ 2) (2 * (p.n * s) * p.n) s := by
          refine ((hasDerivAt_pow 2 (p.n * s)).comp s hlin).congr_deriv ?_; norm_num
        have hd2 : HasDerivAt (fun x : ℝ => (p.n * x) ^ 3) (3 * (p.n * s) ^ 2 * p.n) s := by
          refine ((hasDerivAt_pow 3 (p.n * s)).comp s hlin).congr_deriv ?_; norm_num
        refine (((hd1.const_mul (3 / 4 : ℝ)).add (hd2.const_mul (4 / 15 : ℝ))).div_const (p.n ^ 2)).congr_deriv ?_
        dsimp only [g1]; field_simp [hn_pos.ne']; ring
      · exact hg1_cont.intervalIntegrable _ _
    have hG1 : G1 T_mid - G1 0 = ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3) / p.n ^ 2 := by
      dsimp only [G1, T_mid]
      have : p.n * (Real.pi / (2 * p.n)) = Real.pi / 2 := by field_simp [hn_pos.ne']
      rw [this]; ring
    linarith
  have hint2 : ∫ s in T_mid..T_pi, hcwSpecNorm p.n s ≤
      (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) / p.n ^ 2 := by
    have hmid_le_pi : T_mid ≤ T_pi := by
      dsimp only [T_mid, T_pi]; rw [div_le_div_iff₀ (by positivity) hn_pos]; nlinarith [Real.pi_pos]
    set g2 : ℝ → ℝ := fun s => (11 - (22 / 5 : ℝ) * (Real.pi - p.n * s)) / p.n
    have hg2_cont : Continuous g2 := by dsimp only [g2]; fun_prop
    have hle : ∫ s in T_mid..T_pi, hcwSpecNorm p.n s ≤ ∫ s in T_mid..T_pi, g2 s := by
      apply intervalIntegral.integral_mono_on hmid_le_pi
        (hcont_s.intervalIntegrable T_mid T_pi) (hg2_cont.intervalIntegrable T_mid T_pi)
      intro s hs
      have hθ0 : Real.pi / 2 ≤ p.n * s := by
        have := mul_le_mul_of_nonneg_left hs.1 hn_pos.le
        have : p.n * T_mid = Real.pi / 2 := by dsimp only [T_mid]; field_simp [hn_pos.ne']
        linarith
      have hθ1 : p.n * s ≤ Real.pi := by
        have := mul_le_mul_of_nonneg_left hs.2 hn_pos.le
        have : p.n * T_pi = Real.pi := by dsimp only [T_pi]; field_simp [hn_pos.ne']
        linarith
      exact (p_spec_bound_second_half p.n s hn_pos hθ0 hθ1).1
    set G2 : ℝ → ℝ := fun s => (-11 * (Real.pi - p.n * s) + (11 / 5 : ℝ) * (Real.pi - p.n * s) ^ 2) / p.n ^ 2
    have hFTC : ∫ s in T_mid..T_pi, g2 s = G2 T_pi - G2 T_mid := by
      apply intervalIntegral.integral_eq_sub_of_hasDerivAt
      · intro s _
        have hu : HasDerivAt (fun x : ℝ => Real.pi - p.n * x) (-p.n) s := by
          simpa using ((hasDerivAt_id s).const_mul p.n).const_sub Real.pi
        have hd2 : HasDerivAt (fun x : ℝ => (11 / 5 : ℝ) * (Real.pi - p.n * x) ^ 2)
            ((11 / 5 : ℝ) * (2 * (Real.pi - p.n * s) * (-p.n))) s := by
          simpa using ((hasDerivAt_pow 2 (Real.pi - p.n * s)).comp s hu).const_mul (11 / 5 : ℝ)
        refine (((hu.const_mul (-11 : ℝ)).add hd2).div_const (p.n ^ 2)).congr_deriv ?_
        dsimp only [g2]; field_simp [hn_pos.ne']; ring
      · exact hg2_cont.intervalIntegrable _ _
    have hG2 : G2 T_pi - G2 T_mid = (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) / p.n ^ 2 := by
      dsimp only [G2, T_mid, T_pi]
      have h1 : p.n * (Real.pi / p.n) = Real.pi := by field_simp [hn_pos.ne']
      have h2 : p.n * (Real.pi / (2 * p.n)) = Real.pi / 2 := by field_simp [hn_pos.ne']
      rw [h1, h2]; ring
    linarith
  have hint3 : ∫ s in T_pi..T, hcwSpecNorm p.n s ≤ (6 / 100 : ℝ) / p.n ^ 2 := by
    have hle : ∫ s in T_pi..T, hcwSpecNorm p.n s ≤ ∫ _ in T_pi..T, (1093 / 100 : ℝ) / p.n := by
      apply intervalIntegral.integral_mono_on hT_ge_Tpi
        (hcont_s.intervalIntegrable _ _) intervalIntegrable_const
      intro s hs
      have hθ0 : Real.pi ≤ p.n * s := by
        have := mul_le_mul_of_nonneg_left hs.1 hn_pos.le
        have : p.n * T_pi = Real.pi := by dsimp only [T_pi]; field_simp [hn_pos.ne']
        linarith
      exact p_spec_bound_past_pi p.n s hn_pos hθ0
        (le_trans (mul_le_mul_of_nonneg_left hs.2 hn_pos.le) hnT_le_pi_ext)
    rw [intervalIntegral.integral_const, smul_eq_mul] at hle
    have hdiff_le : T - T_pi ≤ (1 / 200 : ℝ) / p.n := by
      dsimp only [T_pi]; rw [le_div_iff₀ hn_pos]
      have : (T - Real.pi / p.n) * p.n = p.n * T - Real.pi := by field_simp [hn_pos.ne']
      linarith
    have hprod : (T - T_pi) * ((1093 / 100 : ℝ) / p.n) ≤ ((1 / 200 : ℝ) / p.n) * ((1093 / 100 : ℝ) / p.n) :=
      mul_le_mul_of_nonneg_right hdiff_le (by positivity)
    have hnum : ((1 / 200 : ℝ) / p.n) * ((1093 / 100 : ℝ) / p.n) ≤ (6 / 100 : ℝ) / p.n ^ 2 := by
      have : ((1 / 200 : ℝ) / p.n) * ((1093 / 100 : ℝ) / p.n) = (1093 / 20000 : ℝ) / p.n ^ 2 := by
        field_simp [hn_pos.ne']; ring
      rw [this]; exact div_le_div_of_nonneg_right (by norm_num) (sq_nonneg _)
    linarith
  have hnum_int : (3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3 +
      (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) + 6 / 100 ≤ 1480 / 100 := by
    nlinarith [sq_nonneg (Real.pi / 2)]
  have hint_ub : ∫ s in (0 : ℝ)..T, hcwSpecNorm p.n s ≤ (1480 / 100 : ℝ) / p.n ^ 2 := by
    rw [hsplit_all]
    have hsum := add_le_add (add_le_add hint1 hint2) hint3
    have heq : ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3) / p.n ^ 2 +
        (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) / p.n ^ 2 + (6 / 100 : ℝ) / p.n ^ 2 =
        ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3 +
          (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) + 6 / 100) / p.n ^ 2 := by ring
    exact le_trans hsum (by rw [heq]; exact div_le_div_of_nonneg_right hnum_int (sq_nonneg _))
  have hdrift_ub : hcwPertDriftIntegral p.n p.δ_pert T ≤
      (192 / 10000000 : ℝ) * ((1480 / 100 : ℝ) / (109640 / 100000000 : ℝ) ^ 2) := by
    simp only [hcwPertDriftIntegral]; rw [hδ_eq, ← hn_eq]
    exact mul_le_mul_of_nonneg_left hint_ub (by norm_num)
  have hSpos := p_hcwSpecSup_pos p.n T hn_pos hTpos
  have hlb72 : (72 : ℝ) / 1000 < hcwDualDvLB p K 1000 T
      (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T) := by
    unfold hcwDualDvLB
    rw [hKlam, Real.sqrt_one, div_one, lt_div_iff₀ hSpos]
    have hS_ub' : hcwSpecSup p.n T ≤ (1093 / 100 : ℝ) / (109640 / 100000000 : ℝ) := by
      rw [← hn_eq]; exact hS_ub
    have hnum : (72 : ℝ) / 1000 * ((1093 / 100 : ℝ) / (109640 / 100000000 : ℝ)) <
        (1000 - 45) - (192 / 10000000 : ℝ) * ((1480 / 100 : ℝ) / (109640 / 100000000 : ℝ) ^ 2) := by
      norm_num
    nlinarith [hS_ub', hdrift_ub, hkoz]
  exact ⟨hlb72, by linarith [hlb_le, hlb72], by linarith [hlb_le, hlb72]⟩

-- ============================================================================
-- Section D: Directional & 2D Encounter B-Plane Dual HJB Bounds (target_4)
-- ============================================================================

private lemma p_hcw_phi_rv_transpose_dot (n τ : ℝ) (v w : Vec3) :
    vecDot v (hcwCoastPos n vecZero w τ) = vecDot (hcwPhiRvTranspose n τ v) w := by
  simp only [vecDot, hcwCoastPos, hcwPhiRvTranspose, vecZero,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons, mul_zero, zero_add, add_zero]
  ring

private lemma p_hcwDirSens_continuous (n : ℝ) (v_dir : Vec3) :
    Continuous (hcwDirSens n v_dir) := by
  unfold hcwDirSens vecNorm vecNormSq vecDot hcwPhiRvTranspose
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons]
  fun_prop

private lemma p_hcwDirSup_ge (n T τ : ℝ) (v_dir : Vec3) (hτ0 : 0 ≤ τ) (hτT : τ ≤ T) :
    hcwDirSens n v_dir τ ≤ hcwDirSup n v_dir T :=
  le_csSup (isCompact_Icc.image (p_hcwDirSens_continuous n v_dir)).bddAbove ⟨τ, ⟨hτ0, hτT⟩, rfl⟩

private lemma p_small_sin_ge (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) :
    (4 / 5 : ℝ) * x ≤ Real.sin x := by
  set f : ℝ → ℝ := fun t => Real.sin t - (4 / 5 : ℝ) * t
  have hderiv : ∀ t ∈ Set.Icc (0 : ℝ) (1 / 2), HasDerivAt f (Real.cos t - 4 / 5) t := fun t _ =>
    (Real.hasDerivAt_sin t).sub (by simpa using (hasDerivAt_id t).const_mul (4 / 5 : ℝ))
  have hmono : MonotoneOn f (Set.Icc (0 : ℝ) (1 / 2)) :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t ht => (hderiv t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hderiv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        have ht' := interior_subset ht
        rw [(hderiv t ht').deriv]
        have hc := p_one_sub_cos_le t
        have ht2 : t ^ 2 ≤ 1 / 4 := le_trans (pow_le_pow_left₀ ht'.1 ht'.2 2) (by norm_num)
        linarith)
  have h := hmono ⟨le_rfl, by norm_num⟩ ⟨hx0, hx1⟩ hx0
  dsimp only [f] at h; simp only [Real.sin_zero, mul_zero, sub_self] at h; linarith

private lemma p_small_one_sub_cos_ge (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) :
    (2 / 5 : ℝ) * x ^ 2 ≤ 1 - Real.cos x := by
  set f : ℝ → ℝ := fun t => 1 - Real.cos t - (2 / 5 : ℝ) * t ^ 2
  have hderiv : ∀ t ∈ Set.Icc (0 : ℝ) (1 / 2), HasDerivAt f (Real.sin t - (4 / 5 : ℝ) * t) t := by
    intro t _
    have hp : HasDerivAt (fun y : ℝ => (2 / 5 : ℝ) * y ^ 2) ((2 / 5 : ℝ) * (2 * t)) t := by
      simpa using (hasDerivAt_pow 2 t).const_mul (2 / 5 : ℝ)
    convert ((hasDerivAt_const t (1 : ℝ)).sub (Real.hasDerivAt_cos t)).sub hp using 1; ring
  have hmono : MonotoneOn f (Set.Icc (0 : ℝ) (1 / 2)) :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t ht => (hderiv t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hderiv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        have ht' := interior_subset ht
        rw [(hderiv t ht').deriv]
        linarith [p_small_sin_ge t ht'.1 ht'.2])
  have h := hmono ⟨le_rfl, by norm_num⟩ ⟨hx0, hx1⟩ hx0
  dsimp only [f] at h
  simp only [Real.cos_zero, sub_self, zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    mul_zero] at h
  linarith

private lemma p_hcwDirSup_pos (n T : ℝ) (v_dir : Vec3) (hn : 0 < n) (hT : 0 < T)
    (hv : v_dir ≠ vecZero) : 0 < hcwDirSup n v_dir T := by
  set τ := min T (1 / (2 * n))
  have hτ_pos : 0 < τ := lt_min hT (by positivity)
  have hτ_le_T : τ ≤ T := min_le_left _ _
  have hθ_pos : 0 < n * τ := mul_pos hn hτ_pos
  have hθ_le : n * τ ≤ 1 / 2 := by
    have h1 := min_le_right T (1 / (2 * n))
    have h2 := mul_le_mul_of_nonneg_left h1 hn.le
    have h3 : n * (1 / (2 * n)) = 1 / 2 := by field_simp [hn.ne']
    linarith
  set θ := n * τ
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  have ha_pos : 0 < a := Real.sin_pos_of_pos_of_lt_pi hθ_pos (by linarith [Real.pi_gt_three])
  have hdet_pos : 0 < a * d + b ^ 2 := by
    have htrig : a * d + b ^ 2 = 8 * (1 - Real.cos θ) - 3 * θ * Real.sin θ := by
      have hs := Real.sin_sq_add_cos_sq θ
      dsimp only [a, b, d]; nlinarith
    have hc := p_small_one_sub_cos_ge θ hθ_pos.le hθ_le
    have hsin_le := Real.sin_le hθ_pos.le
    have hθ2 : 0 < θ ^ 2 := pow_pos hθ_pos 2
    nlinarith [htrig, hc, hsin_le, hθ_pos]
  have hsens_pos : 0 < hcwDirSens n v_dir τ := by
    unfold hcwDirSens vecNorm
    apply Real.sqrt_pos.mpr
    have hnn := p_vecNormSq_nonneg (hcwPhiRvTranspose n τ v_dir)
    by_contra hle; push Not at hle
    have hsq0 : vecNormSq (hcwPhiRvTranspose n τ v_dir) = 0 := le_antisymm hle hnn
    simp only [vecNormSq, vecDot, hcwPhiRvTranspose,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.tail_cons] at hsq0
    have hc0 : (a * v_dir 0 - b * v_dir 1) / n = 0 := by nlinarith [sq_nonneg ((a * v_dir 0 - b * v_dir 1) / n), sq_nonneg ((b * v_dir 0 + d * v_dir 1) / n), sq_nonneg ((a * v_dir 2) / n)]
    have hc1 : (b * v_dir 0 + d * v_dir 1) / n = 0 := by nlinarith [sq_nonneg ((a * v_dir 0 - b * v_dir 1) / n), sq_nonneg ((b * v_dir 0 + d * v_dir 1) / n), sq_nonneg ((a * v_dir 2) / n)]
    have hc2 : (a * v_dir 2) / n = 0 := by nlinarith [sq_nonneg ((a * v_dir 0 - b * v_dir 1) / n), sq_nonneg ((b * v_dir 0 + d * v_dir 1) / n), sq_nonneg ((a * v_dir 2) / n)]
    have heq0 : a * v_dir 0 - b * v_dir 1 = 0 := (div_eq_zero_iff.mp hc0).resolve_right hn.ne'
    have heq1 : b * v_dir 0 + d * v_dir 1 = 0 := (div_eq_zero_iff.mp hc1).resolve_right hn.ne'
    have heq2 : a * v_dir 2 = 0 := (div_eq_zero_iff.mp hc2).resolve_right hn.ne'
    have hv2 : v_dir 2 = 0 := (mul_eq_zero.mp heq2).resolve_left ha_pos.ne'
    have hdet0 : (a * d + b ^ 2) * v_dir 0 = 0 := by linear_combination d * heq0 + b * heq1
    have hdet1 : (a * d + b ^ 2) * v_dir 1 = 0 := by linear_combination -b * heq0 + a * heq1
    have hv0 : v_dir 0 = 0 := (mul_eq_zero.mp hdet0).resolve_left hdet_pos.ne'
    have hv1 : v_dir 1 = 0 := (mul_eq_zero.mp hdet1).resolve_left hdet_pos.ne'
    apply hv; funext i; fin_cases i <;> simp [vecZero, hv0, hv1, hv2]
  exact lt_of_lt_of_le hsens_pos (p_hcwDirSup_ge n T τ v_dir hτ_pos.le hτ_le_T)

private lemma p_hcwBPlaneSpecNorm_continuous (n : ℝ) (e₁ e₂ : Vec3) :
    Continuous (hcwBPlaneSpecNorm n e₁ e₂) := by
  unfold hcwBPlaneSpecNorm vecNormSq vecDot hcwPhiRvTranspose
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons]
  fun_prop

private lemma p_hcwBPlaneSup_ge (n T τ : ℝ) (e₁ e₂ : Vec3) (hτ0 : 0 ≤ τ) (hτT : τ ≤ T) :
    hcwBPlaneSpecNorm n e₁ e₂ τ ≤ hcwBPlaneSup n e₁ e₂ T :=
  le_csSup (isCompact_Icc.image (p_hcwBPlaneSpecNorm_continuous n e₁ e₂)).bddAbove ⟨τ, ⟨hτ0, hτT⟩, rfl⟩

private lemma p_dir_le_bplane (n τ : ℝ) (e₁ e₂ : Vec3) :
    hcwDirSens n e₁ τ ≤ hcwBPlaneSpecNorm n e₁ e₂ τ := by
  unfold hcwDirSens hcwBPlaneSpecNorm vecNorm
  set q₁ := hcwPhiRvTranspose n τ e₁
  set q₂ := hcwPhiRvTranspose n τ e₂
  set g₁₁ := vecNormSq q₁
  set g₂₂ := vecNormSq q₂
  set g₁₂ := vecDot q₁ q₂
  apply Real.sqrt_le_sqrt
  have h1 : g₁₁ - g₂₂ ≤ Real.sqrt ((g₁₁ - g₂₂) ^ 2 + 4 * g₁₂ ^ 2) := by
    have ha : g₁₁ - g₂₂ ≤ |g₁₁ - g₂₂| := le_abs_self _
    have hb : |g₁₁ - g₂₂| = Real.sqrt ((g₁₁ - g₂₂) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    have hc : Real.sqrt ((g₁₁ - g₂₂) ^ 2) ≤ Real.sqrt ((g₁₁ - g₂₂) ^ 2 + 4 * g₁₂ ^ 2) :=
      Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity))
    linarith
  linarith

private lemma p_bplane_sens_bound (n τ : ℝ) (e₁ e₂ : Vec3) (c₁ c₂ : ℝ)
    (hc : c₁ ^ 2 + c₂ ^ 2 ≤ 1) (w : Vec3) :
    vecDot (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) (hcwCoastPos n vecZero w τ) ≤
      hcwBPlaneSpecNorm n e₁ e₂ τ * vecNorm w := by
  set q₁ := hcwPhiRvTranspose n τ e₁
  set q₂ := hcwPhiRvTranspose n τ e₂
  set g₁₁ := vecNormSq q₁
  set g₂₂ := vecNormSq q₂
  set g₁₂ := vecDot q₁ q₂
  set disc := (g₁₁ - g₂₂) ^ 2 + 4 * g₁₂ ^ 2
  set lam := ((g₁₁ + g₂₂) + Real.sqrt disc) / 2
  have hdisc_nn : 0 ≤ disc := by dsimp only [disc]; positivity
  have hlam_nn : 0 ≤ lam := by
    dsimp only [lam]
    linarith [p_vecNormSq_nonneg q₁, p_vecNormSq_nonneg q₂, Real.sqrt_nonneg disc]
  have hsqrt_sq : Real.sqrt disc ^ 2 = disc := Real.sq_sqrt hdisc_nn
  set p := lam - g₁₁
  set r := lam - g₂₂
  have hpr_eq : p * r - g₁₂ ^ 2 = 0 := by
    have h1 : p * r - g₁₂ ^ 2 = lam ^ 2 - (g₁₁ + g₂₂) * lam + (g₁₁ * g₂₂ - g₁₂ ^ 2) := by
      dsimp only [p, r]; ring
    rw [h1]; dsimp only [lam]; nlinarith [hsqrt_sq]
  have hpr_sum : 0 ≤ p + r := by
    have : p + r = Real.sqrt disc := by dsimp only [p, r, lam]; ring
    rw [this]; exact Real.sqrt_nonneg _
  have hp_nn : 0 ≤ p := by
    by_contra hp; push Not at hp
    have hr_pos : 0 < r := by linarith
    nlinarith [sq_nonneg g₁₂, hpr_eq]
  have hr_nn : 0 ≤ r := by
    by_contra hr; push Not at hr
    have hp_pos : 0 < p := by linarith
    nlinarith [sq_nonneg g₁₂, hpr_eq]
  have hquad : c₁ ^ 2 * g₁₁ + 2 * c₁ * c₂ * g₁₂ + c₂ ^ 2 * g₂₂ ≤ lam * (c₁ ^ 2 + c₂ ^ 2) := by
    have hdiff : lam * (c₁ ^ 2 + c₂ ^ 2) - (c₁ ^ 2 * g₁₁ + 2 * c₁ * c₂ * g₁₂ + c₂ ^ 2 * g₂₂) =
        p * c₁ ^ 2 - 2 * g₁₂ * c₁ * c₂ + r * c₂ ^ 2 := by dsimp only [p, r]; ring
    have hnn : 0 ≤ p * c₁ ^ 2 - 2 * g₁₂ * c₁ * c₂ + r * c₂ ^ 2 := by
      rcases eq_or_lt_of_le hp_nn with hp0 | hppos
      · have hg0 : g₁₂ = 0 := sq_eq_zero_iff.mp (by rw [← hp0, zero_mul] at hpr_eq; linarith)
        rw [← hp0, hg0]; nlinarith [mul_nonneg hr_nn (sq_nonneg c₂)]
      · have hmul : p * (p * c₁ ^ 2 - 2 * g₁₂ * c₁ * c₂ + r * c₂ ^ 2) =
            (p * c₁ - g₁₂ * c₂) ^ 2 + (p * r - g₁₂ ^ 2) * c₂ ^ 2 := by ring
        rw [hpr_eq, zero_mul, add_zero] at hmul
        exact nonneg_of_mul_nonneg_right (by rw [hmul]; exact sq_nonneg _) hppos
    linarith
  set q := vecAdd (vecScale c₁ q₁) (vecScale c₂ q₂)
  have hq_normSq : vecNormSq q = c₁ ^ 2 * g₁₁ + 2 * c₁ * c₂ * g₁₂ + c₂ ^ 2 * g₂₂ := by
    simp only [q, g₁₁, g₂₂, g₁₂, vecNormSq, vecDot, vecAdd, vecScale]; ring
  have hq_le : vecNorm q ≤ hcwBPlaneSpecNorm n e₁ e₂ τ := by
    unfold hcwBPlaneSpecNorm vecNorm
    apply Real.sqrt_le_sqrt
    rw [hq_normSq]
    exact le_trans hquad (mul_le_of_le_one_right hlam_nn hc)
  have hadj : vecDot (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) (hcwCoastPos n vecZero w τ) =
      vecDot q w := by
    have h1 := p_hcw_phi_rv_transpose_dot n τ e₁ w
    have h2 := p_hcw_phi_rv_transpose_dot n τ e₂ w
    have hlin1 : vecDot (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) (hcwCoastPos n vecZero w τ) =
        c₁ * vecDot e₁ (hcwCoastPos n vecZero w τ) + c₂ * vecDot e₂ (hcwCoastPos n vecZero w τ) := by
      simp only [vecDot, vecAdd, vecScale]; ring
    have hlin2 : vecDot q w = c₁ * vecDot q₁ w + c₂ * vecDot q₂ w := by
      simp only [q, vecDot, vecAdd, vecScale]; ring
    rw [hlin1, hlin2, h1, h2]
  rw [hadj]
  exact le_trans (p_vecDot_le q w) (mul_le_mul_of_nonneg_right hq_le (p_vecNorm_nonneg w))

private lemma p_bplane_le_spec (n τ : ℝ) (hn : 0 < n) (e₁ e₂ : Vec3)
    (he₁ : vecNorm e₁ = 1) (he₂ : vecNorm e₂ = 1) (horth : vecDot e₁ e₂ = 0) :
    hcwBPlaneSpecNorm n e₁ e₂ τ ≤ hcwSpecNorm n τ := by
  set q₁ := hcwPhiRvTranspose n τ e₁
  set q₂ := hcwPhiRvTranspose n τ e₂
  set g₁₁ := vecNormSq q₁
  set g₂₂ := vecNormSq q₂
  set g₁₂ := vecDot q₁ q₂
  set disc := (g₁₁ - g₂₂) ^ 2 + 4 * g₁₂ ^ 2
  set lam := ((g₁₁ + g₂₂) + Real.sqrt disc) / 2
  have hdisc_nn : 0 ≤ disc := by dsimp only [disc]; positivity
  have hlam_nn : 0 ≤ lam := by
    dsimp only [lam]
    linarith [p_vecNormSq_nonneg q₁, p_vecNormSq_nonneg q₂, Real.sqrt_nonneg disc]
  have hsqrt_sq : Real.sqrt disc ^ 2 = disc := Real.sq_sqrt hdisc_nn
  have he1_sq : vecNormSq e₁ = 1 := by rw [p_vecNormSq_eq, he₁]; norm_num
  have he2_sq : vecNormSq e₂ = 1 := by rw [p_vecNormSq_eq, he₂]; norm_num
  -- Helper: any unit combination c₁² + c₂² = 1 gives c₁² g₁₁ + 2 c₁ c₂ g₁₂ + c₂² g₂₂ ≤ hcwSpecNorm²
  have hcomb_bound : ∀ c₁ c₂ : ℝ, c₁ ^ 2 + c₂ ^ 2 = 1 →
      c₁ ^ 2 * g₁₁ + 2 * c₁ * c₂ * g₁₂ + c₂ ^ 2 * g₂₂ ≤ hcwSpecNorm n τ ^ 2 := by
    intro c₁ c₂ hc
    set v := vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)
    set w := vecAdd (vecScale c₁ q₁) (vecScale c₂ q₂)
    have hv_norm : vecNorm v = 1 := by
      unfold vecNorm
      have hv_sq : vecNormSq v = 1 := by
        have h : vecNormSq v = c₁ ^ 2 * vecNormSq e₁ + 2 * c₁ * c₂ * vecDot e₁ e₂ + c₂ ^ 2 * vecNormSq e₂ := by
          simp only [v, vecNormSq, vecDot, vecAdd, vecScale]; ring
        rw [h, he1_sq, he2_sq, horth]; linarith
      rw [hv_sq, Real.sqrt_one]
    have hw_sq : vecNormSq w = c₁ ^ 2 * g₁₁ + 2 * c₁ * c₂ * g₁₂ + c₂ ^ 2 * g₂₂ := by
      simp only [w, g₁₁, g₂₂, g₁₂, vecNormSq, vecDot, vecAdd, vecScale]; ring
    have hadj : vecDot v (hcwCoastPos n vecZero w τ) = vecNormSq w := by
      have h1 := p_hcw_phi_rv_transpose_dot n τ e₁ w
      have h2 := p_hcw_phi_rv_transpose_dot n τ e₂ w
      have hlin1 : vecDot v (hcwCoastPos n vecZero w τ) =
          c₁ * vecDot e₁ (hcwCoastPos n vecZero w τ) + c₂ * vecDot e₂ (hcwCoastPos n vecZero w τ) := by
        simp only [v, vecDot, vecAdd, vecScale]; ring
      have hlin2 : vecDot w w = c₁ * vecDot q₁ w + c₂ * vecDot q₂ w := by
        simp only [w, vecDot, vecAdd, vecScale]; ring
      rw [hlin1, h1, h2, ← hlin2]; rfl
    have hle1 : vecNormSq w ≤ hcwSpecNorm n τ * vecNorm w := by
      rw [← hadj]
      calc vecDot v (hcwCoastPos n vecZero w τ)
          ≤ vecNorm v * vecNorm (hcwCoastPos n vecZero w τ) := p_vecDot_le _ _
        _ = vecNorm (hcwCoastPos n vecZero w τ) := by rw [hv_norm, one_mul]
        _ ≤ hcwSpecNorm n τ * vecNorm w := p_hcw_sens_bound n τ hn w
    have hnorm_le : vecNorm w ≤ hcwSpecNorm n τ := by
      by_cases hw0 : vecNorm w = 0
      · rw [hw0]; exact p_hcwSpecNorm_nonneg n τ hn
      · have hw_pos : 0 < vecNorm w := lt_of_le_of_ne (p_vecNorm_nonneg w) (Ne.symm hw0)
        rw [p_vecNormSq_eq, sq] at hle1
        exact le_of_mul_le_mul_right (by linarith) hw_pos
    rw [← hw_sq, p_vecNormSq_eq]
    exact pow_le_pow_left₀ (p_vecNorm_nonneg w) hnorm_le 2
  -- Show lam ≤ hcwSpecNorm² by picking an eigenvector of the 2x2 Gram matrix
  have hlam_le : lam ≤ hcwSpecNorm n τ ^ 2 := by
    by_cases hg12 : g₁₂ = 0
    · have hdisc_eq : Real.sqrt disc = |g₁₁ - g₂₂| := by
        have : disc = (g₁₁ - g₂₂) ^ 2 := by dsimp only [disc]; rw [hg12]; ring
        rw [this, Real.sqrt_sq_eq_abs]
      by_cases hord : g₂₂ ≤ g₁₁
      · have hlam_eq : lam = g₁₁ := by
          dsimp only [lam]; rw [hdisc_eq, abs_of_nonneg (by linarith)]; ring
        rw [hlam_eq]
        have h := hcomb_bound 1 0 (by norm_num)
        linarith
      · push Not at hord
        have hlam_eq : lam = g₂₂ := by
          dsimp only [lam]; rw [hdisc_eq, abs_of_neg (by linarith)]; ring
        rw [hlam_eq]
        have h := hcomb_bound 0 1 (by norm_num)
        linarith
    · set a1 := lam - g₂₂
      set a2 := g₁₂
      set r := Real.sqrt (a1 ^ 2 + a2 ^ 2)
      have hr2_pos : 0 < a1 ^ 2 + a2 ^ 2 := by nlinarith [sq_nonneg a1, sq_pos_of_ne_zero hg12]
      have hr_pos : 0 < r := Real.sqrt_pos.mpr hr2_pos
      have hr_sq : r ^ 2 = a1 ^ 2 + a2 ^ 2 := Real.sq_sqrt hr2_pos.le
      have hchar : (lam - g₁₁) * a1 = a2 ^ 2 := by
        dsimp only [a1, a2, lam]; nlinarith [hsqrt_sq]
      have hc12 : (a1 / r) ^ 2 + (a2 / r) ^ 2 = 1 := by
        field_simp [hr_pos.ne']; linarith
      have hval : (a1 / r) ^ 2 * g₁₁ + 2 * (a1 / r) * (a2 / r) * g₁₂ + (a2 / r) ^ 2 * g₂₂ = lam := by
        field_simp [hr_pos.ne']
        have hkey : lam * (a1 ^ 2 + a2 ^ 2) - (a1 ^ 2 * g₁₁ + 2 * a1 * a2 * g₁₂ + a2 ^ 2 * g₂₂) =
            a1 * ((lam - g₁₁) * a1 - a2 ^ 2) := by dsimp only [a1, a2]; ring
        have h0 : a1 * ((lam - g₁₁) * a1 - a2 ^ 2) = 0 := by rw [hchar]; ring
        nlinarith [hr_sq, hkey, h0]
      have h := hcomb_bound (a1 / r) (a2 / r) hc12
      linarith
  have hgoal : hcwBPlaneSpecNorm n e₁ e₂ τ = Real.sqrt lam := rfl
  rw [hgoal]
  exact (Real.sqrt_le_left (p_hcwSpecNorm_nonneg n τ hn)).mpr hlam_le

private lemma p_bPlaneNorm_triangle (e₁ e₂ a b c : Vec3) :
    bPlaneNorm e₁ e₂ (vecSub a c) ≤ bPlaneNorm e₁ e₂ (vecSub b c) + bPlaneNorm e₁ e₂ (vecSub a b) := by
  unfold bPlaneNorm
  set x1 := vecDot e₁ (vecSub b c)
  set y1 := vecDot e₂ (vecSub b c)
  set x2 := vecDot e₁ (vecSub a b)
  set y2 := vecDot e₂ (vecSub a b)
  have hx : vecDot e₁ (vecSub a c) = x1 + x2 := by
    simp only [x1, x2, vecDot, vecSub]; ring
  have hy : vecDot e₂ (vecSub a c) = y1 + y2 := by
    simp only [y1, y2, vecDot, vecSub]; ring
  rw [hx, hy]
  have hcs : x1 * x2 + y1 * y2 ≤ Real.sqrt (x1 ^ 2 + y1 ^ 2) * Real.sqrt (x2 ^ 2 + y2 ^ 2) := by
    have hsq : (x1 * x2 + y1 * y2) ^ 2 ≤ (x1 ^ 2 + y1 ^ 2) * (x2 ^ 2 + y2 ^ 2) := by
      nlinarith [sq_nonneg (x1 * y2 - y1 * x2)]
    have h := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (by positivity)] at h
    exact le_trans (le_abs_self _) h
  have hnn : 0 ≤ Real.sqrt (x1 ^ 2 + y1 ^ 2) + Real.sqrt (x2 ^ 2 + y2 ^ 2) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  rw [Real.sqrt_le_left hnn]
  have hs1 : Real.sqrt (x1 ^ 2 + y1 ^ 2) ^ 2 = x1 ^ 2 + y1 ^ 2 := Real.sq_sqrt (by positivity)
  have hs2 : Real.sqrt (x2 ^ 2 + y2 ^ 2) ^ 2 = x2 ^ 2 + y2 ^ 2 := Real.sq_sqrt (by positivity)
  nlinarith [hcs, hs1, hs2]

private lemma p_target4_part1_dir :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (v_dir : Vec3) (a_ref : ℝ),
      0 < T → v_dir ≠ vecZero →
      IsDualHJBCertificate p K R_KOZ T r_deb (explicitDirDualHJB p T v_dir a_ref) ∧
      ∀ tr : RelTraj T,
        SatisfiesPerturbedHCW p T tr →
        ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
        (vecDot v_dir (vecSub (tr.r T) (hcwCoastPos p.n (tr.r 0) (tr.v 0) T)) -
          hcwDirDriftIntegral p.n v_dir p.δ_pert T) / hcwDirSup p.n v_dir T ≤
          ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t := by
  intro p K R_KOZ T r_deb v_dir a_ref hT hv
  have hsup_pos := p_hcwDirSup_pos p.n T v_dir p.hn hT hv
  have hcert_gen : ∀ (R' a' : ℝ),
      IsDualHJBCertificate p K R' T r_deb (explicitDirDualHJB p T v_dir a') := by
    intro R' a'
    apply p_exp_hjb_from_phase p K R' T r_deb (dirDualHJBPhase p T v_dir) a'
    intro tr htr t ht
    have hmpos : 0 < tr.m t := (htr t ht).1
    have hΦ0 := p_hcw_adj_deriv p T T tr htr t ht 0
    have hΦ1 := p_hcw_adj_deriv p T T tr htr t ht 1
    have hΦ2 := p_hcw_adj_deriv p T T tr htr t ht 2
    have hvec : HasDerivAt (fun s => vecDot v_dir (hcwCoastPos p.n (tr.r s) (tr.v s) (T - s)))
        (vecDot v_dir (hcwCoastPos p.n vecZero
          (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t))) t := by
      convert ((hΦ0.const_mul (v_dir 0)).add (hΦ1.const_mul (v_dir 1))).add (hΦ2.const_mul (v_dir 2)) using 1
      · funext s; simp [vecDot]
      · simp [vecDot]
    have hdrift := p_drift_integral_deriv (hcwDirSens p.n v_dir)
      (p_hcwDirSens_continuous p.n v_dir) p.δ_pert T t
    refine ⟨_, (hvec.add hdrift).div_const (p.v_e * hcwDirSup p.n v_dir T), ?_⟩
    have hTt : 0 ≤ T - t := by linarith [ht.2]
    have hTt_le : T - t ≤ T := by linarith [ht.1]
    have hdot_le : vecDot v_dir (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) ≤
        hcwDirSens p.n v_dir (T - t) *
          vecNorm (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) := by
      rw [p_hcw_phi_rv_transpose_dot]
      exact p_vecDot_le _ _
    have hw_norm : vecNorm (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) ≤
        vecNorm (tr.u t) / tr.m t + p.δ_pert := by
      have h1 := p_vecNorm_add_le (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)
      have h2 : vecNorm (vecScale (1 / tr.m t) (tr.u t)) = vecNorm (tr.u t) / tr.m t := by
        rw [p_vecNorm_scale, abs_of_pos (one_div_pos.mpr hmpos)]; ring
      linarith [h1, h2, (htr t ht).2.2.2.2.2]
    have hsens_nn : 0 ≤ hcwDirSens p.n v_dir (T - t) := p_vecNorm_nonneg _
    have hnum_le : vecDot v_dir (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
        -p.δ_pert * hcwDirSens p.n v_dir (T - t) ≤
        hcwDirSens p.n v_dir (T - t) * (vecNorm (tr.u t) / tr.m t) := by
      have hmul := mul_le_mul_of_nonneg_left hw_norm hsens_nn; linarith
    have hmono := p_hcwDirSup_ge p.n T (T - t) v_dir hTt hTt_le
    have hU : 0 ≤ vecNorm (tr.u t) / tr.m t := div_nonneg (p_vecNorm_nonneg _) hmpos.le
    have hstep : hcwDirSens p.n v_dir (T - t) * (vecNorm (tr.u t) / tr.m t) ≤
        hcwDirSup p.n v_dir T * (vecNorm (tr.u t) / tr.m t) :=
      mul_le_mul_of_nonneg_right hmono hU
    have hden_pos : 0 < p.v_e * hcwDirSup p.n v_dir T := mul_pos p.hve hsup_pos
    calc (vecDot v_dir (hcwCoastPos p.n vecZero
            (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
            -p.δ_pert * hcwDirSens p.n v_dir (T - t)) / (p.v_e * hcwDirSup p.n v_dir T)
        ≤ (hcwDirSup p.n v_dir T * (vecNorm (tr.u t) / tr.m t)) / (p.v_e * hcwDirSup p.n v_dir T) :=
          div_le_div_of_nonneg_right (le_trans hnum_le hstep) hden_pos.le
      _ = vecNorm (tr.u t) / (p.v_e * tr.m t) := by field_simp [p.hve.ne', hmpos.ne', hsup_pos.ne']
  refine ⟨hcert_gen R_KOZ a_ref, fun tr htr hcont => ?_⟩
  have hdv := p_dv_from_phase_cert p K T r_deb tr (dirDualHJBPhase p T v_dir) hT htr hcont
    (hcert_gen 0 (dirDualHJBPhase p T v_dir T (tr.r T) (tr.v T)))
  have hphase_eq : p.v_e * (dirDualHJBPhase p T v_dir T (tr.r T) (tr.v T) -
      dirDualHJBPhase p T v_dir 0 (tr.r 0) (tr.v 0)) =
      (vecDot v_dir (vecSub (tr.r T) (hcwCoastPos p.n (tr.r 0) (tr.v 0) T)) -
        hcwDirDriftIntegral p.n v_dir p.δ_pert T) / hcwDirSup p.n v_dir T := by
    simp only [dirDualHJBPhase, sub_self, sub_zero, (p_hcwCoast_zero p.n _ _).1,
      hcwDirDriftIntegral, intervalIntegral.integral_same, mul_zero, add_zero, p_vecDot_sub_left]
    field_simp [p.hve.ne', hsup_pos.ne']
    ring
  rw [hphase_eq] at hdv; exact hdv

private lemma p_target4_part2_bplane :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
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
          tr.m 0 - tr.m T := by
  intro p K R_KOZ T r_deb e₁ e₂ hT he₁ _he₂ _horth
  have he1_ne : e₁ ≠ vecZero := by
    intro h; rw [h, p_vecNorm_zero] at he₁; norm_num at he₁
  have hsup_pos : 0 < hcwBPlaneSup p.n e₁ e₂ T := by
    have hdir_pos := p_hcwDirSup_pos p.n T e₁ p.hn hT he1_ne
    have hle : hcwDirSup p.n e₁ T ≤ hcwBPlaneSup p.n e₁ e₂ T := by
      apply csSup_le
      · exact ⟨hcwDirSens p.n e₁ 0, ⟨0, ⟨le_rfl, hT.le⟩, rfl⟩⟩
      · rintro _ ⟨s, hs, rfl⟩
        exact le_trans (p_dir_le_bplane p.n s e₁ e₂) (p_hcwBPlaneSup_ge p.n T s e₁ e₂ hs.1 hs.2)
    exact lt_of_lt_of_le hdir_pos hle
  have hcert_gen : ∀ (R' c₁ c₂ a' : ℝ), c₁ ^ 2 + c₂ ^ 2 ≤ 1 →
      IsDualHJBCertificate p K R' T r_deb (explicitBPlaneDualHJB p T e₁ e₂ c₁ c₂ a') := by
    intro R' c₁ c₂ a' hc
    set lam := vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)
    apply p_exp_hjb_from_phase p K R' T r_deb (bPlaneDualHJBPhase p T e₁ e₂ c₁ c₂) a'
    intro tr htr t ht
    have hmpos : 0 < tr.m t := (htr t ht).1
    have hΦ0 := p_hcw_adj_deriv p T T tr htr t ht 0
    have hΦ1 := p_hcw_adj_deriv p T T tr htr t ht 1
    have hΦ2 := p_hcw_adj_deriv p T T tr htr t ht 2
    have hvec : HasDerivAt (fun s => vecDot lam (hcwCoastPos p.n (tr.r s) (tr.v s) (T - s)))
        (vecDot lam (hcwCoastPos p.n vecZero
          (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t))) t := by
      convert ((hΦ0.const_mul (lam 0)).add (hΦ1.const_mul (lam 1))).add (hΦ2.const_mul (lam 2)) using 1
      · funext s; simp [vecDot]
      · simp [vecDot]
    have hdrift := p_drift_integral_deriv (hcwBPlaneSpecNorm p.n e₁ e₂)
      (p_hcwBPlaneSpecNorm_continuous p.n e₁ e₂) p.δ_pert T t
    refine ⟨_, (hvec.add hdrift).div_const (p.v_e * hcwBPlaneSup p.n e₁ e₂ T), ?_⟩
    have hTt : 0 ≤ T - t := by linarith [ht.2]
    have hTt_le : T - t ≤ T := by linarith [ht.1]
    have hdot_le := p_bplane_sens_bound p.n (T - t) e₁ e₂ c₁ c₂ hc
      (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t))
    have hw_norm : vecNorm (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) ≤
        vecNorm (tr.u t) / tr.m t + p.δ_pert := by
      have h1 := p_vecNorm_add_le (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)
      have h2 : vecNorm (vecScale (1 / tr.m t) (tr.u t)) = vecNorm (tr.u t) / tr.m t := by
        rw [p_vecNorm_scale, abs_of_pos (one_div_pos.mpr hmpos)]; ring
      linarith [h1, h2, (htr t ht).2.2.2.2.2]
    have hsens_nn : 0 ≤ hcwBPlaneSpecNorm p.n e₁ e₂ (T - t) := Real.sqrt_nonneg _
    have hnum_le : vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
        -p.δ_pert * hcwBPlaneSpecNorm p.n e₁ e₂ (T - t) ≤
        hcwBPlaneSpecNorm p.n e₁ e₂ (T - t) * (vecNorm (tr.u t) / tr.m t) := by
      have hmul := mul_le_mul_of_nonneg_left hw_norm hsens_nn; linarith
    have hmono := p_hcwBPlaneSup_ge p.n T (T - t) e₁ e₂ hTt hTt_le
    have hU : 0 ≤ vecNorm (tr.u t) / tr.m t := div_nonneg (p_vecNorm_nonneg _) hmpos.le
    have hstep : hcwBPlaneSpecNorm p.n e₁ e₂ (T - t) * (vecNorm (tr.u t) / tr.m t) ≤
        hcwBPlaneSup p.n e₁ e₂ T * (vecNorm (tr.u t) / tr.m t) :=
      mul_le_mul_of_nonneg_right hmono hU
    have hden_pos : 0 < p.v_e * hcwBPlaneSup p.n e₁ e₂ T := mul_pos p.hve hsup_pos
    calc (vecDot lam (hcwCoastPos p.n vecZero
            (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
            -p.δ_pert * hcwBPlaneSpecNorm p.n e₁ e₂ (T - t)) / (p.v_e * hcwBPlaneSup p.n e₁ e₂ T)
        ≤ (hcwBPlaneSup p.n e₁ e₂ T * (vecNorm (tr.u t) / tr.m t)) /
            (p.v_e * hcwBPlaneSup p.n e₁ e₂ T) :=
          div_le_div_of_nonneg_right (le_trans hnum_le hstep) hden_pos.le
      _ = vecNorm (tr.u t) / (p.v_e * tr.m t) := by field_simp [p.hve.ne', hmpos.ne', hsup_pos.ne']
  refine ⟨fun c₁ c₂ a_ref hc => hcert_gen R_KOZ c₁ c₂ a_ref hc, fun R_B tr _hRB htr hcont hclear => ?_⟩
  set r_coast_T := hcwCoastPos p.n (tr.r 0) (tr.v 0) T
  set diff := vecSub (tr.r T) r_coast_T
  set b := bPlaneNorm e₁ e₂ diff
  set c₁ : ℝ := if b = 0 then 0 else vecDot e₁ diff / b
  set c₂ : ℝ := if b = 0 then 0 else vecDot e₂ diff / b
  have hc_le : c₁ ^ 2 + c₂ ^ 2 ≤ 1 := by
    by_cases hz : b = 0
    · simp [c₁, c₂, hz]
    · have hb_sq : b ^ 2 = vecDot e₁ diff ^ 2 + vecDot e₂ diff ^ 2 :=
        Real.sq_sqrt (by positivity)
      simp only [c₁, c₂, hz, ↓reduceIte]
      have heq : (vecDot e₁ diff / b) ^ 2 + (vecDot e₂ diff / b) ^ 2 = 1 := by
        field_simp [hz]; linarith
      rw [heq]
  have hdot_b : vecDot (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) diff = b := by
    have hlin : vecDot (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) diff =
        c₁ * vecDot e₁ diff + c₂ * vecDot e₂ diff := by simp only [vecDot, vecAdd, vecScale]; ring
    rw [hlin]
    by_cases hz : b = 0
    · simp [c₁, c₂, hz]
    · have hb_sq : b ^ 2 = vecDot e₁ diff ^ 2 + vecDot e₂ diff ^ 2 :=
        Real.sq_sqrt (by positivity)
      simp only [c₁, c₂, hz, ↓reduceIte]
      field_simp [hz]; linarith
  have hdv := p_dv_from_phase_cert p K T r_deb tr (bPlaneDualHJBPhase p T e₁ e₂ c₁ c₂) hT htr hcont
    (hcert_gen 0 c₁ c₂ (bPlaneDualHJBPhase p T e₁ e₂ c₁ c₂ T (tr.r T) (tr.v T)) hc_le)
  have hphase_eq : p.v_e * (bPlaneDualHJBPhase p T e₁ e₂ c₁ c₂ T (tr.r T) (tr.v T) -
      bPlaneDualHJBPhase p T e₁ e₂ c₁ c₂ 0 (tr.r 0) (tr.v 0)) =
      (b - hcwBPlaneDriftIntegral p.n e₁ e₂ p.δ_pert T) / hcwBPlaneSup p.n e₁ e₂ T := by
    have hsub := p_vecDot_sub_left (vecAdd (vecScale c₁ e₁) (vecScale c₂ e₂)) (tr.r T) r_coast_T
    simp only [bPlaneDualHJBPhase, sub_self, sub_zero, (p_hcwCoast_zero p.n _ _).1,
      hcwBPlaneDriftIntegral, intervalIntegral.integral_same, mul_zero, add_zero]
    field_simp [p.hve.ne', hsup_pos.ne']
    linarith [hdot_b, hsub]
  rw [hphase_eq] at hdv
  have htri := p_bPlaneNorm_triangle e₁ e₂ (tr.r T) r_coast_T (r_deb T)
  have hb_ge : R_B - bPlaneNorm e₁ e₂ (vecSub r_coast_T (r_deb T)) ≤ b := by linarith
  have hlb_le : hcwBPlaneDualDvLB p e₁ e₂ R_B T r_coast_T (r_deb T) ≤
      ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t := by
    refine le_trans ?_ hdv
    unfold hcwBPlaneDualDvLB
    gcongr
  exact ⟨hlb_le, p_mass_lb_from_dv_lb p T tr _ hT.le htr hcont hlb_le⟩

private lemma p_target4_part3_dominance :
    ∀ (n T δ : ℝ) (e₁ e₂ : Vec3),
      0 < n → 0 < T → 0 ≤ δ →
      vecNorm e₁ = 1 → vecNorm e₂ = 1 → vecDot e₁ e₂ = 0 →
      (∀ τ : ℝ, hcwDirSens n e₁ τ ≤ hcwBPlaneSpecNorm n e₁ e₂ τ ∧
        hcwBPlaneSpecNorm n e₁ e₂ τ ≤ hcwSpecNorm n τ) ∧
      hcwBPlaneSup n e₁ e₂ T ≤ hcwSpecSup n T ∧
      hcwBPlaneDriftIntegral n e₁ e₂ δ T ≤ hcwPertDriftIntegral n δ T := by
  intro n T δ e₁ e₂ hn hT hδ he₁ he₂ horth
  have hpt : ∀ τ : ℝ, hcwDirSens n e₁ τ ≤ hcwBPlaneSpecNorm n e₁ e₂ τ ∧
      hcwBPlaneSpecNorm n e₁ e₂ τ ≤ hcwSpecNorm n τ :=
    fun τ => ⟨p_dir_le_bplane n τ e₁ e₂, p_bplane_le_spec n τ hn e₁ e₂ he₁ he₂ horth⟩
  refine ⟨hpt, ?_, ?_⟩
  · apply csSup_le
    · exact ⟨hcwBPlaneSpecNorm n e₁ e₂ 0, ⟨0, ⟨le_rfl, hT.le⟩, rfl⟩⟩
    · rintro _ ⟨s, hs, rfl⟩
      exact le_trans (hpt s).2 (p_hcwSpecSup_ge n T s hs.1 hs.2)
  · unfold hcwBPlaneDriftIntegral hcwPertDriftIntegral
    apply mul_le_mul_of_nonneg_left _ hδ
    exact intervalIntegral.integral_mono_on hT.le
      ((p_hcwBPlaneSpecNorm_continuous n e₁ e₂).intervalIntegrable _ _)
      ((p_hcwSpecNorm_continuous n).intervalIntegrable _ _)
      (fun s _ => (hpt s).2)

-- ============================================================================
-- Public Certified Theorems (target_1 .. target_4)
-- ============================================================================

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
      tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e) :=
  ⟨p_target1_part1, p_target1_part2⟩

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
      ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit)) :=
  ⟨p_target2_part1_ipert_tube, p_target2_part2_drift_safe, p_target2_part3_witness⟩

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
          29 / 1000) :=
  ⟨p_target3_part1_abstract_hjb, p_target3_part2_explicit_hjb,
   p_target3_part3_dv_lb, p_target3_part4_leo⟩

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
      hcwBPlaneDriftIntegral n e₁ e₂ δ T ≤ hcwPertDriftIntegral n δ T) :=
  ⟨p_target4_part1_dir, p_target4_part2_bplane, p_target4_part3_dominance⟩

end Bounty

end
