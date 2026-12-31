module

public import Mathlib

/-!
# Perturbed LEO/GEO Post-Commit Passive Drift-Safety, Lossless Convexification, Exact Spectral-Norm Dual HJB Lower Bounds, and Anisotropic Cost-Sublevel Trapping

Complete Lean 4 + Mathlib formalization of five substantive theorems and two summary corollaries
(`Bounty.target_1` through `Bounty.target_7`) certifying collision-avoidance maneuver (CAM)
flight safety and certified fuel lower bounds under linearized Hill-Clohessy-Wiltshire (HCW)
relative dynamics with an explicit bounded L-infinity perturbation term enclosing differential J2
(at `r_max = 1100 m`), radial two-body remainder, solar radiation pressure (SRP), and 550 km
atmospheric drag accelerations, variable-mass Tsiolkovsky propulsion, and non-convex Keep-Out
Ellipsoid (KOZ) constraints.

All internal auxiliary lemmas are marked `private`. Only the shared statement primitives
and `Bounty.target_1` .. `Bounty.target_7` are public, matching `Challenge.lean`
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
-- 2. LEO/GEO Perturbed Clohessy–Wiltshire (HCW) + Tsiolkovsky Dynamics
-- ============================================================================

/-- Physical parameters for LEO/GEO perturbed relative motion and finite-thrust propulsion. -/
structure OrbitalParams where
  /-- Orbital mean motion `n = √(μ / a³) > 0` (rad/s). -/
  n : ℝ
  /-- Effective exhaust velocity `v_e = I_sp * g_0 > 0` (m/s). -/
  v_e : ℝ
  /-- Maximum available thrust `T_max > 0` (N). -/
  T_max : ℝ
  /-- Uniform bound `δ_pert ≥ 0` on differential J2 + 2-body + SRP + drag perturbation acceleration (m/s²). -/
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

/-- Controlled relative trajectory on `[0, T]` with variable mass and J2/SRP perturbation. -/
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
-- 3. Passive Drift-Safety & Perturbation Tube Primitives (target_2)
-- ============================================================================

/-- Closed-form Grönwall position-deviation tube under HCW + bounded J2/SRP perturbation `δ`:
    `‖r_coast(t_f + τ) - r_HCW(τ)‖ ≤ (δ / (2 n²)) (exp(2 n τ) - 1)`. -/
noncomputable def hcwPertTube (n δ τ : ℝ) : ℝ :=
  (δ / (2 * n ^ 2)) * (Real.exp (2 * n * τ) - 1)

/-- `coast` is a valid zero-thrust coasting trajectory branching from `tr` at thruster failure
    instant `t_f ∈ [0, T]`. -/
def IsCoastingFrom (p : OrbitalParams) (T t_f : ℝ) (tr coast : RelTraj T) : Prop :=
  SatisfiesPerturbedHCW p T coast ∧
  coast.r t_f = tr.r t_f ∧
  coast.v t_f = tr.v t_f ∧
  coast.m t_f = tr.m t_f ∧
  ∀ t ∈ Set.Icc t_f T, coast.u t = vecZero

/-- Nominal unperturbed HCW coast clears the perturbation-inflated Keep-Out Ellipsoid
    over `[t_f, T]` when branching from `(r_f, v_f)` at `t_f`. -/
def SatisfiesDriftBarrier (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (t_f : ℝ) (r_f v_f : Vec3) : Prop :=
  ∀ t ∈ Set.Icc t_f T,
    R_KOZ + Real.sqrt K.lamMax * hcwPertTube p.n p.δ_pert (t - t_f) ≤
      kozDist K (hcwCoastPos p.n r_f v_f (t - t_f)) (r_deb t)

-- ============================================================================
-- 4. Lossless Convexification & Dual HJB Certificate Primitives (target_3)
-- ============================================================================

/-- Control-dependent part of the relaxed Pontryagin Hamiltonian for non-convex thrust
    ring `T_min ≤ ‖u‖ ≤ T_max` relaxed to the second-order cone `‖u‖ ≤ Γ`, `T_min ≤ Γ ≤ T_max`. -/
noncomputable def relaxedControlHamiltonian (p_v : Vec3) (p_m m v_e : ℝ) (u : Vec3) (Γ : ℝ) : ℝ :=
  vecDot p_v (vecScale (1 / m) u) - p_m * (Γ / v_e)

/-- Lawden / Pontryagin fuel-optimal switching function `S = ‖p_v‖ / m - p_m / v_e`. -/
noncomputable def switchingFunction (p_v : Vec3) (p_m m v_e : ℝ) : ℝ :=
  vecNorm p_v / m - p_m / v_e

/-- Pointwise maximality of `(u*, Γ*)` for the relaxed convex thrust cone `‖u‖ ≤ Γ ∈ [T_min, T_max]`. -/
def IsRelaxedHamiltonianMax (p_v : Vec3) (p_m m v_e T_min T_max : ℝ)
    (u_star : Vec3) (Γ_star : ℝ) : Prop :=
  vecNorm u_star ≤ Γ_star ∧
  T_min ≤ Γ_star ∧ Γ_star ≤ T_max ∧
  ∀ u : Vec3, ∀ Γ : ℝ,
    vecNorm u ≤ Γ → T_min ≤ Γ → Γ ≤ T_max →
    relaxedControlHamiltonian p_v p_m m v_e u Γ ≤
      relaxedControlHamiltonian p_v p_m m v_e u_star Γ_star

/-- A trajectory `tr` is globally feasible for a LEO/GEO KOZ conjunction/rendezvous problem
    connecting `(r₀, v₀, m₀)` to terminal state `(r_T, v_T)`. -/
def IsFeasibleCAMTraj (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3) (tr : RelTraj T) : Prop :=
  SatisfiesPerturbedHCW p T tr ∧
  tr.r 0 = r₀ ∧ tr.v 0 = v₀ ∧ tr.m 0 = m₀ ∧
  tr.r T = r_T ∧ tr.v T = v_T ∧
  (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t))

/-- Dual HJB Subsolution (Value Function Certificate) `V(t, r, v, m)` certifying a global
    propellant lower bound across all feasible maneuver branches (passing left/right/above/below debris). -/
def IsDualHJBCertificate (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_deb : ℝ → Vec3) (V : ℝ → Vec3 → Vec3 → ℝ → ℝ) : Prop :=
  ∀ tr : RelTraj T,
    SatisfiesPerturbedHCW p T tr →
    (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) →
    ∀ t ∈ Set.Icc (0 : ℝ) T,
      ∃ dV : ℝ,
        HasDerivAt (fun s => V s (tr.r s) (tr.v s) (tr.m s)) dV t ∧
        0 ≤ dV + vecNorm (tr.u t) / p.v_e

-- ============================================================================
-- 5. Constructive Dual HJB & SCvx / Sublevel-Trapping Primitives (target_5..7)
-- ============================================================================

/-- Exact spectral norm (operator 2-norm) `‖Φ_rv(n, τ)‖_2` of the 3×3 HCW velocity-to-position
    transition block `Φ_rv(n, τ) v = hcwCoastPos n vecZero v τ`. Because `Φ_rv` is block-diagonal
    with a 2×2 in-plane block `A(θ)/n` (`θ = n τ`) and 1×1 cross-track entry `sin(θ)/n` bounded by
    `‖A(θ)‖_2`, `‖Φ_rv(n, τ)‖_2 = √((tr + √(tr² - 4 det²))/2) / n`. -/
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

/-- Exact perturbation drift integral `δ · ∫₀^τ ‖Φ_rv(n, s)‖_2 ds` bounding the terminal
    displacement induced by bounded J2 + 2-body + SRP + drag perturbation acceleration `δ`. -/
noncomputable def hcwPertDriftIntegral (n δ τ : ℝ) : ℝ :=
  δ * ∫ s in (0 : ℝ)..τ, hcwSpecNorm n s

/-- Explicit analytical certified `Δv` lower bound across all differentiable perturbed-HCW CAM
    trajectories with continuous thrust norm within the `δ_pert` envelope clearing a KOZ `R_KOZ` at `T`. -/
noncomputable def hcwDualDvLB (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ)
    (r_coast_T r_deb_T : Vec3) : ℝ :=
  ((R_KOZ - kozDist K r_coast_T r_deb_T) / Real.sqrt K.lamMax -
    hcwPertDriftIntegral p.n p.δ_pert T) / hcwSpecSup p.n T

/-- Normalized adjoint HCW phase potential `a(t, r, v)` used in the explicit constructive
    `C^1` (`C^{1,1}`, and `C^∞` away from `t = T`) dual HJB subsolution `explicitDualHJB`. -/
noncomputable def dualHJBPhase (p : OrbitalParams) (T : ℝ) (lam : Vec3)
    (t : ℝ) (r v : Vec3) : ℝ :=
  (vecDot lam (hcwCoastPos p.n r v (T - t)) +
    hcwPertDriftIntegral p.n p.δ_pert (T - t)) / (p.v_e * hcwSpecSup p.n T)

/-- Explicit constructive `C^1` (`C^{1,1}`, and `C^∞` away from `t = T`) dual HJB subsolution
    `V(t, r, v, m)` satisfying `IsDualHJBCertificate` globally for variable-mass Tsiolkovsky +
    perturbed HCW dynamics. -/
noncomputable def explicitDualHJB (p : OrbitalParams) (T : ℝ) (lam : Vec3) (a_ref : ℝ)
    (t : ℝ) (r v : Vec3) (m : ℝ) : ℝ :=
  m * (1 - Real.exp (dualHJBPhase p T lam t r v - a_ref))

/-- Ellipsoidal inner product `⟨u, P v⟩` induced by symmetric positive-definite KOZ matrix `P`. -/
def kozInner (P : Matrix (Fin 3) (Fin 3) ℝ) (u v : Vec3) : ℝ :=
  vecDot u (P.mulVec v)

/-- SCvx linearized Keep-Out Ellipsoid half-space constraint at reference point `r_ref`:
    `⟨r_ref - r_deb, P (r - r_deb)⟩ ≥ R_KOZ · ‖r_ref - r_deb‖_P`. -/
def InLinearizedKOZ (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r : Vec3) : Prop :=
  R_KOZ * kozDist K r_ref r_deb ≤ kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb)

/-- Anisotropic orbital CAM quadratic cost `(y - c₁)² + α (x² + z²)` modeling the
    along-track vs. radial/cross-track HCW control-effort anisotropy (`α > 1`). -/
def camAnisoCost (α c₁ : ℝ) (r : Vec3) : ℝ :=
  (r 1 - c₁) ^ 2 + α * ((r 0) ^ 2 + (r 2) ^ 2)

-- ==============================================================================

-- ============================================================================
-- Internal Private Auxiliary Lemmas
-- ============================================================================

private lemma aux_44_sqrt_mono {x y : ℝ} (h : x ≤ y) : Real.sqrt x ≤ Real.sqrt y :=
  Real.sqrt_le_sqrt h

private lemma aux_44_kozDist_nonneg (K : KOZMatrix) (a b : Vec3) :
    0 ≤ kozDist K a b := by
  unfold kozDist
  positivity

private lemma aux_44_kozDist_le_lamMax (K : KOZMatrix) (a b : Vec3)
    (hup : ∀ v : Vec3, kozQuad K.P v ≤ K.lamMax * vecNormSq v)
    (hlam : 0 ≤ K.lamMax) :
    kozDist K a b ≤ Real.sqrt K.lamMax * vecNorm (vecSub a b) := by
  unfold kozDist vecNorm
  rw [← Real.sqrt_mul hlam]
  exact aux_44_sqrt_mono (hup (vecSub a b))

private lemma aux_44_kozDist_two_sided (K : KOZMatrix) (a b : Vec3)
    (hup : ∀ v : Vec3, kozQuad K.P v ≤ K.lamMax * vecNormSq v)
    (hlam : 0 ≤ K.lamMax) :
    0 ≤ kozDist K a b ∧
      kozDist K a b ≤ Real.sqrt K.lamMax * vecNorm (vecSub a b) :=
  ⟨aux_44_kozDist_nonneg K a b, aux_44_kozDist_le_lamMax K a b hup hlam⟩

private lemma aux_44_cbf_deriv (al tf : ℝ) (s : ℝ) :
    HasDerivAt (fun u : ℝ => al * (u - tf)) al s := by
  have h : HasDerivAt (fun u : ℝ => u - tf) 1 s := by
    simpa using (hasDerivAt_id s).sub_const tf
  simpa using h.const_mul al

private lemma aux_44_cbf_forward (tf T : ℝ) (htf : tf ≤ T) :
    ∀ (al : ℝ) (h : ℝ → ℝ), 0 ≤ h tf →
      (∀ t ∈ Set.Icc tf T, ∃ dh, HasDerivAt h dh t ∧ 0 ≤ dh + al * h t) →
      ∀ t ∈ Set.Icc tf T, 0 ≤ h t := by
  intro al h h0f hh t ht
  have hconv : Convex ℝ (Set.Icc tf T) := convex_Icc tf T
  have hcont : ContinuousOn (fun s => Real.exp (al * (s - tf)) * h s)
      (Set.Icc tf T) := by
    intro s hs
    obtain ⟨dh, hd, _⟩ := hh s hs
    have h4 : HasDerivAt (fun u : ℝ => Real.exp (al * (u - tf)))
        (Real.exp (al * (s - tf)) * al) s :=
      (Real.hasDerivAt_exp _).comp s (aux_44_cbf_deriv al tf s)
    have h5 : HasDerivAt (fun u : ℝ => Real.exp (al * (u - tf)) * h u)
        (Real.exp (al * (s - tf)) * al * h s + Real.exp (al * (s - tf)) * dh) s :=
      h4.mul hd
    exact h5.continuousAt.continuousWithinAt
  have hdiff : DifferentiableOn ℝ (fun s => Real.exp (al * (s - tf)) * h s)
      (interior (Set.Icc tf T)) := by
    intro s hs
    obtain ⟨dh, hd, _⟩ := hh s (interior_subset hs)
    have h4 : HasDerivAt (fun u : ℝ => Real.exp (al * (u - tf)))
        (Real.exp (al * (s - tf)) * al) s :=
      (Real.hasDerivAt_exp _).comp s (aux_44_cbf_deriv al tf s)
    have h5 : HasDerivAt (fun u : ℝ => Real.exp (al * (u - tf)) * h u)
        (Real.exp (al * (s - tf)) * al * h s + Real.exp (al * (s - tf)) * dh) s :=
      h4.mul hd
    exact h5.differentiableAt.differentiableWithinAt
  have hnonneg : ∀ s ∈ interior (Set.Icc tf T),
      0 ≤ deriv (fun u => Real.exp (al * (u - tf)) * h u) s := by
    intro s hs
    obtain ⟨dh, hd, hineq⟩ := hh s (interior_subset hs)
    have h4 : HasDerivAt (fun u : ℝ => Real.exp (al * (u - tf)))
        (Real.exp (al * (s - tf)) * al) s :=
      (Real.hasDerivAt_exp _).comp s (aux_44_cbf_deriv al tf s)
    have h5 : HasDerivAt (fun u : ℝ => Real.exp (al * (u - tf)) * h u)
        (Real.exp (al * (s - tf)) * al * h s + Real.exp (al * (s - tf)) * dh) s :=
      h4.mul hd
    rw [h5.deriv]
    have hpos : 0 < Real.exp (al * (s - tf)) := Real.exp_pos _
    have h7 : Real.exp (al * (s - tf)) * al * h s + Real.exp (al * (s - tf)) * dh
        = Real.exp (al * (s - tf)) * (dh + al * h s) := by ring
    rw [h7]
    exact mul_nonneg hpos.le hineq
  have hmono : MonotoneOn (fun s => Real.exp (al * (s - tf)) * h s)
      (Set.Icc tf T) :=
    monotoneOn_of_deriv_nonneg hconv hcont hdiff hnonneg
  have h8 := hmono (Set.left_mem_Icc.mpr htf) ht ht.1
  have h9 : Real.exp (al * (tf - tf)) = 1 := by
    rw [sub_self, mul_zero, Real.exp_zero]
  have h10 : Real.exp (al * (tf - tf)) * h tf ≤ Real.exp (al * (t - tf)) * h t := h8
  rw [h9, one_mul] at h10
  have hpos : 0 < Real.exp (al * (t - tf)) := Real.exp_pos _
  have h11 : 0 ≤ Real.exp (al * (t - tf)) * h t := by linarith
  have h12 : Real.exp (al * (t - tf)) * 0 ≤ Real.exp (al * (t - tf)) * h t := by
    rw [mul_zero]
    exact h11
  exact le_of_mul_le_mul_left h12 hpos

private lemma aux_37_cbf_forward_invariant (tf T : ℝ) (htf : tf ≤ T) (al : ℝ) (h : ℝ → ℝ)
    (h0 : 0 ≤ h tf)
    (hder : ∀ t ∈ Set.Icc tf T, ∃ dh, HasDerivAt h dh t ∧ 0 ≤ dh + al * h t) :
    ∀ t ∈ Set.Icc tf T, 0 ≤ h t :=
  aux_44_cbf_forward tf T htf al h h0 hder

private lemma aux_37_koz_two_sided (K : KOZMatrix) (a b : Vec3)
    (hup : ∀ v : Vec3, kozQuad K.P v ≤ K.lamMax * vecNormSq v)
    (hlam : 0 ≤ K.lamMax) :
    0 ≤ kozDist K a b ∧ kozDist K a b ≤ Real.sqrt K.lamMax * vecNorm (vecSub a b) :=
  aux_44_kozDist_two_sided K a b hup hlam

private lemma aux_38_hcw_coast_zero (n : ℝ) (r₀ v₀ : Vec3) :
    hcwCoastPos n r₀ v₀ 0 = r₀ ∧ hcwCoastVel n r₀ v₀ 0 = v₀ := by
  constructor
  · simp [hcwCoastPos]
    funext i
    fin_cases i
    · simp; ring
    · simp
    · simp
  · simp [hcwCoastVel]
    funext i
    fin_cases i
    · simp
    · simp; ring
    · simp

private lemma aux_45_vecNormSq_nonneg (v : Vec3) : 0 ≤ vecNormSq v := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (v 0), sq_nonneg (v 1), sq_nonneg (v 2)]

private lemma aux_45_vecNorm_eq_sqrt (v : Vec3) : vecNorm v = Real.sqrt (vecNormSq v) := rfl

private lemma aux_45_vecNorm_nonneg (v : Vec3) : 0 ≤ vecNorm v := by
  rw [aux_45_vecNorm_eq_sqrt]
  exact Real.sqrt_nonneg _

private lemma aux_45_vecDot_sq_le (u v : Vec3) :
    (vecDot u v) ^ 2 ≤ vecNormSq u * vecNormSq v := by
  simp only [vecDot, vecNormSq]
  nlinarith [sq_nonneg (u 0 * v 1 - u 1 * v 0), sq_nonneg (u 0 * v 2 - u 2 * v 0),
    sq_nonneg (u 1 * v 2 - u 2 * v 1)]

private lemma aux_45_vecDot_le_norm_mul (u v : Vec3) : vecDot u v ≤ vecNorm u * vecNorm v := by
  have hu : 0 ≤ vecNormSq u := aux_45_vecNormSq_nonneg u
  have hnn : (vecDot u v) ^ 2 ≤ vecNormSq u * vecNormSq v := aux_45_vecDot_sq_le u v
  have key : vecDot u v ≤ Real.sqrt (vecNormSq u) * Real.sqrt (vecNormSq v) := by
    have h1 : Real.sqrt ((vecDot u v) ^ 2) ≤ Real.sqrt (vecNormSq u * vecNormSq v) :=
      Real.sqrt_le_sqrt hnn
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul hu] at h1
    exact le_trans (le_abs_self _) h1
  have e1 : vecNorm u = Real.sqrt (vecNormSq u) := rfl
  have e2 : vecNorm v = Real.sqrt (vecNormSq v) := rfl
  rw [e1, e2]
  exact key

private lemma aux_45_target2_part3_cbf (tf T : ℝ) (htf : tf ≤ T) (al : ℝ) (h : ℝ → ℝ)
    (h0 : 0 ≤ h tf)
    (hder : ∀ t ∈ Set.Icc tf T, ∃ dh, HasDerivAt h dh t ∧ 0 ≤ dh + al * h t) :
    ∀ t ∈ Set.Icc tf T, 0 ≤ h t :=
  aux_37_cbf_forward_invariant tf T htf al h h0 hder

private lemma aux_45_hcwCoast_zero (n : ℝ) (r₀ v₀ : Vec3) :
    hcwCoastPos n r₀ v₀ 0 = r₀ ∧ hcwCoastVel n r₀ v₀ 0 = v₀ :=
  aux_38_hcw_coast_zero n r₀ v₀

private lemma aux_45_koz_two_sided_gen (K : KOZMatrix) (a b : Vec3)
    (hup : ∀ v : Vec3, kozQuad K.P v ≤ K.lamMax * vecNormSq v) (hlam : 0 ≤ K.lamMax) :
    0 ≤ kozDist K a b ∧ kozDist K a b ≤ Real.sqrt K.lamMax * vecNorm (vecSub a b) :=
  aux_37_koz_two_sided K a b hup hlam

private lemma aux_39_kozDist_sub_le_uncond (K : KOZMatrix) (a b c : Vec3)
    (hup : ∀ v : Vec3, kozQuad K.P v ≤ K.lamMax * vecNormSq v)
    (hlam : 0 ≤ K.lamMax) :
    kozDist K a c ≤ kozDist K b c + Real.sqrt K.lamMax * vecNorm (vecSub a b) := by
  have hpsd : ∀ v : Vec3, 0 ≤ kozQuad K.P v := by
    intro v
    have h1 : 0 ≤ K.lamMin * vecNormSq v :=
      mul_nonneg K.hLamMinPos.le (aux_45_vecNormSq_nonneg v)
    have h2 : K.lamMin * vecNormSq v ≤ kozQuad K.P v := K.hSpecLower v
    linarith
  have htri : ∀ v w : Vec3,
      Real.sqrt (kozQuad K.P (vecAdd v w)) ≤
        Real.sqrt (kozQuad K.P v) + Real.sqrt (kozQuad K.P w) := by
    intro v w
    have hQv : 0 ≤ kozQuad K.P v := hpsd v
    have hQw : 0 ≤ kozQuad K.P w := hpsd w
    set B : ℝ := kozQuad K.P (vecAdd v w) - kozQuad K.P v - kozQuad K.P w with hBdef
    have hexp0 : ∀ s : ℝ,
        kozQuad K.P (vecAdd v (vecScale s w)) =
          kozQuad K.P v +
            s * (kozQuad K.P (vecAdd v w) - kozQuad K.P v - kozQuad K.P w) +
            s ^ 2 * kozQuad K.P w := by
      intro s
      simp only [kozQuad, vecDot, Matrix.mulVec, dotProduct, Fin.sum_univ_three,
        vecAdd, vecScale]
      ring
    have hexp : ∀ s : ℝ,
        kozQuad K.P (vecAdd v (vecScale s w)) =
          kozQuad K.P v + s * B + s ^ 2 * kozQuad K.P w := by
      intro s
      rw [hexp0 s, ← hBdef]
    have hBsq : B ^ 2 ≤ 4 * kozQuad K.P v * kozQuad K.P w := by
      by_cases hw : kozQuad K.P w = 0
      · have hB : B = 0 := by
          by_contra hne
          have h := hpsd (vecAdd v (vecScale (-(kozQuad K.P v + 1) / B) w))
          rw [hexp, hw] at h
          have hs : (-(kozQuad K.P v + 1) / B) * B = -(kozQuad K.P v + 1) := by
            field_simp
          have heq : kozQuad K.P v + (-(kozQuad K.P v + 1) / B) * B +
              (-(kozQuad K.P v + 1) / B) ^ 2 * (0 : ℝ) = -1 := by
            rw [hs]
            ring
          rw [heq] at h
          norm_num at h
        rw [hB, hw]
        simp
      · have hwpos : 0 < kozQuad K.P w := lt_of_le_of_ne hQw (Ne.symm hw)
        have h := hpsd (vecAdd v (vecScale (-B / (2 * kozQuad K.P w)) w))
        rw [hexp] at h
        have heq : kozQuad K.P v + (-B / (2 * kozQuad K.P w)) * B +
            (-B / (2 * kozQuad K.P w)) ^ 2 * kozQuad K.P w =
            kozQuad K.P v - B ^ 2 / (4 * kozQuad K.P w) := by
          field_simp
          ring
        rw [heq] at h
        have hle : B ^ 2 / (4 * kozQuad K.P w) ≤ kozQuad K.P v := by linarith
        have hpos : (0 : ℝ) < 4 * kozQuad K.P w := by linarith
        have hle2 : B ^ 2 ≤ kozQuad K.P v * (4 * kozQuad K.P w) :=
          (div_le_iff₀ hpos).mp hle
        calc B ^ 2 ≤ kozQuad K.P v * (4 * kozQuad K.P w) := hle2
          _ = 4 * kozQuad K.P v * kozQuad K.P w := by ring
    have hBabs :
        |B| ≤ 2 * Real.sqrt (kozQuad K.P v) * Real.sqrt (kozQuad K.P w) := by
      apply abs_le_of_sq_le_sq _ (by positivity)
      calc B ^ 2 ≤ 4 * kozQuad K.P v * kozQuad K.P w := hBsq
        _ = (2 * Real.sqrt (kozQuad K.P v) * Real.sqrt (kozQuad K.P w)) ^ 2 := by
            rw [mul_pow, mul_pow, Real.sq_sqrt hQv, Real.sq_sqrt hQw]
            ring
    have hB_le :
        B ≤ 2 * Real.sqrt (kozQuad K.P v) * Real.sqrt (kozQuad K.P w) :=
      le_trans (le_abs_self _) hBabs
    have hle : kozQuad K.P (vecAdd v w) ≤
        (Real.sqrt (kozQuad K.P v) + Real.sqrt (kozQuad K.P w)) ^ 2 := by
      have hsq : (Real.sqrt (kozQuad K.P v) + Real.sqrt (kozQuad K.P w)) ^ 2 =
          kozQuad K.P v + kozQuad K.P w +
            2 * Real.sqrt (kozQuad K.P v) * Real.sqrt (kozQuad K.P w) := by
        rw [add_sq, Real.sq_sqrt hQv, Real.sq_sqrt hQw]
        ring
      rw [hsq]
      have hB2 : kozQuad K.P (vecAdd v w) =
          kozQuad K.P v + kozQuad K.P w + B := by rw [hBdef]; ring
      rw [hB2]
      linarith [hB_le]
    have hsqrt := Real.sqrt_le_sqrt hle
    rwa [Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))] at hsqrt
  have hvec : vecAdd (vecSub a b) (vecSub b c) = vecSub a c := by
    funext i
    simp only [vecAdd, vecSub]
    ring
  have hup2 := (aux_45_koz_two_sided_gen K a b hup hlam).2
  have h3 := htri (vecSub a b) (vecSub b c)
  rw [hvec] at h3
  simp only [kozDist] at hup2 ⊢
  linarith [h3, hup2]

private lemma aux_39_aux_cos_sin (n tf t A B C D : ℝ) :
    HasDerivAt (fun s => A * Real.cos (n * (s - tf)) + B * Real.sin (n * (s - tf)) +
      C * (s - tf) + D)
      (-A * n * Real.sin (n * (t - tf)) + B * n * Real.cos (n * (t - tf)) + C) t := by
  have hlin : HasDerivAt (fun s => n * (s - tf)) n t := by
    have h2 := ((hasDerivAt_id t).sub_const tf).const_mul n
    rwa [mul_one] at h2
  have hcos : HasDerivAt (fun s => Real.cos (n * (s - tf)))
      (-Real.sin (n * (t - tf)) * n) t := by
    have h3 := (Real.hasDerivAt_cos (n * (t - tf))).comp t hlin
    exact h3
  have hsin : HasDerivAt (fun s => Real.sin (n * (s - tf)))
      (Real.cos (n * (t - tf)) * n) t := by
    have h3 := (Real.hasDerivAt_sin (n * (t - tf))).comp t hlin
    exact h3
  have h3 : HasDerivAt (fun s => C * (s - tf)) C t := by
    have h2 := ((hasDerivAt_id t).sub_const tf).const_mul C
    rwa [mul_one] at h2
  have h4 := (((hcos.const_mul A).add (hsin.const_mul B)).add h3).add_const D
  refine h4.congr_deriv ?_
  ring

private lemma aux_39_hcwCoast_hasDerivAt (n : ℝ) (hn : 0 < n) (r₀ v₀ : Vec3) (t_f t : ℝ) :
    (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastPos n r₀ v₀ (s - t_f) i)
      (hcwCoastVel n r₀ v₀ (t - t_f) i) t) ∧
    (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastVel n r₀ v₀ (s - t_f) i)
      (hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) i) t) := by
  have hn' : n ≠ 0 := ne_of_gt hn
  have p0 : HasDerivAt (fun s => hcwCoastPos n r₀ v₀ (s - t_f) 0)
      (hcwCoastVel n r₀ v₀ (t - t_f) 0) t := by
    have h := aux_39_aux_cos_sin n t_f t
      (-3 * r₀ 0 - 2 / n * v₀ 1) (v₀ 0 / n) 0 (4 * r₀ 0 + 2 / n * v₀ 1)
    have hfun : (fun s => hcwCoastPos n r₀ v₀ (s - t_f) 0) =
        (fun s => (-3 * r₀ 0 - 2 / n * v₀ 1) * Real.cos (n * (s - t_f)) +
          (v₀ 0 / n) * Real.sin (n * (s - t_f)) + 0 * (s - t_f) +
          (4 * r₀ 0 + 2 / n * v₀ 1)) := by
      funext s
      have hτ : ∀ τ : ℝ, hcwCoastPos n r₀ v₀ τ 0 =
          (-3 * r₀ 0 - 2 / n * v₀ 1) * Real.cos (n * τ) +
          (v₀ 0 / n) * Real.sin (n * τ) + 0 * τ + (4 * r₀ 0 + 2 / n * v₀ 1) := by
        intro τ
        simp only [hcwCoastPos, Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (s - t_f)
    have hder : hcwCoastVel n r₀ v₀ (t - t_f) 0 =
        -(-3 * r₀ 0 - 2 / n * v₀ 1) * n * Real.sin (n * (t - t_f)) +
        (v₀ 0 / n) * n * Real.cos (n * (t - t_f)) + 0 := by
      have hτ : ∀ τ : ℝ, hcwCoastVel n r₀ v₀ τ 0 =
          -(-3 * r₀ 0 - 2 / n * v₀ 1) * n * Real.sin (n * τ) +
          (v₀ 0 / n) * n * Real.cos (n * τ) + 0 := by
        intro τ
        simp only [hcwCoastVel, Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (t - t_f)
    rw [hfun, hder]
    exact h
  have p1 : HasDerivAt (fun s => hcwCoastPos n r₀ v₀ (s - t_f) 1)
      (hcwCoastVel n r₀ v₀ (t - t_f) 1) t := by
    have h := aux_39_aux_cos_sin n t_f t
      (2 / n * v₀ 0) (6 * r₀ 0 + 4 / n * v₀ 1) (-6 * n * r₀ 0 - 3 * v₀ 1)
      (r₀ 1 - 2 / n * v₀ 0)
    have hfun : (fun s => hcwCoastPos n r₀ v₀ (s - t_f) 1) =
        (fun s => (2 / n * v₀ 0) * Real.cos (n * (s - t_f)) +
          (6 * r₀ 0 + 4 / n * v₀ 1) * Real.sin (n * (s - t_f)) +
          (-6 * n * r₀ 0 - 3 * v₀ 1) * (s - t_f) + (r₀ 1 - 2 / n * v₀ 0)) := by
      funext s
      have hτ : ∀ τ : ℝ, hcwCoastPos n r₀ v₀ τ 1 =
          (2 / n * v₀ 0) * Real.cos (n * τ) +
          (6 * r₀ 0 + 4 / n * v₀ 1) * Real.sin (n * τ) +
          (-6 * n * r₀ 0 - 3 * v₀ 1) * τ + (r₀ 1 - 2 / n * v₀ 0) := by
        intro τ
        simp only [hcwCoastPos, Matrix.cons_val_one, Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (s - t_f)
    have hder : hcwCoastVel n r₀ v₀ (t - t_f) 1 =
        -(2 / n * v₀ 0) * n * Real.sin (n * (t - t_f)) +
        (6 * r₀ 0 + 4 / n * v₀ 1) * n * Real.cos (n * (t - t_f)) +
        (-6 * n * r₀ 0 - 3 * v₀ 1) := by
      have hτ : ∀ τ : ℝ, hcwCoastVel n r₀ v₀ τ 1 =
          -(2 / n * v₀ 0) * n * Real.sin (n * τ) +
          (6 * r₀ 0 + 4 / n * v₀ 1) * n * Real.cos (n * τ) +
          (-6 * n * r₀ 0 - 3 * v₀ 1) := by
        intro τ
        simp only [hcwCoastVel, Matrix.cons_val_one, Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (t - t_f)
    rw [hfun, hder]
    exact h
  have p2 : HasDerivAt (fun s => hcwCoastPos n r₀ v₀ (s - t_f) 2)
      (hcwCoastVel n r₀ v₀ (t - t_f) 2) t := by
    have h := aux_39_aux_cos_sin n t_f t (r₀ 2) (v₀ 2 / n) 0 0
    have hfun : (fun s => hcwCoastPos n r₀ v₀ (s - t_f) 2) =
        (fun s => (r₀ 2) * Real.cos (n * (s - t_f)) +
          (v₀ 2 / n) * Real.sin (n * (s - t_f)) + 0 * (s - t_f) + 0) := by
      funext s
      have hτ : ∀ τ : ℝ, hcwCoastPos n r₀ v₀ τ 2 =
          (r₀ 2) * Real.cos (n * τ) + (v₀ 2 / n) * Real.sin (n * τ) + 0 * τ + 0 := by
        intro τ
        simp only [hcwCoastPos, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
        field_simp [hn']
        ring
      exact hτ (s - t_f)
    have hder : hcwCoastVel n r₀ v₀ (t - t_f) 2 =
        -(r₀ 2) * n * Real.sin (n * (t - t_f)) +
        (v₀ 2 / n) * n * Real.cos (n * (t - t_f)) + 0 := by
      have hτ : ∀ τ : ℝ, hcwCoastVel n r₀ v₀ τ 2 =
          -(r₀ 2) * n * Real.sin (n * τ) + (v₀ 2 / n) * n * Real.cos (n * τ) + 0 := by
        intro τ
        simp only [hcwCoastVel, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
        field_simp [hn']
        ring
      exact hτ (t - t_f)
    rw [hfun, hder]
    exact h
  have v0 : HasDerivAt (fun s => hcwCoastVel n r₀ v₀ (s - t_f) 0)
      (hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) 0) t := by
    have h := aux_39_aux_cos_sin n t_f t (v₀ 0) (3 * n * r₀ 0 + 2 * v₀ 1) 0 0
    have hfun : (fun s => hcwCoastVel n r₀ v₀ (s - t_f) 0) =
        (fun s => (v₀ 0) * Real.cos (n * (s - t_f)) +
          (3 * n * r₀ 0 + 2 * v₀ 1) * Real.sin (n * (s - t_f)) + 0 * (s - t_f) + 0) := by
      funext s
      have hτ : ∀ τ : ℝ, hcwCoastVel n r₀ v₀ τ 0 =
          (v₀ 0) * Real.cos (n * τ) + (3 * n * r₀ 0 + 2 * v₀ 1) * Real.sin (n * τ) +
          0 * τ + 0 := by
        intro τ
        simp only [hcwCoastVel, Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (s - t_f)
    have hder : hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) 0 =
        -(v₀ 0) * n * Real.sin (n * (t - t_f)) +
        (3 * n * r₀ 0 + 2 * v₀ 1) * n * Real.cos (n * (t - t_f)) + 0 := by
      have hτ : ∀ τ : ℝ,
          hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) 0 =
          -(v₀ 0) * n * Real.sin (n * τ) +
          (3 * n * r₀ 0 + 2 * v₀ 1) * n * Real.cos (n * τ) + 0 := by
        intro τ
        simp only [hcwAccel, hcwCoastPos, hcwCoastVel, Matrix.cons_val_zero,
          Matrix.cons_val_one]
        field_simp [hn']
        ring
      exact hτ (t - t_f)
    rw [hfun, hder]
    exact h
  have v1 : HasDerivAt (fun s => hcwCoastVel n r₀ v₀ (s - t_f) 1)
      (hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) 1) t := by
    have h := aux_39_aux_cos_sin n t_f t
      (6 * n * r₀ 0 + 4 * v₀ 1) (-2 * v₀ 0) 0 (-6 * n * r₀ 0 - 3 * v₀ 1)
    have hfun : (fun s => hcwCoastVel n r₀ v₀ (s - t_f) 1) =
        (fun s => (6 * n * r₀ 0 + 4 * v₀ 1) * Real.cos (n * (s - t_f)) +
          (-2 * v₀ 0) * Real.sin (n * (s - t_f)) + 0 * (s - t_f) +
          (-6 * n * r₀ 0 - 3 * v₀ 1)) := by
      funext s
      have hτ : ∀ τ : ℝ, hcwCoastVel n r₀ v₀ τ 1 =
          (6 * n * r₀ 0 + 4 * v₀ 1) * Real.cos (n * τ) +
          (-2 * v₀ 0) * Real.sin (n * τ) + 0 * τ + (-6 * n * r₀ 0 - 3 * v₀ 1) := by
        intro τ
        simp only [hcwCoastVel, Matrix.cons_val_one, Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (s - t_f)
    have hder : hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) 1 =
        -(6 * n * r₀ 0 + 4 * v₀ 1) * n * Real.sin (n * (t - t_f)) +
        (-2 * v₀ 0) * n * Real.cos (n * (t - t_f)) + 0 := by
      have hτ : ∀ τ : ℝ,
          hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) 1 =
          -(6 * n * r₀ 0 + 4 * v₀ 1) * n * Real.sin (n * τ) +
          (-2 * v₀ 0) * n * Real.cos (n * τ) + 0 := by
        intro τ
        simp only [hcwAccel, hcwCoastPos, hcwCoastVel, Matrix.cons_val_one,
          Matrix.cons_val_zero]
        field_simp [hn']
        ring
      exact hτ (t - t_f)
    rw [hfun, hder]
    exact h
  have v2 : HasDerivAt (fun s => hcwCoastVel n r₀ v₀ (s - t_f) 2)
      (hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) 2) t := by
    have h := aux_39_aux_cos_sin n t_f t (v₀ 2) (-n * r₀ 2) 0 0
    have hfun : (fun s => hcwCoastVel n r₀ v₀ (s - t_f) 2) =
        (fun s => (v₀ 2) * Real.cos (n * (s - t_f)) +
          (-n * r₀ 2) * Real.sin (n * (s - t_f)) + 0 * (s - t_f) + 0) := by
      funext s
      have hτ : ∀ τ : ℝ, hcwCoastVel n r₀ v₀ τ 2 =
          (v₀ 2) * Real.cos (n * τ) + (-n * r₀ 2) * Real.sin (n * τ) + 0 * τ + 0 := by
        intro τ
        simp only [hcwCoastVel, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
        field_simp [hn']
        ring
      exact hτ (s - t_f)
    have hder : hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) 2 =
        -(v₀ 2) * n * Real.sin (n * (t - t_f)) +
        (-n * r₀ 2) * n * Real.cos (n * (t - t_f)) + 0 := by
      have hτ : ∀ τ : ℝ,
          hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) 2 =
          -(v₀ 2) * n * Real.sin (n * τ) + (-n * r₀ 2) * n * Real.cos (n * τ) + 0 := by
        intro τ
        simp only [hcwAccel, hcwCoastPos, hcwCoastVel, Matrix.cons_val_two, Matrix.tail_cons,
          Matrix.head_cons]
        field_simp [hn']
        ring
      exact hτ (t - t_f)
    rw [hfun, hder]
    exact h
  constructor
  · intro i
    fin_cases i
    · exact p0
    · exact p1
    · exact p2
  · intro i
    fin_cases i
    · exact v0
    · exact v1
    · exact v2

private lemma aux_42_gronwall_sqrt_1d (tf T n δ : ℝ) (W : ℝ → ℝ) (htf : tf ≤ T) (hn : 0 < n)
    (hδ : 0 ≤ δ) (h0 : W tf = 0)
    (hnn : ∀ t ∈ Set.Icc tf T, 0 ≤ W t)
    (hd : ∀ t ∈ Set.Icc tf T, ∃ dW, HasDerivAt W dW t ∧ dW ≤ 4 * n * W t + 2 * δ * Real.sqrt (W t)) :
    ∀ t ∈ Set.Icc tf T, Real.sqrt (W t) ≤ (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1) := by
  intro t ht
  have hnne : n ≠ 0 := ne_of_gt hn
  set c : ℝ := δ / (2 * n) with hc_def
  have hc_eq : 2 * n * c = δ := by
    rw [hc_def]
    field_simp
  have hbound : ∀ ε : ℝ, 0 < ε →
      Real.sqrt (W t) ≤ (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1)
        + Real.exp (2 * n * (t - tf)) * ε := by
    intro ε hε
    have hε2 : 0 < ε ^ 2 := sq_pos_of_pos hε
    set Y : ℝ → ℝ := fun s => Real.sqrt (W s + ε ^ 2) with hY_def
    set F : ℝ → ℝ := fun s => Real.exp (-2 * n * (s - tf)) * (Y s + c) with hF_def
    have hderiv : ∀ s ∈ Set.Icc tf T, ∃ dF, HasDerivAt F dF s ∧ dF ≤ 0 := by
      intro s hs
      obtain ⟨dW, hW, hdWle⟩ := hd s hs
      have hWs : 0 ≤ W s := hnn s hs
      have hpos : 0 < W s + ε ^ 2 := by linarith
      have hYpos : 0 < Y s := by
        rw [hY_def]
        exact Real.sqrt_pos.mpr hpos
      have hYsq : (Y s) ^ 2 = W s + ε ^ 2 := by
        rw [hY_def]
        exact Real.sq_sqrt (le_of_lt hpos)
      have hsqrt_le : Real.sqrt (W s) ≤ Y s := by
        rw [hY_def]
        exact Real.sqrt_le_sqrt (by linarith)
      have hWadd : HasDerivAt (fun u => W u + ε ^ 2) dW s := hW.add_const _
      have hYd : HasDerivAt Y ((1 / (2 * Y s)) * dW) s := by
        have hcomp := (Real.hasDerivAt_sqrt (ne_of_gt hpos)).comp s hWadd
        rw [hY_def]
        exact hcomp
      have hlin : HasDerivAt (fun u : ℝ => -2 * n * (u - tf)) (-2 * n) s := by
        have h1 := ((hasDerivAt_id s).sub_const tf).const_mul (-2 * n)
        simpa using h1
      have hEd : HasDerivAt (fun u => Real.exp (-2 * n * (u - tf)))
          (Real.exp (-2 * n * (s - tf)) * (-2 * n)) s := by
        have hcomp := (Real.hasDerivAt_exp (-2 * n * (s - tf))).comp s hlin
        exact hcomp
      have hY'le : (1 / (2 * Y s)) * dW ≤ 2 * n * Y s + δ := by
        have h2Y : (0 : ℝ) < 2 * Y s := by linarith
        rw [div_mul_eq_mul_div, one_mul, div_le_iff₀ h2Y]
        have h1 : 4 * n * W s ≤ 4 * n * (Y s) ^ 2 := by
          have hle : W s ≤ (Y s) ^ 2 := by rw [hYsq]; linarith
          nlinarith [hn]
        have h2 : 2 * δ * Real.sqrt (W s) ≤ 2 * δ * Y s := by
          nlinarith [hδ, hsqrt_le]
        nlinarith [hdWle, h1, h2, hYpos, hn, hδ]
      have hFd : HasDerivAt F
          (Real.exp (-2 * n * (s - tf)) * (-2 * n) * (Y s + c)
            + Real.exp (-2 * n * (s - tf)) * ((1 / (2 * Y s)) * dW)) s := by
        have h1 := hEd.mul (hYd.add_const c)
        simpa [hF_def, Pi.mul_def] using h1
      refine ⟨_, hFd, ?_⟩
      have hexp_nonneg : 0 ≤ Real.exp (-2 * n * (s - tf)) := Real.exp_nonneg _
      have hfactor : Real.exp (-2 * n * (s - tf)) * (-2 * n) * (Y s + c)
            + Real.exp (-2 * n * (s - tf)) * ((1 / (2 * Y s)) * dW)
          = Real.exp (-2 * n * (s - tf))
            * (-2 * n * (Y s + c) + (1 / (2 * Y s)) * dW) := by ring
      rw [hfactor]
      apply mul_nonpos_of_nonneg_of_nonpos hexp_nonneg
      nlinarith [hY'le, hc_eq]
    have hcont : ContinuousOn (fun s => -F s) (Set.Icc tf T) := by
      intro s hs
      obtain ⟨dF, hdF, _⟩ := hderiv s hs
      exact hdF.neg.continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ (fun s => -F s) (interior (Set.Icc tf T)) := by
      intro s hs
      obtain ⟨dF, hdF, _⟩ := hderiv s (interior_subset hs)
      exact hdF.neg.differentiableAt.differentiableWithinAt
    have hderiv_nonneg : ∀ s ∈ interior (Set.Icc tf T), 0 ≤ deriv (fun u => -F u) s := by
      intro s hs
      obtain ⟨dF, hdF, hdFle⟩ := hderiv s (interior_subset hs)
      have hder : deriv (fun u => -F u) s = -dF := hdF.neg.deriv
      rw [hder]
      linarith
    have hmono : MonotoneOn (fun s => -F s) (Set.Icc tf T) :=
      monotoneOn_of_deriv_nonneg (convex_Icc tf T) hcont hdiff hderiv_nonneg
    have htf_mem : tf ∈ Set.Icc tf T := ⟨le_refl tf, htf⟩
    have hle := hmono htf_mem ht ht.1
    have hFtf : F tf = ε + c := by
      rw [hF_def]
      simp only [sub_self, mul_zero, Real.exp_zero, one_mul]
      have hYtf : Y tf = ε := by
        rw [hY_def]
        simp only [h0, zero_add]
        exact Real.sqrt_sq (le_of_lt hε)
      rw [hYtf]
    have hFt_le : F t ≤ ε + c := by
      have h1 : (fun s => -F s) tf ≤ (fun s => -F s) t := hle
      simp only at h1
      rw [hFtf] at h1
      linarith
    have hexp_pos : 0 < Real.exp (2 * n * (t - tf)) := Real.exp_pos _
    have hmul_exp : Real.exp (2 * n * (t - tf)) * Real.exp (-2 * n * (t - tf)) = 1 := by
      rw [← Real.exp_add]
      simp
    have hYt_le : Y t + c ≤ Real.exp (2 * n * (t - tf)) * (ε + c) := by
      have h1 : Real.exp (2 * n * (t - tf)) * F t
          ≤ Real.exp (2 * n * (t - tf)) * (ε + c) :=
        mul_le_mul_of_nonneg_left hFt_le (le_of_lt hexp_pos)
      have h2 : Real.exp (2 * n * (t - tf)) * F t = Y t + c := by
        rw [hF_def]
        calc Real.exp (2 * n * (t - tf))
              * (Real.exp (-2 * n * (t - tf)) * (Y t + c))
            = (Real.exp (2 * n * (t - tf)) * Real.exp (-2 * n * (t - tf))) * (Y t + c) := by ring
          _ = Y t + c := by rw [hmul_exp, one_mul]
      rw [h2] at h1
      exact h1
    have hsqrt_le_Y : Real.sqrt (W t) ≤ Y t := by
      rw [hY_def]
      exact Real.sqrt_le_sqrt (by linarith [sq_nonneg ε])
    have hexp_ge : (1 : ℝ) ≤ Real.exp (2 * n * (t - tf)) := by
      have hnonneg : 0 ≤ 2 * n * (t - tf) := by
        have hge : 0 ≤ t - tf := by linarith [ht.1]
        nlinarith [hn, hge]
      calc (1 : ℝ) = Real.exp 0 := by rw [Real.exp_zero]
        _ ≤ Real.exp (2 * n * (t - tf)) := Real.exp_le_exp.mpr hnonneg
    calc Real.sqrt (W t) ≤ Y t := hsqrt_le_Y
      _ ≤ Real.exp (2 * n * (t - tf)) * (ε + c) - c := by linarith [hYt_le]
      _ = (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1)
            + Real.exp (2 * n * (t - tf)) * ε := by
          rw [hc_def]
          ring
  by_contra hcon
  have hcon' : (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1) < Real.sqrt (W t) :=
    not_le.mp hcon
  set E : ℝ := Real.exp (2 * n * (t - tf)) with hE_def
  have hEpos : 0 < E := Real.exp_pos _
  set ε : ℝ := (Real.sqrt (W t) - (δ / (2 * n)) * (E - 1)) / (2 * E) with hε_def
  have hεpos : 0 < ε := by
    rw [hε_def]
    apply div_pos _ (by linarith [hEpos])
    have heq : (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1)
        = (δ / (2 * n)) * (E - 1) := by rw [hE_def]
    linarith [hcon', heq]
  have hb := hbound ε hεpos
  have hEε : E * ε = (Real.sqrt (W t) - (δ / (2 * n)) * (E - 1)) / 2 := by
    rw [hε_def]
    field_simp [ne_of_gt hEpos]
  have hb2 : Real.sqrt (W t) ≤ (δ / (2 * n)) * (E - 1) + E * ε := by
    have h1 : (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1)
        = (δ / (2 * n)) * (E - 1) := by rw [hE_def]
    have h2 : Real.exp (2 * n * (t - tf)) * ε = E * ε := by rw [hE_def]
    rw [h1, h2] at hb
    exact hb
  rw [hEε] at hb2
  have heq2 : (δ / (2 * n)) * (Real.exp (2 * n * (t - tf)) - 1)
      = (δ / (2 * n)) * (E - 1) := by rw [hE_def]
  linarith [hb2, hcon', heq2]

private lemma aux_44_vecNormSq_expand (v : Vec3) :
    vecNormSq v = v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 := by
  simp only [vecNormSq, vecDot]
  ring

private lemma aux_44_alg_bound (n δ x0 x1 x2 vx0 vx1 vx2 dd : ℝ) (hn : 0 ≤ n)
    (hpert : dd ≤ 2 * δ * Real.sqrt (n ^ 2 * (x0 ^ 2 + x1 ^ 2 + x2 ^ 2) +
      (vx0 ^ 2 + vx1 ^ 2 + vx2 ^ 2))) :
    8 * n ^ 2 * x0 * vx0 + 2 * n ^ 2 * x1 * vx1 + dd ≤
      4 * n * (n ^ 2 * (x0 ^ 2 + x1 ^ 2 + x2 ^ 2) + (vx0 ^ 2 + vx1 ^ 2 + vx2 ^ 2)) +
        2 * δ * Real.sqrt (n ^ 2 * (x0 ^ 2 + x1 ^ 2 + x2 ^ 2) +
          (vx0 ^ 2 + vx1 ^ 2 + vx2 ^ 2)) := by
  nlinarith [sq_nonneg (n * x0 - vx0), sq_nonneg (n * x1 - vx1),
    mul_nonneg hn (sq_nonneg (n * x0 - vx0)),
    mul_nonneg hn (sq_nonneg (n * x1 - vx1)),
    mul_nonneg hn (sq_nonneg x1), mul_nonneg hn (sq_nonneg x2),
    mul_nonneg hn (sq_nonneg vx1), mul_nonneg hn (sq_nonneg vx2), hpert]

private lemma aux_44_lyapunov_deriv_le (p : OrbitalParams) (T tf : ℝ) (tr coast : RelTraj T)
    (htf0 : 0 ≤ tf) (_htf : tf ≤ T)
    (hcoast : IsCoastingFrom p T tf tr coast) :
    ∀ t ∈ Set.Icc tf T, ∃ dW,
      HasDerivAt (fun s => p.n ^ 2 * vecNormSq (vecSub (coast.r s)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf))) +
        vecNormSq (vecSub (coast.v s)
        (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf)))) dW t ∧
      dW ≤ 4 * p.n * (p.n ^ 2 * vecNormSq (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) +
        vecNormSq (vecSub (coast.v t)
        (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)))) +
        2 * p.δ_pert * Real.sqrt (p.n ^ 2 * vecNormSq (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) +
        vecNormSq (vecSub (coast.v t)
        (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)))) := by
  intro t ht
  obtain ⟨hcoastSat, _hr0, _hv0, _hm0, hu0⟩ := hcoast
  have ht0 : t ∈ Set.Icc 0 T := ⟨le_trans htf0 ht.1, ht.2⟩
  obtain ⟨_hmpos, hr, hv, _hmder, _hu_le, hd_le⟩ := hcoastSat t ht0
  have hu_t : coast.u t = vecZero := hu0 t ht
  obtain ⟨hpos, hvel⟩ := aux_39_hcwCoast_hasDerivAt p.n p.hn (tr.r tf) (tr.v tf) tf t
  have hδr : ∀ i : Fin 3, HasDerivAt (fun s => vecSub (coast.r s)
      (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf)) i)
      (vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) i) t := by
    intro i
    exact (hr i).sub (hpos i)
  have hδv : ∀ i : Fin 3, HasDerivAt (fun s => vecSub (coast.v s)
      (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf)) i)
      ((hcwAccel p.n (coast.r t) (coast.v t) i + coast.u t i / coast.m t +
        coast.d_pert t i) -
        hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) i) t := by
    intro i
    exact (hv i).sub (hvel i)
  have hu_i : ∀ i : Fin 3, coast.u t i = 0 := by
    intro i
    rw [hu_t]
    rfl
  have hWfun : (fun s => p.n ^ 2 * vecNormSq (vecSub (coast.r s)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf))) +
        vecNormSq (vecSub (coast.v s)
        (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf)))) =
      fun s => p.n ^ 2 * ((vecSub (coast.r s)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf)) 0) ^ 2 +
        (vecSub (coast.r s) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf)) 1) ^ 2 +
        (vecSub (coast.r s) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf)) 2) ^ 2) +
        ((vecSub (coast.v s) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf)) 0) ^ 2 +
        (vecSub (coast.v s) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf)) 1) ^ 2 +
        (vecSub (coast.v s) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf)) 2) ^ 2) := by
    funext s
    rw [aux_44_vecNormSq_expand, aux_44_vecNormSq_expand]
  have hWderiv0 := ((((hδr 0).pow 2).add ((hδr 1).pow 2)).add ((hδr 2).pow 2)).const_mul (p.n ^ 2) |>.add ((((hδv 0).pow 2).add ((hδv 1).pow 2)).add ((hδv 2).pow 2))
  refine ⟨2 * p.n ^ 2 * (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 *
        vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 +
        vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 1 *
        vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 +
        vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 2 *
        vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2) +
      2 * (vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 *
        ((hcwAccel p.n (coast.r t) (coast.v t) 0 + coast.u t 0 / coast.m t +
          coast.d_pert t 0) - hcwAccel p.n
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0) +
        vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 *
        ((hcwAccel p.n (coast.r t) (coast.v t) 1 + coast.u t 1 / coast.m t +
          coast.d_pert t 1) - hcwAccel p.n
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1) +
        vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2 *
        ((hcwAccel p.n (coast.r t) (coast.v t) 2 + coast.u t 2 / coast.m t +
          coast.d_pert t 2) - hcwAccel p.n
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2)), ?_, ?_⟩
  · rw [hWfun]
    convert hWderiv0 using 1
    all_goals simp only [pow_two, Nat.cast_ofNat]
    all_goals ring
  · have hx0 : vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 =
        coast.r t 0 - hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf) 0 := rfl
    have hx1 : vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 1 =
        coast.r t 1 - hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf) 1 := rfl
    have hx2 : vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 2 =
        coast.r t 2 - hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf) 2 := rfl
    have hy0 : vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 =
        coast.v t 0 - hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf) 0 := rfl
    have hy1 : vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 =
        coast.v t 1 - hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf) 1 := rfl
    have hy2 : vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2 =
        coast.v t 2 - hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf) 2 := rfl
    have hacc0 : hcwAccel p.n (coast.r t) (coast.v t) 0 -
        hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 =
        3 * p.n ^ 2 * vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 +
        2 * p.n * vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 := by
      simp only [hcwAccel, hx0, hy1, Matrix.cons_val_zero]
      ring
    have hacc1 : hcwAccel p.n (coast.r t) (coast.v t) 1 -
        hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 =
        -2 * p.n * vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 := by
      simp only [hcwAccel, hy0, Matrix.cons_val_one, Matrix.cons_val_zero]
      ring
    have hacc2 : hcwAccel p.n (coast.r t) (coast.v t) 2 -
        hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2 =
        -p.n ^ 2 * vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 2 := by
      simp only [hcwAccel, hx2, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
      ring
    have hdW_eq : 2 * p.n ^ 2 * (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 *
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 +
          vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 1 *
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 +
          vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 2 *
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2) +
        2 * (vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 *
          ((hcwAccel p.n (coast.r t) (coast.v t) 0 + coast.u t 0 / coast.m t +
            coast.d_pert t 0) - hcwAccel p.n
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0) +
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 *
          ((hcwAccel p.n (coast.r t) (coast.v t) 1 + coast.u t 1 / coast.m t +
            coast.d_pert t 1) - hcwAccel p.n
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1) +
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2 *
          ((hcwAccel p.n (coast.r t) (coast.v t) 2 + coast.u t 2 / coast.m t +
            coast.d_pert t 2) - hcwAccel p.n
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2)) =
        8 * p.n ^ 2 * vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 *
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 +
        2 * p.n ^ 2 * vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 1 *
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 +
        2 * vecDot (vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)))
          (coast.d_pert t) := by
      rw [hu_i 0, hu_i 1, hu_i 2]
      simp only [zero_div, add_zero]
      have e0 : hcwAccel p.n (coast.r t) (coast.v t) 0 + coast.d_pert t 0 -
          hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 =
          (3 * p.n ^ 2 * vecSub (coast.r t)
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 +
          2 * p.n * vecSub (coast.v t)
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1) + coast.d_pert t 0 := by
        linarith [hacc0]
      have e1 : hcwAccel p.n (coast.r t) (coast.v t) 1 + coast.d_pert t 1 -
          hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 =
          (-2 * p.n * vecSub (coast.v t)
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0) + coast.d_pert t 1 := by
        linarith [hacc1]
      have e2 : hcwAccel p.n (coast.r t) (coast.v t) 2 + coast.d_pert t 2 -
          hcwAccel p.n (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2 =
          (-p.n ^ 2 * vecSub (coast.r t)
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 2) + coast.d_pert t 2 := by
        linarith [hacc2]
      rw [e0, e1, e2]
      simp only [vecDot]
      ring
    rw [hdW_eq]
    have hWexp : p.n ^ 2 * vecNormSq (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) +
          vecNormSq (vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf))) =
        p.n ^ 2 * (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 0 ^ 2 +
          vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 1 ^ 2 +
          vecSub (coast.r t) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) 2 ^ 2) +
          (vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 0 ^ 2 +
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 1 ^ 2 +
          vecSub (coast.v t) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)) 2 ^ 2) := by
      rw [aux_44_vecNormSq_expand, aux_44_vecNormSq_expand]
    have hpert : 2 * vecDot (vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf))) (coast.d_pert t) ≤
        2 * p.δ_pert * Real.sqrt (p.n ^ 2 * vecNormSq (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) +
          vecNormSq (vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)))) := by
      have h1 := aux_45_vecDot_le_norm_mul (vecSub (coast.v t)
        (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf))) (coast.d_pert t)
      have h2 : vecNorm (vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf))) ≤
          Real.sqrt (p.n ^ 2 * vecNormSq (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) +
          vecNormSq (vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)))) := by
        rw [aux_45_vecNorm_eq_sqrt]
        apply Real.sqrt_le_sqrt
        have hnn : 0 ≤ p.n ^ 2 * vecNormSq (vecSub (coast.r t)
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) :=
          mul_nonneg (sq_nonneg p.n) (aux_45_vecNormSq_nonneg _)
        linarith
      have h3 : vecNorm (coast.d_pert t) ≤ p.δ_pert := hd_le
      have hmul : vecNorm (vecSub (coast.v t)
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf))) *
            vecNorm (coast.d_pert t) ≤
          Real.sqrt (p.n ^ 2 * vecNormSq (vecSub (coast.r t)
            (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) +
            vecNormSq (vecSub (coast.v t)
            (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf)))) * p.δ_pert :=
        mul_le_mul h2 h3 (aux_45_vecNorm_nonneg _) (Real.sqrt_nonneg _)
      nlinarith [h1, hmul]
    rw [hWexp] at hpert ⊢
    exact aux_44_alg_bound p.n p.δ_pert _ _ _ _ _ _ _ p.hn.le hpert

private lemma aux_44_target2_part1_tube (p : OrbitalParams) (T tf : ℝ) (tr coast : RelTraj T)
    (htf0 : 0 ≤ tf) (htf : tf ≤ T)
    (hcoast : IsCoastingFrom p T tf tr coast) :
    ∀ t ∈ Set.Icc tf T, vecNorm (vecSub (coast.r t)
      (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) ≤
      hcwPertTube p.n p.δ_pert (t - tf) := by
  intro t ht
  have hcoast2 := hcoast
  obtain ⟨_hcs, hr0, hv0, _hm0, _hu0⟩ := hcoast
  set W : ℝ → ℝ := fun s => p.n ^ 2 * vecNormSq (vecSub (coast.r s)
    (hcwCoastPos p.n (tr.r tf) (tr.v tf) (s - tf))) +
    vecNormSq (vecSub (coast.v s)
    (hcwCoastVel p.n (tr.r tf) (tr.v tf) (s - tf))) with hWdef
  have h0 : W tf = 0 := by
    have hz := aux_45_hcwCoast_zero p.n (tr.r tf) (tr.v tf)
    have hr_eq : vecSub (coast.r tf) (hcwCoastPos p.n (tr.r tf) (tr.v tf) (tf - tf)) =
        vecZero := by
      funext i
      simp only [vecSub, vecZero, sub_self, hz.1, hr0]
    have hv_eq : vecSub (coast.v tf) (hcwCoastVel p.n (tr.r tf) (tr.v tf) (tf - tf)) =
        vecZero := by
      funext i
      simp only [vecSub, vecZero, sub_self, hz.2, hv0]
    simp only [hWdef, hr_eq, hv_eq, vecNormSq, vecDot, vecZero, mul_zero, add_zero]
  have hnn : ∀ s ∈ Set.Icc tf T, 0 ≤ W s := by
    intro s _hs
    simp only [hWdef]
    exact add_nonneg (mul_nonneg (sq_nonneg p.n) (aux_45_vecNormSq_nonneg _))
      (aux_45_vecNormSq_nonneg _)
  have hd : ∀ s ∈ Set.Icc tf T, ∃ dW, HasDerivAt W dW s ∧
      dW ≤ 4 * p.n * W s + 2 * p.δ_pert * Real.sqrt (W s) := by
    intro s hs
    obtain ⟨dW, hdW, hle⟩ := aux_44_lyapunov_deriv_le p T tf tr coast htf0 htf hcoast2 s hs
    exact ⟨dW, hdW, hle⟩
  have hgron := aux_42_gronwall_sqrt_1d tf T p.n p.δ_pert W htf p.hn p.hδ h0 hnn hd t ht
  have hle1 : p.n * vecNorm (vecSub (coast.r t)
      (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) ≤ Real.sqrt (W t) := by
    have hsq : (p.n * vecNorm (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)))) ^ 2 ≤ W t := by
      have hnormsq : vecNorm (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) ^ 2 =
          vecNormSq (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) := by
        rw [aux_45_vecNorm_eq_sqrt, Real.sq_sqrt (aux_45_vecNormSq_nonneg _)]
      have hnn2 : 0 ≤ vecNormSq (vecSub (coast.v t)
          (hcwCoastVel p.n (tr.r tf) (tr.v tf) (t - tf))) :=
        aux_45_vecNormSq_nonneg _
      simp only [hWdef]
      nlinarith [hnormsq, hnn2]
    have hnonneg : 0 ≤ p.n * vecNorm (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) :=
      mul_nonneg p.hn.le (aux_45_vecNorm_nonneg _)
    calc p.n * vecNorm (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)))
        = Real.sqrt ((p.n * vecNorm (vecSub (coast.r t)
          (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)))) ^ 2) := by
          rw [Real.sqrt_sq hnonneg]
      _ ≤ Real.sqrt (W t) := Real.sqrt_le_sqrt hsq
  have htube_eq : p.n * hcwPertTube p.n p.δ_pert (t - tf) =
      (p.δ_pert / (2 * p.n)) * (Real.exp (2 * p.n * (t - tf)) - 1) := by
    simp only [hcwPertTube]
    field_simp
  have hle2 : p.n * vecNorm (vecSub (coast.r t)
      (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) ≤
      p.n * hcwPertTube p.n p.δ_pert (t - tf) := by
    rw [htube_eq]
    exact le_trans hle1 hgron
  exact le_of_mul_le_mul_left hle2 p.hn

private lemma aux_44_target2_part2_drift_safe (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T tf : ℝ)
    (r_deb : ℝ → Vec3) (tr coast : RelTraj T)
    (htf0 : 0 ≤ tf) (htf : tf ≤ T) (hR : 0 ≤ R_KOZ)
    (hcoast : IsCoastingFrom p T tf tr coast)
    (hbar : SatisfiesDriftBarrier p K R_KOZ T r_deb tf (tr.r tf) (tr.v tf)) :
    ∀ t ∈ Set.Icc tf T, InKOZSafe K R_KOZ (coast.r t) (r_deb t) := by
  intro t ht
  have htube := aux_44_target2_part1_tube p T tf tr coast htf0 htf hcoast t ht
  have hbar_t := hbar t ht
  have hlam : 0 ≤ K.lamMax := le_trans K.hLamMinPos.le K.hLamOrder
  have htri := aux_39_kozDist_sub_le_uncond K
    (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf)) (coast.r t) (r_deb t)
    K.hSpecUpper hlam
  have hnorm_eq : vecNorm (vecSub (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))
      (coast.r t)) =
      vecNorm (vecSub (coast.r t)
      (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) := by
    simp only [vecNorm, vecNormSq, vecDot, vecSub]
    congr 1
    ring
  have hsqrt_nonneg : 0 ≤ Real.sqrt K.lamMax := Real.sqrt_nonneg _
  have hdist_ge : R_KOZ ≤ kozDist K (coast.r t) (r_deb t) := by
    have hmul : Real.sqrt K.lamMax * vecNorm (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r tf) (tr.v tf) (t - tf))) ≤
        Real.sqrt K.lamMax * hcwPertTube p.n p.δ_pert (t - tf) :=
      mul_le_mul_of_nonneg_left htube hsqrt_nonneg
    nlinarith [htri, hbar_t, hmul, hnorm_eq]
  have hquad_nonneg : 0 ≤ kozQuad K.P (vecSub (coast.r t) (r_deb t)) := by
    have h1 := K.hSpecLower (vecSub (coast.r t) (r_deb t))
    have h2 : 0 ≤ K.lamMin * vecNormSq (vecSub (coast.r t) (r_deb t)) :=
      mul_nonneg K.hLamMinPos.le (aux_45_vecNormSq_nonneg _)
    linarith
  have hdist_sq : (kozDist K (coast.r t) (r_deb t)) ^ 2 =
      kozQuad K.P (vecSub (coast.r t) (r_deb t)) := by
    simp only [kozDist]
    rw [Real.sq_sqrt hquad_nonneg]
  show R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (coast.r t) (r_deb t))
  rw [← hdist_sq]
  exact pow_le_pow_left₀ hR hdist_ge 2

private lemma aux_44_target2_part4_witness :
    ∃ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T t_f : ℝ) (r_deb : ℝ → Vec3)
      (tr coast : RelTraj T),
      0 < R_KOZ ∧ 0 < T ∧ 0 ≤ t_f ∧ t_f ≤ T ∧ SatisfiesPerturbedHCW p T tr ∧
      IsCoastingFrom p T t_f tr coast ∧
      (∀ t ∈ Set.Icc 0 T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) ∧
      ∃ t_hit ∈ Set.Icc t_f T, ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit) := by
  have hquad1 : ∀ d : Vec3, kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ) d = vecNormSq d := by
    intro d
    simp only [kozQuad, Matrix.one_mulVec, vecNormSq]
  refine ⟨⟨1, 10, 10, 0, by norm_num, by norm_num, by norm_num, by norm_num⟩,
    ⟨1, 1, 1, by simp [Matrix.IsSymm], by norm_num, by norm_num, ?_, ?_⟩,
    1, 2, 0, fun _ => vecZero,
    ⟨fun _ => ![0, 0, 2], fun _ => vecZero, fun t => Real.exp (-t / 5),
      fun t => ![0, 0, 2 * Real.exp (-t / 5)], fun _ => vecZero⟩,
    ⟨fun t => ![0, 0, 2 * Real.cos t], fun t => ![0, 0, -2 * Real.sin t],
      fun _ => 1, fun _ => vecZero, fun _ => vecZero⟩,
    by norm_num, by norm_num, by norm_num, by norm_num, ?_, ?_, ?_, ?_⟩
  · intro d
    rw [hquad1 d]
    simp
  · intro d
    rw [hquad1 d]
    simp
  · intro t ht
    have hexp_pos : 0 < Real.exp (-t / 5) := Real.exp_pos _
    have hnorm_u : vecNorm (![0, 0, 2 * Real.exp (-t / 5)] : Vec3) =
        2 * Real.exp (-t / 5) := by
      have h1 : vecNormSq (![0, 0, 2 * Real.exp (-t / 5)] : Vec3) =
          (2 * Real.exp (-t / 5)) ^ 2 := by
        simp [vecNormSq, vecDot, pow_two]
      simp [vecNorm, h1, Real.sqrt_sq (show (0 : ℝ) ≤ 2 * Real.exp (-t / 5) by positivity)]
    refine ⟨hexp_pos, ?_, ?_, ?_, ?_, ?_⟩
    · intro i
      fin_cases i
      · simpa [vecZero] using hasDerivAt_const t (0 : ℝ)
      · simpa [vecZero] using hasDerivAt_const t (0 : ℝ)
      · simpa [vecZero] using hasDerivAt_const t (2 : ℝ)
    · intro i
      fin_cases i
      · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
      · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
      · have hexp_ne : Real.exp (-t / 5) ≠ 0 := Real.exp_ne_zero _
        have h2 : (2 * Real.exp (-t / 5)) / Real.exp (-t / 5) = 2 := by
          field_simp
        simpa [hcwAccel, vecZero, h2] using hasDerivAt_const t (0 : ℝ)
    · have hder : HasDerivAt (fun s : ℝ => Real.exp (-s / 5))
          (Real.exp (-t / 5) * (-1 / 5)) t := by
        have h1 : HasDerivAt (fun s : ℝ => -s / 5) (-1 / 5) t := by
          simpa using (hasDerivAt_id t).neg.div_const 5
        simpa using h1.exp
      have hgoal : HasDerivAt (fun s : ℝ => Real.exp (-s / 5))
          (-vecNorm (![0, 0, 2 * Real.exp (-t / 5)] : Vec3) / 10) t := by
        rw [hnorm_u]
        convert hder using 1
        field_simp
        ring
      exact hgoal
    · rw [hnorm_u]
      have hexp_le : Real.exp (-t / 5) ≤ 1 := by
        rw [← Real.exp_zero]
        apply Real.exp_le_exp.mpr
        linarith [ht.1]
      linarith
    · simp [vecNorm, vecNormSq, vecDot, vecZero]
  · refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro t ht
      have hcos : HasDerivAt (fun s : ℝ => Real.cos s) (-Real.sin t) t :=
        Real.hasDerivAt_cos t
      have hsin : HasDerivAt (fun s : ℝ => Real.sin s) (Real.cos t) t :=
        Real.hasDerivAt_sin t
      refine ⟨by norm_num, ?_, ?_, ?_, ?_, ?_⟩
      · intro i
        fin_cases i
        · simpa using hasDerivAt_const t (0 : ℝ)
        · simpa using hasDerivAt_const t (0 : ℝ)
        · have h2 := hcos.const_mul 2
          simpa using h2
      · intro i
        fin_cases i
        · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
        · simpa [hcwAccel, vecZero] using hasDerivAt_const t (0 : ℝ)
        · have h2 := hsin.const_mul (-2)
          simpa [hcwAccel, vecZero] using h2
      · simpa [vecNorm, vecNormSq, vecDot, vecZero] using hasDerivAt_const t (1 : ℝ)
      · simp [vecNorm, vecNormSq, vecDot, vecZero]
      · simp [vecNorm, vecNormSq, vecDot, vecZero]
    · funext i
      fin_cases i <;> simp
    · funext i
      fin_cases i <;> simp [vecZero]
    · simp
    · intro t _ht
      rfl
  · intro t _ht
    show (1 : ℝ) ^ 2 ≤ kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ)
      (vecSub (![0, 0, 2] : Vec3) vecZero)
    rw [hquad1]
    norm_num [vecNormSq, vecDot, vecSub, vecZero, pow_two]
  · refine ⟨Real.pi / 2, ⟨by linarith [Real.pi_pos], by linarith [Real.pi_lt_four]⟩, ?_⟩
    show ¬ (1 : ℝ) ^ 2 ≤ kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ)
      (vecSub (![0, 0, 2 * Real.cos (Real.pi / 2)] : Vec3) vecZero)
    rw [hquad1]
    norm_num [vecNormSq, vecDot, vecSub, vecZero, Real.cos_pi_div_two]

private lemma aux_46_t3_part3 :
    ∃ (K : KOZMatrix) (R_KOZ : ℝ) (r_deb : Vec3) (r_left r_right : ℝ → Vec3) (α c₁ : ℝ),
      0 < R_KOZ ∧ 1 < α ∧ c₁ < 0 ∧
        ContinuousOn r_left (Set.Icc (0 : ℝ) 1) ∧
        ContinuousOn r_right (Set.Icc (0 : ℝ) 1) ∧
        r_left 0 = r_right 0 ∧
        r_left 1 = r_right 1 ∧
        (∀ t ∈ Set.Icc (0 : ℝ) 1, InKOZSafe K R_KOZ (r_left t) r_deb) ∧
        (∀ t ∈ Set.Icc (0 : ℝ) 1, InKOZSafe K R_KOZ (r_right t) r_deb) ∧
        vecNormSq (vecSub (r_left (1 / 2)) r_deb) = vecNormSq (vecSub (r_right (1 / 2)) r_deb) ∧
        (r_left (1 / 2) 1 - r_deb 1 < 0 ∧ 0 < r_right (1 / 2) 1 - r_deb 1) ∧
        ¬InKOZSafe K R_KOZ (vecScale (1 / 2) (vecAdd (r_left (1 / 2)) (r_right (1 / 2)))) r_deb ∧
        0 < camAnisoCost α c₁ (r_left (1 / 2)) ∧
        camAnisoCost α c₁ (r_left (1 / 2)) < camAnisoCost α c₁ (r_right (1 / 2)) := by
  have hq_one : ∀ v : Vec3, kozQuad (1 : Matrix (Fin 3) (Fin 3) ℝ) v = vecNormSq v := by
    intro v
    simp only [kozQuad, Matrix.one_mulVec]
    rfl
  have hns : ∀ a b c : ℝ, vecNormSq ![a, b, c] = a ^ 2 + b ^ 2 + c ^ 2 := by
    intro a b c
    simp [vecNormSq, vecDot]
    ring
  have hsubL : ∀ t : ℝ, vecSub ![4 * t - 2, -4 * t * (1 - t), 0] vecZero =
      ![4 * t - 2, -4 * t * (1 - t), 0] := by
    intro t
    funext i
    fin_cases i <;> simp [vecSub, vecZero]
  have hsubR : ∀ t : ℝ, vecSub ![4 * t - 2, 4 * t * (1 - t), 0] vecZero =
      ![4 * t - 2, 4 * t * (1 - t), 0] := by
    intro t
    funext i
    fin_cases i <;> simp [vecSub, vecZero]
  refine ⟨⟨1, 1, 1, ?_, ?_, ?_, ?_, ?_⟩, 1, vecZero,
    fun t => ![4 * t - 2, -4 * t * (1 - t), 0],
    fun t => ![4 * t - 2, 4 * t * (1 - t), 0], 3, -(1 / 2 : ℝ),
    by norm_num, by norm_num, by norm_num,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [Matrix.IsSymm]
  · norm_num
  · norm_num
  · intro v
    rw [hq_one]
    simp
  · intro v
    rw [hq_one]
    simp
  · refine continuousOn_pi.mpr fun i => ?_
    fin_cases i <;> dsimp only <;> fun_prop
  · refine continuousOn_pi.mpr fun i => ?_
    fin_cases i <;> dsimp only <;> fun_prop
  · funext i
    fin_cases i <;> norm_num
  · funext i
    fin_cases i <;> norm_num
  · intro t _ht
    unfold InKOZSafe
    rw [hsubL t, hq_one, hns]
    have hsq : (4 * t - 2) ^ 2 + (-4 * t * (1 - t)) ^ 2 + 0 ^ 2 =
        (1 + (2 * t - 1) ^ 2) ^ 2 := by ring
    rw [hsq]
    nlinarith [sq_nonneg (2 * t - 1)]
  · intro t _ht
    unfold InKOZSafe
    rw [hsubR t, hq_one, hns]
    have hsq : (4 * t - 2) ^ 2 + (4 * t * (1 - t)) ^ 2 + 0 ^ 2 =
        (1 + (2 * t - 1) ^ 2) ^ 2 := by ring
    rw [hsq]
    nlinarith [sq_nonneg (2 * t - 1)]
  · rw [hsubL, hsubR, hns, hns]
    norm_num
  · constructor
    · simp only [vecZero]
      norm_num
    · simp only [vecZero]
      norm_num
  · unfold InKOZSafe
    have hmid : vecScale (1 / 2 : ℝ)
        (vecAdd ![4 * (1 / 2 : ℝ) - 2, -4 * (1 / 2 : ℝ) * (1 - 1 / 2), 0]
          ![4 * (1 / 2 : ℝ) - 2, 4 * (1 / 2 : ℝ) * (1 - 1 / 2), 0]) = ![0, 0, 0] := by
      funext i
      fin_cases i <;> simp only [vecAdd, vecScale] <;> norm_num
    rw [hmid]
    have hz : vecSub ![0, 0, 0] vecZero = ![0, 0, 0] := by
      funext i
      fin_cases i <;> simp [vecSub, vecZero]
    rw [hz, hq_one, hns]
    norm_num
  · simp only [camAnisoCost]
    norm_num
  · simp only [camAnisoCost]
    norm_num

private lemma aux_47_target2_exact :
    (∀ (p : OrbitalParams) (T t_f : ℝ) (tr coast : RelTraj T),
      0 ≤ t_f → t_f ≤ T → IsCoastingFrom p T t_f tr coast →
      ∀ t ∈ Set.Icc t_f T, vecNorm (vecSub (coast.r t)
        (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f))) ≤
        hcwPertTube p.n p.δ_pert (t - t_f)) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ t_commit T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ →
      0 < t_commit →
      t_commit ≤ T →
      (∀ t_f ∈ Set.Icc t_commit T, SatisfiesDriftBarrier p K R_KOZ T r_deb t_f (tr.r t_f) (tr.v t_f)) →
      ∀ t_f ∈ Set.Icc t_commit T, ∀ (coast : RelTraj T),
        IsCoastingFrom p T t_f tr coast → ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (coast.r t) (r_deb t)) ∧
    (∀ (K : KOZMatrix) (R_KOZ t_f T α : ℝ) (r r_deb : ℝ → Vec3),
      t_f ≤ T → InKOZSafe K R_KOZ (r t_f) (r_deb t_f) →
      (∀ t ∈ Set.Icc t_f T, ∃ dh,
        HasDerivAt (fun s => kozQuad K.P (vecSub (r s) (r_deb s)) - R_KOZ ^ 2) dh t ∧
        0 ≤ dh + α * (kozQuad K.P (vecSub (r t) (r_deb t)) - R_KOZ ^ 2)) →
      ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (r t) (r_deb t)) ∧
    (∃ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (tr coast : RelTraj T) (t_f t_hit : ℝ),
      0 < R_KOZ ∧ 0 < T ∧ t_f ∈ Set.Icc 0 T ∧ t_hit ∈ Set.Icc t_f T ∧
      SatisfiesPerturbedHCW p T tr ∧
      (∀ t ∈ Set.Icc 0 T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) ∧
      IsCoastingFrom p T t_f tr coast ∧ ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro p T t_f tr coast h0 hT hcoast
    exact aux_44_target2_part1_tube p T t_f tr coast h0 hT hcoast
  · intro p K R_KOZ t_commit T r_deb tr hR htc _htcT hbar t_f ht_f coast hcoast
    exact aux_44_target2_part2_drift_safe p K R_KOZ T t_f r_deb tr coast (le_trans (le_of_lt htc) ht_f.1) ht_f.2 hR hcoast (hbar t_f ht_f)
  · intro K R_KOZ t_f T al r r_deb htf hsafe hder t ht
    have h0 : 0 ≤ kozQuad K.P (vecSub (r t_f) (r_deb t_f)) - R_KOZ ^ 2 := sub_nonneg.mpr hsafe
    have hres := aux_45_target2_part3_cbf t_f T htf al (fun s => kozQuad K.P (vecSub (r s) (r_deb s)) - R_KOZ ^ 2) h0 hder t ht
    exact sub_nonneg.mp hres
  · rcases aux_44_target2_part4_witness with ⟨p, K, R_KOZ, T, t_f, r_deb, tr, coast, hR, hT, htf0, htfT, hsat, hcoast, hsafe, t_hit, hthit, hhit⟩
    exact ⟨p, K, R_KOZ, T, r_deb, tr, coast, t_f, t_hit, hR, hT, ⟨htf0, htfT⟩, hthit, hsat, hsafe, hcoast, hhit⟩

private lemma aux_48_hcw_coast_zero (n : ℝ) (r₀ v₀ : Vec3) :
    hcwCoastPos n r₀ v₀ 0 = r₀ ∧ hcwCoastVel n r₀ v₀ 0 = v₀ :=
  aux_45_hcwCoast_zero n r₀ v₀

private lemma aux_48_hcw_coast_deriv (n : ℝ) (hn : 0 < n) (r₀ v₀ : Vec3) (t_f t : ℝ) :
    (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastPos n r₀ v₀ (s - t_f) i)
      (hcwCoastVel n r₀ v₀ (t - t_f) i) t) ∧
    (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastVel n r₀ v₀ (s - t_f) i)
      (hcwAccel n (hcwCoastPos n r₀ v₀ (t - t_f)) (hcwCoastVel n r₀ v₀ (t - t_f)) i) t) :=
  aux_39_hcwCoast_hasDerivAt n hn r₀ v₀ t_f t

private lemma aux_48_t3_part1_exact :
    ∀ (p_v : Vec3) (p_m m v_e T_min T_max : ℝ) (u_star : Vec3) (Γ_star : ℝ),
      0 < m →
        0 < v_e →
          0 < T_min →
            T_min ≤ T_max →
              p_v ≠ vecZero →
                IsRelaxedHamiltonianMax p_v p_m m v_e T_min T_max u_star Γ_star →
                  u_star = vecScale (Γ_star / vecNorm p_v) p_v ∧
                    vecNorm u_star = Γ_star ∧
                      T_min ≤ vecNorm u_star ∧
                        vecNorm u_star ≤ T_max ∧
                          (0 < switchingFunction p_v p_m m v_e → Γ_star = T_max) ∧
                            (switchingFunction p_v p_m m v_e < 0 → Γ_star = T_min) := by
    intro p_v p_m m v_e T_min T_max u_star Γ_star hm hve hTmin hTle hpv hmax
    obtain ⟨hule, hΓmin, hΓmax, hmax'⟩ := hmax
    have hΓpos : 0 < Γ_star := lt_of_lt_of_le hTmin hΓmin
    have hTmaxpos : 0 < T_max := lt_of_lt_of_le hTmin hTle
    have hdot_scale : ∀ (a : ℝ) (u v : Vec3), vecDot u (vecScale a v) = a * vecDot u v := by
      intro a u v
      simp [vecDot, vecScale]
      ring
    have hdot_comm : ∀ u v : Vec3, vecDot u v = vecDot v u := by
      intro u v
      simp [vecDot]
      ring
    have hdot_self : ∀ v : Vec3, vecDot v v = vecNormSq v := by
      intro v
      simp [vecDot, vecNormSq]
    have hns_scale : ∀ (a : ℝ) (v : Vec3), vecNormSq (vecScale a v) = a ^ 2 * vecNormSq v := by
      intro a v
      rw [aux_44_vecNormSq_expand, aux_44_vecNormSq_expand]
      simp [vecScale]
      ring
    have hnorm_scale : ∀ (a : ℝ) (v : Vec3), vecNorm (vecScale a v) = |a| * vecNorm v := by
      intro a v
      rw [aux_45_vecNorm_eq_sqrt, aux_45_vecNorm_eq_sqrt, hns_scale, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]
    have hns_p : vecNormSq p_v = (vecNorm p_v) ^ 2 := by
      rw [aux_45_vecNorm_eq_sqrt, Real.sq_sqrt (aux_45_vecNormSq_nonneg _)]
    have hnormp_pos : 0 < vecNorm p_v := by
      rw [aux_45_vecNorm_eq_sqrt]
      apply Real.sqrt_pos.mpr
      by_contra hcon
      have hcon2 : vecNormSq p_v ≤ 0 := le_of_not_gt hcon
      have hzero : vecNormSq p_v = 0 := le_antisymm hcon2 (aux_45_vecNormSq_nonneg _)
      rw [aux_44_vecNormSq_expand] at hzero
      have h0 : p_v 0 = 0 := by nlinarith [sq_nonneg (p_v 0), sq_nonneg (p_v 1), sq_nonneg (p_v 2)]
      have h1 : p_v 1 = 0 := by nlinarith [sq_nonneg (p_v 0), sq_nonneg (p_v 1), sq_nonneg (p_v 2)]
      have h2 : p_v 2 = 0 := by nlinarith [sq_nonneg (p_v 0), sq_nonneg (p_v 1), sq_nonneg (p_v 2)]
      apply hpv
      funext i
      fin_cases i <;> simp [vecZero, h0, h1, h2]
    have hHscale : ∀ Γ : ℝ, relaxedControlHamiltonian p_v p_m m v_e (vecScale (Γ / vecNorm p_v) p_v) Γ = Γ * switchingFunction p_v p_m m v_e := by
      intro Γ
      unfold relaxedControlHamiltonian switchingFunction
      rw [hdot_scale, hdot_scale, hdot_self, hns_p]
      field_simp [ne_of_gt hm, ne_of_gt hve, ne_of_gt hnormp_pos]
    have hHstar : relaxedControlHamiltonian p_v p_m m v_e u_star Γ_star = (1 / m) * vecDot p_v u_star - p_m * (Γ_star / v_e) := by
      unfold relaxedControlHamiltonian
      rw [hdot_scale]
    have hnorm_c : ∀ Γ : ℝ, 0 ≤ Γ → vecNorm (vecScale (Γ / vecNorm p_v) p_v) = Γ := by
      intro Γ hΓ
      rw [hnorm_scale, abs_of_nonneg (div_nonneg hΓ (le_of_lt hnormp_pos))]
      field_simp [ne_of_gt hnormp_pos]
    have hle1 : Γ_star * switchingFunction p_v p_m m v_e ≤ relaxedControlHamiltonian p_v p_m m v_e u_star Γ_star := by
      have h := hmax' (vecScale (Γ_star / vecNorm p_v) p_v) Γ_star (le_of_eq (hnorm_c Γ_star (le_of_lt hΓpos))) hΓmin hΓmax
      rwa [hHscale Γ_star] at h
    have hdot_le : vecDot p_v u_star ≤ vecNorm p_v * Γ_star := by
      calc vecDot p_v u_star ≤ vecNorm p_v * vecNorm u_star := aux_45_vecDot_le_norm_mul _ _
        _ ≤ vecNorm p_v * Γ_star := mul_le_mul_of_nonneg_left hule (le_of_lt hnormp_pos)
    have h3 : Γ_star * (vecNorm p_v / m - p_m / v_e) = (1 / m) * (vecNorm p_v * Γ_star) - p_m * (Γ_star / v_e) := by ring
    have hle2 : relaxedControlHamiltonian p_v p_m m v_e u_star Γ_star ≤ Γ_star * switchingFunction p_v p_m m v_e := by
      rw [hHstar]
      unfold switchingFunction
      have h1 : (1 / m) * vecDot p_v u_star ≤ (1 / m) * (vecNorm p_v * Γ_star) :=
        mul_le_mul_of_nonneg_left hdot_le (by positivity)
      linarith [h1, h3]
    have hHeq : relaxedControlHamiltonian p_v p_m m v_e u_star Γ_star = Γ_star * switchingFunction p_v p_m m v_e := le_antisymm hle2 hle1
    have hdot_eq : vecDot p_v u_star = vecNorm p_v * Γ_star := by
      rw [hHstar] at hHeq
      unfold switchingFunction at hHeq
      have hcancel : (1 / m) * vecDot p_v u_star = (1 / m) * (vecNorm p_v * Γ_star) := by linarith [hHeq, h3]
      exact mul_left_cancel₀ (one_div_ne_zero (ne_of_gt hm)) hcancel
    have hnorm_u : vecNorm u_star = Γ_star := by
      have h1 : vecNorm p_v * Γ_star ≤ vecNorm p_v * vecNorm u_star := by
        rw [← hdot_eq]
        exact aux_45_vecDot_le_norm_mul _ _
      have h2 : Γ_star ≤ vecNorm u_star := le_of_mul_le_mul_left h1 hnormp_pos
      exact le_antisymm hule h2
    have hns_u : vecNormSq u_star = Γ_star ^ 2 := by
      have h1 : (vecNorm u_star) ^ 2 = vecNormSq u_star := by
        rw [aux_45_vecNorm_eq_sqrt, Real.sq_sqrt (aux_45_vecNormSq_nonneg _)]
      rw [hnorm_u] at h1
      exact h1.symm
    have hsub_zero : vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v) = vecZero := by
      have hexpand : vecNormSq (vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) = vecNormSq u_star - 2 * vecDot u_star (vecScale (Γ_star / vecNorm p_v) p_v) + vecNormSq (vecScale (Γ_star / vecNorm p_v) p_v) := by
        rw [aux_44_vecNormSq_expand, aux_44_vecNormSq_expand, aux_44_vecNormSq_expand]
        simp [vecSub, vecScale, vecDot]
        ring
      have hdot2 : vecDot u_star (vecScale (Γ_star / vecNorm p_v) p_v) = Γ_star ^ 2 := by
        rw [hdot_scale, hdot_comm u_star p_v, hdot_eq]
        field_simp [ne_of_gt hnormp_pos]
      have hns_c : vecNormSq (vecScale (Γ_star / vecNorm p_v) p_v) = Γ_star ^ 2 := by
        rw [hns_scale, hns_p]
        field_simp [ne_of_gt hnormp_pos]
      have hzero : vecNormSq (vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) = 0 := by
        rw [hexpand, hns_u, hdot2, hns_c]
        ring
      rw [aux_44_vecNormSq_expand] at hzero
      have h0 : (vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 0 = 0 := by
        nlinarith [sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 0), sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 1), sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 2)]
      have h1 : (vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 1 = 0 := by
        nlinarith [sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 0), sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 1), sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 2)]
      have h2 : (vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 2 = 0 := by
        nlinarith [sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 0), sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 1), sq_nonneg ((vecSub u_star (vecScale (Γ_star / vecNorm p_v) p_v)) 2)]
      funext i
      fin_cases i <;> simp [vecZero, h0, h1, h2]
    have hu_eq : u_star = vecScale (Γ_star / vecNorm p_v) p_v := by
      funext i
      have hi := congrFun hsub_zero i
      simp [vecSub, vecZero] at hi
      linarith
    refine ⟨hu_eq, hnorm_u, ?_, ?_, ?_, ?_⟩
    · rw [hnorm_u]; exact hΓmin
    · rw [hnorm_u]; exact hΓmax
    · intro hsw
      have h := hmax' (vecScale (T_max / vecNorm p_v) p_v) T_max (le_of_eq (hnorm_c T_max (le_of_lt hTmaxpos))) hTle le_rfl
      rw [hHscale T_max, hHeq] at h
      have hle2 : T_max ≤ Γ_star := le_of_mul_le_mul_right h hsw
      exact le_antisymm hΓmax hle2
    · intro hsw
      have h := hmax' (vecScale (T_min / vecNorm p_v) p_v) T_min (le_of_eq (hnorm_c T_min (le_of_lt hTmin))) le_rfl hTle
      rw [hHscale T_min, hHeq] at h
      have hle2 : Γ_star ≤ T_min := by
        by_contra hcon
        have hgt : T_min < Γ_star := lt_of_not_ge hcon
        have hlt : Γ_star * switchingFunction p_v p_m m v_e < T_min * switchingFunction p_v p_m m v_e :=
          mul_lt_mul_of_neg_right hgt hsw
        exact absurd hlt (not_lt.mpr h)
      exact le_antisymm hle2 hΓmin

private lemma aux_48_t3_part2_exact :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3) (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3)
        (V : ℝ → Vec3 → Vec3 → ℝ → ℝ) (V_max_T : ℝ),
        0 ≤ T →
          IsDualHJBCertificate p K R_KOZ T r_deb V →
            (∀ (m_T : ℝ), 0 < m_T → m_T ≤ m₀ → V T r_T v_T m_T ≤ V_max_T) →
              ∀ (tr : RelTraj T),
                IsFeasibleCAMTraj p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T tr →
                  V 0 r₀ v₀ m₀ - V_max_T ≤ tr.m 0 - tr.m T := by
    intro p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T V V_max_T hT hcert hterm tr hfeas
    obtain ⟨hsat_tr, hr0, hv0, hm0eq, hrT, hvT, hsafe⟩ := hfeas
    have hmpos : ∀ t ∈ Set.Icc 0 T, 0 < tr.m t := fun t ht => (hsat_tr t ht).1
    have hm : ∀ t ∈ Set.Icc 0 T, HasDerivAt tr.m (-vecNorm (tr.u t) / p.v_e) t := fun t ht => (hsat_tr t ht).2.2.2.1
    have hve : 0 < p.v_e := by cases p; assumption
    have h0mem : (0 : ℝ) ∈ Set.Icc 0 T := by simp [hT]
    have hTmem : T ∈ Set.Icc 0 T := by simp [hT]
    have hψmono : MonotoneOn (fun t => V t (tr.r t) (tr.v t) (tr.m t) - tr.m t) (Set.Icc 0 T) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
      · intro t ht
        obtain ⟨dV, hdV, hdVge⟩ := hcert tr hsat_tr hsafe t ht
        exact (hdV.sub (hm t ht)).continuousAt.continuousWithinAt
      · intro t ht
        have htIcc : t ∈ Set.Icc 0 T := interior_subset ht
        obtain ⟨dV, hdV, hdVge⟩ := hcert tr hsat_tr hsafe t htIcc
        exact (hdV.sub (hm t htIcc)).differentiableAt.differentiableWithinAt
      · intro t ht
        have htIcc : t ∈ Set.Icc 0 T := interior_subset ht
        obtain ⟨dV, hdV, hdVge⟩ := hcert tr hsat_tr hsafe t htIcc
        have hderiv := hdV.sub (hm t htIcc)
        simp only [Pi.sub_def] at hderiv
        rw [hderiv.deriv]
        have heq : dV - (-vecNorm (tr.u t) / p.v_e) = dV + vecNorm (tr.u t) / p.v_e := by ring
        rw [heq]
        exact hdVge
    have hnegmono : MonotoneOn (fun t => -tr.m t) (Set.Icc 0 T) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
      · intro t ht
        exact (hm t ht).neg.continuousAt.continuousWithinAt
      · intro t ht
        have htIcc : t ∈ Set.Icc 0 T := interior_subset ht
        exact (hm t htIcc).neg.differentiableAt.differentiableWithinAt
      · intro t ht
        have htIcc : t ∈ Set.Icc 0 T := interior_subset ht
        have hderiv := (hm t htIcc).neg
        have hderiv_eq : deriv (fun t => -tr.m t) t = -(-vecNorm (tr.u t) / p.v_e) := hderiv.deriv
        rw [hderiv_eq, neg_div, neg_neg]
        exact div_nonneg (aux_45_vecNorm_nonneg _) (le_of_lt hve)
    have hψle := hψmono h0mem hTmem hT
    change V 0 (tr.r 0) (tr.v 0) (tr.m 0) - tr.m 0 ≤ V T (tr.r T) (tr.v T) (tr.m T) - tr.m T at hψle
    have hmle : tr.m T ≤ tr.m 0 := by
      have h := hnegmono h0mem hTmem hT
      change -tr.m 0 ≤ -tr.m T at h
      linarith
    have hmTpos : 0 < tr.m T := hmpos T hTmem
    have hm0le : tr.m T ≤ m₀ := by rw [← hm0eq]; exact hmle
    have hterm' : V T r_T v_T (tr.m T) ≤ V_max_T := hterm (tr.m T) hmTpos hm0le
    rw [hr0, hv0, hm0eq, hrT, hvT] at hψle
    linarith only [hψle, hterm', hm0eq]

private lemma aux_49_hcw_part1 :
    ∀ (n : ℝ) (r₀ v₀ : Vec3), 0 < n →
      hcwCoastPos n r₀ v₀ 0 = r₀ ∧ hcwCoastVel n r₀ v₀ 0 = v₀ ∧
        ∀ (τ : ℝ),
          (∀ (i : Fin 3), HasDerivAt (fun s => hcwCoastPos n r₀ v₀ s i) (hcwCoastVel n r₀ v₀ τ i) τ) ∧
            (∀ (i : Fin 3), HasDerivAt (fun s => hcwCoastVel n r₀ v₀ s i)
              (hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) i) τ) ∧
              hcwEnergy n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwEnergy n r₀ v₀ ∧
                hcwDriftRate n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwDriftRate n r₀ v₀ := by
  intro n r₀ v₀ hn
  obtain ⟨hz1, hz2⟩ := aux_48_hcw_coast_zero n r₀ v₀
  refine ⟨hz1, hz2, ?_⟩
  intro τ
  have hderiv := aux_48_hcw_coast_deriv n hn r₀ v₀ 0 τ
  have hpos : ∀ i : Fin 3, HasDerivAt (fun s => hcwCoastPos n r₀ v₀ s i) (hcwCoastVel n r₀ v₀ τ i) τ := by
    intro i
    simpa using hderiv.1 i
  have hvel : ∀ i : Fin 3, HasDerivAt (fun s => hcwCoastVel n r₀ v₀ s i)
      (hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) i) τ := by
    intro i
    simpa using hderiv.2 i
  refine ⟨hpos, hvel, ?_, ?_⟩
  · have hsc := Real.sin_sq_add_cos_sq (n * τ)
    have hc2 : Real.cos (n * τ) ^ 2 = 1 - Real.sin (n * τ) ^ 2 := by linarith [hsc]
    unfold hcwEnergy hcwCoastPos hcwCoastVel vecNormSq vecDot
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, Matrix.cons_val_two, Matrix.tail_cons]
    field_simp [ne_of_gt hn]
    ring_nf
    simp only [hc2]
    ring
  · unfold hcwDriftRate hcwCoastPos hcwCoastVel
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp
    ring

private lemma aux_49_tsiol_part :
    ∀ (p : OrbitalParams) (T : ℝ) (tr : RelTraj T),
      0 ≤ T → SatisfiesPerturbedHCW p T tr →
        ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
          let Δv := ∫ (t : ℝ) in 0..T, vecNorm (tr.u t) / tr.m t;
          tr.m T = tr.m 0 * Real.exp (-Δv / p.v_e) ∧
            tr.m 0 - tr.m T = tr.m 0 * (1 - Real.exp (-Δv / p.v_e)) ∧
              tr.m T ≤ tr.m 0 ∧ tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e := by
  intro p T tr hT hsat hcontu
  have hv_e_pos : 0 < p.v_e := by cases p; assumption
  have hm_deriv' : ∀ t ∈ Set.Icc 0 T, HasDerivAt tr.m (-vecNorm (tr.u t) / p.v_e) t :=
    fun t ht => (hsat t ht).2.2.2.1
  have hm_pos' : ∀ t ∈ Set.Icc 0 T, 0 < tr.m t := fun t ht => (hsat t ht).1
  have hu_le' : ∀ t ∈ Set.Icc 0 T, vecNorm (tr.u t) ≤ p.T_max :=
    fun t ht => (hsat t ht).2.2.2.2.1
  have hm_cont : ContinuousOn tr.m (Set.Icc 0 T) := by
    intro t ht
    exact (hm_deriv' t ht).continuousAt.continuousWithinAt
  have hint : IntervalIntegrable (fun t => vecNorm (tr.u t) / tr.m t) MeasureTheory.volume 0 T :=
    (hcontu.div hm_cont (fun t ht => ne_of_gt (hm_pos' t ht))).intervalIntegrable_of_Icc hT
  have hF : ∀ t ∈ Set.Icc 0 T, HasDerivAt (fun s => -p.v_e * Real.log (tr.m s)) (vecNorm (tr.u t) / tr.m t) t := by
    intro t ht
    have hlog := (hm_deriv' t ht).log (ne_of_gt (hm_pos' t ht))
    have hmul := hlog.const_mul (-p.v_e)
    convert hmul using 1
    field_simp [ne_of_gt hv_e_pos]
  have hInt : (∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) =
      -p.v_e * Real.log (tr.m T) - (-p.v_e * Real.log (tr.m 0)) :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun s => -p.v_e * Real.log (tr.m s))
      (f' := fun t => vecNorm (tr.u t) / tr.m t)
      (by rw [Set.uIcc_of_le hT]; exact hF) hint
  have hm0_pos : 0 < tr.m 0 := hm_pos' 0 ⟨le_refl 0, hT⟩
  have hmT_pos : 0 < tr.m T := hm_pos' T ⟨hT, le_refl T⟩
  have hΔv_eq : (∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e =
      Real.log (tr.m 0) - Real.log (tr.m T) := by
    rw [hInt]
    field_simp [ne_of_gt hv_e_pos]
    ring
  have hexp : Real.exp (-((∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e)) = tr.m T / tr.m 0 := by
    rw [hΔv_eq]
    have hneg : -(Real.log (tr.m 0) - Real.log (tr.m T)) = Real.log (tr.m T) - Real.log (tr.m 0) := by ring
    rw [hneg, Real.exp_sub, Real.exp_log hmT_pos, Real.exp_log hm0_pos]
  have hmT_eq : tr.m T = tr.m 0 * Real.exp (-((∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e)) := by
    rw [hexp]
    field_simp [ne_of_gt hm0_pos]
  have hg_deriv : ∀ t ∈ Set.Icc 0 T, HasDerivAt (fun s => tr.m s + (p.T_max / p.v_e) * s)
      ((p.T_max - vecNorm (tr.u t)) / p.v_e) t := by
    intro t ht
    have h1 := hm_deriv' t ht
    have h2 : HasDerivAt (fun s => (p.T_max / p.v_e) * s) (p.T_max / p.v_e) t := by
      simpa using (hasDerivAt_id t).const_mul (p.T_max / p.v_e)
    have h3 := h1.add h2
    convert h3 using 1
    ring
  have hg_cont : ContinuousOn (fun t => tr.m t + (p.T_max / p.v_e) * t) (Set.Icc 0 T) :=
    hm_cont.add (continuousOn_id.const_mul (p.T_max / p.v_e))
  have hg_diff : DifferentiableOn ℝ (fun t => tr.m t + (p.T_max / p.v_e) * t) (interior (Set.Icc 0 T)) := by
    intro t ht
    exact (hg_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
  have hg_nonneg : ∀ t ∈ interior (Set.Icc 0 T), 0 ≤ deriv (fun s => tr.m s + (p.T_max / p.v_e) * s) t := by
    intro t ht
    have htI : t ∈ Set.Icc 0 T := interior_subset ht
    rw [(hg_deriv t htI).deriv]
    exact div_nonneg (sub_nonneg.mpr (hu_le' t htI)) (le_of_lt hv_e_pos)
  have hm_diff : DifferentiableOn ℝ tr.m (interior (Set.Icc 0 T)) := by
    intro t ht
    exact (hm_deriv' t (interior_subset ht)).differentiableAt.differentiableWithinAt
  have hm_nonpos : ∀ t ∈ interior (Set.Icc 0 T), deriv tr.m t ≤ 0 := by
    intro t ht
    have htI : t ∈ Set.Icc 0 T := interior_subset ht
    rw [(hm_deriv' t htI).deriv]
    exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (aux_45_vecNorm_nonneg (tr.u t))) (le_of_lt hv_e_pos)
  have hmono := monotoneOn_of_deriv_nonneg (convex_Icc 0 T) hg_cont hg_diff hg_nonneg
  have hanti := antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hm_cont hm_diff hm_nonpos
  have hm_le : tr.m T ≤ tr.m 0 := hanti ⟨le_refl 0, hT⟩ ⟨hT, le_refl T⟩ hT
  have hg_le : tr.m 0 + (p.T_max / p.v_e) * 0 ≤ tr.m T + (p.T_max / p.v_e) * T :=
    hmono ⟨le_refl 0, hT⟩ ⟨hT, le_refl T⟩ hT
  have hbound : tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e := by
    have heq : (p.T_max / p.v_e) * T = p.T_max * T / p.v_e := by ring
    rw [heq] at hg_le
    simp only [mul_zero, add_zero] at hg_le
    linarith
  have hmT_eq' : tr.m T = tr.m 0 * Real.exp ((-(∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t)) / p.v_e) := by
    have harg : (-(∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t)) / p.v_e =
        -((∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t) / p.v_e) := by ring
    rw [harg]
    exact hmT_eq
  refine ⟨hmT_eq', ?_, hm_le, hbound⟩
  rw [hmT_eq']
  ring

private lemma aux_49_koz_part :
    ∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_deb : Vec3),
      0 < R_KOZ → ∃ r₁ r₂,
        InKOZSafe K R_KOZ r₁ r_deb ∧ InKOZSafe K R_KOZ r₂ r_deb ∧
          ¬InKOZSafe K R_KOZ (vecScale (1 / 2) (vecAdd r₁ r₂)) r_deb := by
  intro K R_KOZ r_deb hR
  have hlam_pos : 0 < K.lamMin := by cases K; assumption
  have hlower : ∀ v : Vec3, K.lamMin * vecNormSq v ≤ kozQuad K.P v := by cases K; assumption
  have hlam_ne : K.lamMin ≠ 0 := ne_of_gt hlam_pos
  set e0 : Vec3 := ![R_KOZ / Real.sqrt K.lamMin, 0, 0] with he0
  have hsq : (R_KOZ / Real.sqrt K.lamMin) * (R_KOZ / Real.sqrt K.lamMin) = R_KOZ ^ 2 / K.lamMin := by
    rw [div_mul_div_comm, ← pow_two (Real.sqrt K.lamMin), Real.sq_sqrt (le_of_lt hlam_pos), ← pow_two R_KOZ]
  have hnormSq_e0 : vecNormSq e0 = R_KOZ ^ 2 / K.lamMin := by
    simp only [vecNormSq, vecDot, he0, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    rw [hsq]
    simp
  have heq : K.lamMin * (R_KOZ ^ 2 / K.lamMin) = R_KOZ ^ 2 := by
    rw [mul_comm, div_mul_cancel₀ _ hlam_ne]
  have hsub1 : vecSub (vecAdd r_deb e0) r_deb = e0 := by
    funext i
    simp only [vecSub, vecAdd]
    ring
  have hsub2 : vecSub (vecSub r_deb e0) r_deb = vecScale (-1) e0 := by
    funext i
    simp only [vecSub, vecScale]
    ring
  have hnormSq_sub : vecNormSq (vecSub (vecSub r_deb e0) r_deb) = vecNormSq e0 := by
    rw [hsub2]
    simp only [vecNormSq, vecDot, vecScale]
    ring
  have hlow1 : R_KOZ ^ 2 ≤ kozQuad K.P e0 := by
    have h := hlower e0
    rw [hnormSq_e0, heq] at h
    exact h
  have hlow2 : R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (vecSub r_deb e0) r_deb) := by
    have h := hlower (vecSub (vecSub r_deb e0) r_deb)
    rw [hnormSq_sub, hnormSq_e0, heq] at h
    exact h
  have hmid : vecScale (1 / 2) (vecAdd (vecAdd r_deb e0) (vecSub r_deb e0)) = r_deb := by
    funext i
    simp only [vecScale, vecAdd, vecSub]
    ring
  have hsub_self : vecSub r_deb r_deb = vecZero := by
    funext i
    simp only [vecSub, vecZero]
    ring
  have hq0 : kozQuad K.P vecZero = 0 := by
    simp [kozQuad, vecZero, vecDot]
  refine ⟨vecAdd r_deb e0, vecSub r_deb e0, ?_, ?_, ?_⟩
  · show R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (vecAdd r_deb e0) r_deb)
    rw [hsub1]
    exact hlow1
  · show R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (vecSub r_deb e0) r_deb)
    exact hlow2
  · show ¬ R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (vecScale (1 / 2) (vecAdd (vecAdd r_deb e0) (vecSub r_deb e0))) r_deb)
    rw [hmid, hsub_self, hq0]
    have hpos : 0 < R_KOZ ^ 2 := pow_pos hR 2
    linarith

private lemma aux_78_hcwSpecNorm_nonneg (n τ : ℝ) (hn : 0 < n) :
    0 ≤ hcwSpecNorm n τ := by
  exact div_nonneg (Real.sqrt_nonneg _) hn.le

private lemma aux_78_hcwSpecNorm_pos (n τ : ℝ) (hn : 0 < n) (hτ : 0 < τ) :
    0 < hcwSpecNorm n τ := by
  unfold hcwSpecNorm
  set θ := n * τ
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  set det := a * d + b ^ 2
  have hθpos : 0 < θ := mul_pos hn hτ
  have htr_pos : 0 < tr := by
    by_contra hle
    push Not at hle
    have ha0 : a = 0 := by nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
    have hd0 : d = 0 := by nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
    have : θ = 0 := by linarith [ha0, hd0]
    linarith
  have hnum_pos : 0 < (tr + Real.sqrt (tr ^ 2 - 4 * det ^ 2)) / 2 := by
    have hsq := Real.sqrt_nonneg (tr ^ 2 - 4 * det ^ 2)
    linarith
  exact div_pos (Real.sqrt_pos.mpr hnum_pos) hn

private lemma aux_78_hcwSpecNorm_continuous (n : ℝ) : Continuous (hcwSpecNorm n) := by
  unfold hcwSpecNorm
  fun_prop

private lemma aux_78_hcw_sens_bound (n τ : ℝ) (hn : 0 < n) (w : Vec3) :
    vecNorm (hcwCoastPos n vecZero w τ) ≤ hcwSpecNorm n τ * vecNorm w := by
  set θ := n * τ
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set tr := a ^ 2 + 2 * b ^ 2 + d ^ 2
  set det := a * d + b ^ 2
  set disc := tr ^ 2 - 4 * det ^ 2
  set lam := (tr + Real.sqrt disc) / 2
  have hdisc_eq : disc = (a - d) ^ 2 * ((a + d) ^ 2 + 4 * b ^ 2) := by
    dsimp only [disc, tr, det]; ring
  have hdisc_nn : 0 ≤ disc := by
    rw [hdisc_eq]
    exact mul_nonneg (sq_nonneg _) (by nlinarith [sq_nonneg (a + d), sq_nonneg b])
  have hsqrt_sq : Real.sqrt disc ^ 2 = disc := Real.sq_sqrt hdisc_nn
  have hchar : lam ^ 2 - tr * lam + det ^ 2 = 0 := by
    dsimp only [lam]
    nlinarith [hsqrt_sq]
  have htr_nn : 0 ≤ tr := by
    dsimp only [tr]; nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
  have hlam_nn : 0 ≤ lam := by
    dsimp only [lam]; linarith [Real.sqrt_nonneg disc]
  set p := lam - (a ^ 2 + b ^ 2)
  set r := lam - (b ^ 2 + d ^ 2)
  set q := b * (a - d)
  have hpr_eq : p * r - q ^ 2 = 0 := by
    have h1 : p * r - q ^ 2 = lam ^ 2 - tr * lam + det ^ 2 := by
      dsimp only [p, r, q, tr, det]; ring
    rw [h1, hchar]
  have hpr_sum : 0 ≤ p + r := by
    have h1 : p + r = Real.sqrt disc := by
      dsimp only [p, r, lam, tr]; ring
    rw [h1]; exact Real.sqrt_nonneg _
  have hp_nn : 0 ≤ p := by
    by_contra hp
    push Not at hp
    have hr_pos : 0 < r := by linarith
    nlinarith [sq_nonneg q, hpr_eq]
  have hr_nn : 0 ≤ r := by
    by_contra hr
    push Not at hr
    have hp_pos : 0 < p := by linarith
    nlinarith [sq_nonneg q, hpr_eq]
  have hquad2 : (a * w 0 + b * w 1) ^ 2 + (-b * w 0 + d * w 1) ^ 2 ≤
      lam * (w 0 ^ 2 + w 1 ^ 2) := by
    have hdiff : lam * (w 0 ^ 2 + w 1 ^ 2) -
        ((a * w 0 + b * w 1) ^ 2 + (-b * w 0 + d * w 1) ^ 2) =
        p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2 := by
      dsimp only [p, r, q]; ring
    have hnn : 0 ≤ p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2 := by
      rcases eq_or_lt_of_le hp_nn with hp0 | hppos
      · have hq0 : q = 0 := by
          have : q ^ 2 = 0 := by rw [← hp0, zero_mul] at hpr_eq; linarith
          exact sq_eq_zero_iff.mp this
        rw [← hp0, hq0]
        have hrw : 0 ≤ r * w 1 ^ 2 := mul_nonneg hr_nn (sq_nonneg _)
        linarith
      · have hmul : p * (p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2) =
            (p * w 0 - q * w 1) ^ 2 + (p * r - q ^ 2) * w 1 ^ 2 := by ring
        rw [hpr_eq, zero_mul, add_zero] at hmul
        have hpos_prod : 0 ≤ p * (p * w 0 ^ 2 - 2 * q * w 0 * w 1 + r * w 1 ^ 2) := by
          rw [hmul]; exact sq_nonneg _
        exact nonneg_of_mul_nonneg_right hpos_prod hppos
    linarith
  have ha_le_lam : a ^ 2 ≤ lam := by
    dsimp only [p] at hp_nn; nlinarith [sq_nonneg b]
  have hsum : n ^ 2 * vecNormSq (hcwCoastPos n vecZero w τ) =
      (a * w 0 + b * w 1) ^ 2 + (-b * w 0 + d * w 1) ^ 2 + (a * w 2) ^ 2 := by
    dsimp only [a, b, d, θ]
    simp only [vecNormSq, vecDot, hcwCoastPos, vecZero,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.tail_cons, mul_zero, add_zero, zero_add]
    have hn' : n ≠ 0 := hn.ne'
    field_simp [hn']
    ring
  have hw : vecNormSq w = w 0 ^ 2 + w 1 ^ 2 + w 2 ^ 2 := by
    simp only [vecNormSq, vecDot]; ring
  have h3 : (a * w 2) ^ 2 ≤ lam * w 2 ^ 2 := by
    have : (a * w 2) ^ 2 = a ^ 2 * w 2 ^ 2 := by ring
    rw [this]; exact mul_le_mul_of_nonneg_right ha_le_lam (sq_nonneg _)
  have hsq : vecNormSq (hcwCoastPos n vecZero w τ) ≤ (Real.sqrt lam / n) ^ 2 * vecNormSq w := by
    have hgoal : n ^ 2 * vecNormSq (hcwCoastPos n vecZero w τ) ≤
        n ^ 2 * ((Real.sqrt lam / n) ^ 2 * vecNormSq w) := by
      rw [hsum, hw]
      have hn' : n ≠ 0 := hn.ne'
      have heq : n ^ 2 * ((Real.sqrt lam / n) ^ 2 * (w 0 ^ 2 + w 1 ^ 2 + w 2 ^ 2)) =
          lam * (w 0 ^ 2 + w 1 ^ 2) + lam * w 2 ^ 2 := by
        rw [div_pow, Real.sq_sqrt hlam_nn]
        field_simp [hn']
      rw [heq]; linarith
    exact le_of_mul_le_mul_left hgoal (pow_pos hn 2)
  have hbound : hcwSpecNorm n τ = Real.sqrt lam / n := rfl
  rw [hbound]
  simp only [vecNorm]
  have hSn : 0 ≤ Real.sqrt lam / n := div_nonneg (Real.sqrt_nonneg _) hn.le
  have hsqrt : Real.sqrt ((Real.sqrt lam / n) ^ 2 * vecNormSq w) =
      (Real.sqrt lam / n) * Real.sqrt (vecNormSq w) := by
    rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hSn]
  rw [← hsqrt]
  exact Real.sqrt_le_sqrt hsq

private lemma aux_78_kozInner_cauchy_schwarz (K : KOZMatrix) (u v : Vec3) :
    kozInner K.P u v = kozInner K.P v u ∧
      kozInner K.P u v ^ 2 ≤ kozQuad K.P u * kozQuad K.P v := by
  have hsymm : ∀ i j : Fin 3, K.P i j = K.P j i := by
    intro i j
    have h := K.hSymm
    have h2 := congrFun (congrFun h i) j
    simp only [Matrix.transpose_apply] at h2
    exact h2.symm
  have hsym : kozInner K.P u v = kozInner K.P v u := by
    simp only [kozInner, vecDot, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    rw [hsymm 1 0, hsymm 2 0, hsymm 2 1]
    ring
  refine ⟨hsym, ?_⟩
  have hquad : ∀ t : ℝ, kozQuad K.P (vecAdd (vecScale t u) v)
      = t ^ 2 * kozQuad K.P u + 2 * t * kozInner K.P u v + kozQuad K.P v := by
    intro t
    simp only [kozQuad, kozInner, vecAdd, vecScale, vecDot, Matrix.mulVec, dotProduct,
      Fin.sum_univ_three]
    rw [hsymm 1 0, hsymm 2 0, hsymm 2 1]
    ring
  have hnnSq : ∀ x : Vec3, 0 ≤ vecNormSq x := by
    intro x
    simp only [vecNormSq, vecDot]
    nlinarith [sq_nonneg (x 0), sq_nonneg (x 1), sq_nonneg (x 2)]
  have hlamMinNonneg : 0 ≤ K.lamMin := K.hLamMinPos.le
  have hge : ∀ x : Vec3, 0 ≤ kozQuad K.P x := by
    intro x
    have h1 := K.hSpecLower x
    have h2 : 0 ≤ K.lamMin * vecNormSq x := mul_nonneg hlamMinNonneg (hnnSq x)
    linarith
  have hnonneg : ∀ t : ℝ, 0 ≤ kozQuad K.P (vecAdd (vecScale t u) v) := by
    intro t
    exact hge _
  by_cases hu : kozQuad K.P u = 0
  · have hinner : kozInner K.P u v = 0 := by
      by_contra hne
      have h := hnonneg (-(kozQuad K.P v + 1) / (2 * kozInner K.P u v))
      rw [hquad, hu] at h
      have hcalc : (-(kozQuad K.P v + 1) / (2 * kozInner K.P u v)) ^ 2 * (0 : ℝ)
          + 2 * (-(kozQuad K.P v + 1) / (2 * kozInner K.P u v)) * kozInner K.P u v
          + kozQuad K.P v = -1 := by
        field_simp
        ring
      rw [hcalc] at h
      norm_num at h
    rw [hinner, hu]
    simp
  · have hpos : 0 < kozQuad K.P u := lt_of_le_of_ne (hge u) (Ne.symm hu)
    have h := hnonneg (-kozInner K.P u v / kozQuad K.P u)
    rw [hquad] at h
    have hcalc : (-kozInner K.P u v / kozQuad K.P u) ^ 2 * kozQuad K.P u
        + 2 * (-kozInner K.P u v / kozQuad K.P u) * kozInner K.P u v + kozQuad K.P v
        = kozQuad K.P v - kozInner K.P u v ^ 2 / kozQuad K.P u := by
      field_simp
      ring
    rw [hcalc] at h
    have hle : kozInner K.P u v ^ 2 / kozQuad K.P u ≤ kozQuad K.P v := by linarith
    have h2 := (div_le_iff₀ hpos).mp hle
    calc kozInner K.P u v ^ 2 ≤ kozQuad K.P v * kozQuad K.P u := h2
      _ = kozQuad K.P u * kozQuad K.P v := by ring

private lemma aux_78_vecNormSq_nonneg (x : Vec3) : 0 ≤ vecNormSq x := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (x 0), sq_nonneg (x 1), sq_nonneg (x 2)]

private lemma aux_78_vecDot_sq_le (a b : Vec3) :
    vecDot a b ^ 2 ≤ vecNormSq a * vecNormSq b := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (a 0 * b 1 - a 1 * b 0), sq_nonneg (a 0 * b 2 - a 2 * b 0),
    sq_nonneg (a 1 * b 2 - a 2 * b 1)]

private lemma aux_78_vecDot_le (a b : Vec3) : vecDot a b ≤ vecNorm a * vecNorm b := by
  have h1 : vecDot a b ≤ Real.sqrt (vecNormSq a * vecNormSq b) := by
    have h2 : vecDot a b ≤ |vecDot a b| := le_abs_self _
    have h3 : |vecDot a b| = Real.sqrt (vecDot a b ^ 2) := by
      rw [Real.sqrt_sq_eq_abs]
    have h4 : Real.sqrt (vecDot a b ^ 2) ≤ Real.sqrt (vecNormSq a * vecNormSq b) :=
      Real.sqrt_le_sqrt (aux_78_vecDot_sq_le a b)
    linarith
  have h5 : Real.sqrt (vecNormSq a * vecNormSq b) = vecNorm a * vecNorm b := by
    simp only [vecNorm]
    rw [Real.sqrt_mul (aux_78_vecNormSq_nonneg a)]
  linarith

private lemma aux_78_vecNorm_add_le (x y : Vec3) :
    vecNorm (vecAdd x y) ≤ vecNorm x + vecNorm y := by
  have hsq : vecNormSq (vecAdd x y) ≤ (vecNorm x + vecNorm y) ^ 2 := by
    have hdot := aux_78_vecDot_le x y
    have hdot2 : vecDot x y ≤ vecNorm x * vecNorm y := hdot
    simp only [vecNormSq, vecDot, vecAdd]
    have hn1 : vecNormSq x = x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2 := by
      simp only [vecNormSq, vecDot]; ring
    have hn2 : vecNormSq y = y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2 := by
      simp only [vecNormSq, vecDot]; ring
    have hx2 : vecNorm x ^ 2 = vecNormSq x := Real.sq_sqrt (aux_78_vecNormSq_nonneg x)
    have hy2 : vecNorm y ^ 2 = vecNormSq y := Real.sq_sqrt (aux_78_vecNormSq_nonneg y)
    have hdot_exp : vecDot x y = x 0 * y 0 + x 1 * y 1 + x 2 * y 2 := by
      simp only [vecDot]
    nlinarith [hdot2, hdot_exp, hn1, hn2, hx2, hy2,
      Real.sqrt_nonneg (vecNormSq x), Real.sqrt_nonneg (vecNormSq y),
      sq_nonneg (vecNorm x), sq_nonneg (vecNorm y),
      mul_nonneg (Real.sqrt_nonneg (vecNormSq x)) (Real.sqrt_nonneg (vecNormSq y))]
  have hnn : 0 ≤ vecNorm x + vecNorm y := by
    simp only [vecNorm]
    exact add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have h := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_sq hnn] at h
  exact h

private lemma aux_78_hcwSpecSup_ge (n T τ : ℝ) (hτ0 : 0 ≤ τ) (hτT : τ ≤ T) :
    hcwSpecNorm n τ ≤ hcwSpecSup n T := by
  have hbdd : BddAbove (hcwSpecNorm n '' Set.Icc (0 : ℝ) T) :=
    (isCompact_Icc.image (aux_78_hcwSpecNorm_continuous n)).bddAbove
  exact le_csSup hbdd ⟨τ, ⟨hτ0, hτT⟩, rfl⟩

private lemma aux_80_camAnisoCost_star (α c₁ R_KOZ : ℝ) :
    camAnisoCost α c₁ ![0, -R_KOZ, 0] = (R_KOZ + c₁) ^ 2 := by
  dsimp only [camAnisoCost]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons]
  ring

private lemma aux_80_camAnisoCost_gap (α c₁ R_KOZ : ℝ) :
    camAnisoCost α c₁ ![0, -R_KOZ, 0] + 4 * R_KOZ * (-c₁) = (R_KOZ - c₁) ^ 2 := by
  rw [aux_80_camAnisoCost_star]
  ring

private lemma aux_80_kozInner_self (K : KOZMatrix) (u : Vec3) :
    kozInner K.P u u = kozQuad K.P u := by
  rfl

private lemma aux_80_koz_halfspace_obstruction (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r : Vec3)
    (hR : 0 < R_KOZ) (_hsafe : InKOZSafe K R_KOZ r_ref r_deb)
    (hdistpos : 0 < kozDist K r_ref r_deb)
    (hinner : kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb) ≤ 0) :
    ¬ InLinearizedKOZ K R_KOZ r_ref r_deb r := by
  intro hlin
  have hpos : 0 < R_KOZ * kozDist K r_ref r_deb := mul_pos hR hdistpos
  dsimp only [InLinearizedKOZ] at hlin
  linarith

private lemma aux_80_cam_forbidden_slab (α c₁ R_KOZ δ_gap : ℝ) (r : Vec3)
    (hα : 1 < α) (hc₁ : c₁ < 0) (_hR : 0 < R_KOZ) (_hδ : 0 < δ_gap)
    (hsafe : R_KOZ ^ 2 ≤ vecNormSq r)
    (hcost : camAnisoCost α c₁ r < (-δ_gap - c₁) ^ 2 + α * (R_KOZ ^ 2 - δ_gap ^ 2)) :
    ¬ (-δ_gap ≤ r 1 ∧ r 1 ≤ δ_gap) := by
  intro hmid
  dsimp only [camAnisoCost, vecNormSq, vecDot] at hsafe hcost
  have h1 : r 1 ^ 2 ≤ δ_gap ^ 2 := by
    nlinarith [hmid.1, hmid.2, sq_nonneg (r 1 - δ_gap), sq_nonneg (r 1 + δ_gap)]
  have h2 : R_KOZ ^ 2 - r 1 ^ 2 ≤ r 0 ^ 2 + r 2 ^ 2 := by linarith
  have h3 : α * (R_KOZ ^ 2 - r 1 ^ 2) ≤ α * (r 0 ^ 2 + r 2 ^ 2) :=
    mul_le_mul_of_nonneg_left h2 (by linarith)
  nlinarith [hcost, h1, h3, hmid.1, hα, hc₁]

private lemma aux_80_cam_lower_bound (α c₁ R_KOZ : ℝ) (r : Vec3)
    (hα : 1 ≤ α) (hc₁ : c₁ ≤ 0) (hR : 0 ≤ R_KOZ) (hc₁R : -R_KOZ ≤ c₁)
    (hsafe : R_KOZ ^ 2 ≤ vecNormSq r) :
    (R_KOZ + c₁) ^ 2 ≤ camAnisoCost α c₁ r := by
  dsimp only [camAnisoCost, vecNormSq, vecDot] at hsafe ⊢
  have hexcess : 0 ≤ r 0 ^ 2 + r 2 ^ 2 - (R_KOZ ^ 2 - r 1 ^ 2) := by linarith
  have hα0 : (0:ℝ) ≤ α := by linarith
  have hαex : 0 ≤ α * (r 0 ^ 2 + r 2 ^ 2 - (R_KOZ ^ 2 - r 1 ^ 2)) :=
    mul_nonneg hα0 hexcess
  by_cases hsq : r 1 ^ 2 ≤ R_KOZ ^ 2
  · have hge : -R_KOZ ≤ r 1 := by nlinarith [sq_nonneg (r 1 - R_KOZ), sq_nonneg (r 1 + R_KOZ), hsq, hR]
    have hle : r 1 ≤ R_KOZ := by nlinarith [sq_nonneg (r 1 - R_KOZ), sq_nonneg (r 1 + R_KOZ), hsq, hR]
    by_cases hsign : 0 ≤ r 1
    · have hfact : (r 1 - c₁) ^ 2 + α * (r 0 ^ 2 + r 2 ^ 2) - (R_KOZ + c₁) ^ 2 =
          (R_KOZ - r 1) * ((α - 1) * (R_KOZ + r 1)) + 2 * (-c₁) * (R_KOZ + r 1) +
            α * (r 0 ^ 2 + r 2 ^ 2 - (R_KOZ ^ 2 - r 1 ^ 2)) := by ring
      have ht1 : 0 ≤ (R_KOZ - r 1) * ((α - 1) * (R_KOZ + r 1)) :=
        mul_nonneg (by linarith) (mul_nonneg (by linarith) (by linarith))
      have ht2 : 0 ≤ 2 * (-c₁) * (R_KOZ + r 1) :=
        mul_nonneg (by linarith) (by linarith)
      linarith [hfact, ht1, ht2, hαex]
    · have hneg : r 1 ≤ 0 := le_of_not_ge hsign
      have hfact : (r 1 - c₁) ^ 2 + α * (r 0 ^ 2 + r 2 ^ 2) - (R_KOZ + c₁) ^ 2 =
          (R_KOZ + r 1) * ((α - 1) * (R_KOZ - r 1) - 2 * c₁) +
            α * (r 0 ^ 2 + r 2 ^ 2 - (R_KOZ ^ 2 - r 1 ^ 2)) := by ring
      have ht1 : 0 ≤ (R_KOZ + r 1) * ((α - 1) * (R_KOZ - r 1) - 2 * c₁) := by
        apply mul_nonneg (by linarith)
        have h1 : 0 ≤ (α - 1) * (R_KOZ - r 1) := mul_nonneg (by linarith) (by linarith)
        linarith
      linarith [hfact, ht1, hαex]
  · have hgt : R_KOZ ^ 2 < r 1 ^ 2 := lt_of_not_ge hsq
    have hcostge : (r 1 - c₁) ^ 2 ≤ (r 1 - c₁) ^ 2 + α * (r 0 ^ 2 + r 2 ^ 2) := by
      have hnn : 0 ≤ α * (r 0 ^ 2 + r 2 ^ 2) :=
        mul_nonneg hα0 (by positivity)
      linarith
    by_cases hsign : 0 ≤ r 1
    · have hle : R_KOZ < r 1 := by nlinarith [sq_nonneg (r 1 - R_KOZ), hgt, hsign, hR]
      have h1 : (R_KOZ - c₁) ^ 2 ≤ (r 1 - c₁) ^ 2 := by
        apply sq_le_sq' (by linarith) (by linarith)
      have h2 : (R_KOZ + c₁) ^ 2 ≤ (R_KOZ - c₁) ^ 2 := by nlinarith [hc₁, hR, hc₁R]
      linarith [hcostge, h1, h2]
    · have hneg : r 1 ≤ 0 := le_of_not_ge hsign
      have hle : r 1 < -R_KOZ := by nlinarith [sq_nonneg (r 1 + R_KOZ), hgt, hneg, hR]
      have h1 : (R_KOZ + c₁) ^ 2 ≤ (r 1 - c₁) ^ 2 := by
        have hnn1 : 0 ≤ R_KOZ + c₁ := by linarith
        have hnn2 : 0 ≤ -(r 1 - c₁) := by linarith
        have hle2 : R_KOZ + c₁ ≤ -(r 1 - c₁) := by linarith
        have hsq2 : (R_KOZ + c₁) ^ 2 ≤ (-(r 1 - c₁)) ^ 2 := sq_le_sq' (by linarith) hle2
        nlinarith [hsq2]
      linarith [hcostge, h1]

private lemma aux_81_kozQuad_nonneg (K : KOZMatrix) (u : Vec3) : 0 ≤ kozQuad K.P u :=
  le_trans (mul_nonneg (le_of_lt K.hLamMinPos) (aux_78_vecNormSq_nonneg u)) (K.hSpecLower u)

private lemma aux_81_koz_self_feas (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb : Vec3)
    (hR : 0 ≤ R_KOZ) (hsafe : InKOZSafe K R_KOZ r_ref r_deb) :
    InLinearizedKOZ K R_KOZ r_ref r_deb r_ref := by
  have hQ : 0 ≤ kozQuad K.P (vecSub r_ref r_deb) :=
    aux_81_kozQuad_nonneg K (vecSub r_ref r_deb)
  have hd2 : (kozDist K r_ref r_deb) ^ 2 = kozQuad K.P (vecSub r_ref r_deb) :=
    Real.sq_sqrt hQ
  have hdnn : 0 ≤ kozDist K r_ref r_deb := Real.sqrt_nonneg _
  have hRle : R_KOZ ≤ kozDist K r_ref r_deb := (Real.le_sqrt hR hQ).mpr hsafe
  show R_KOZ * kozDist K r_ref r_deb ≤
    kozInner K.P (vecSub r_ref r_deb) (vecSub r_ref r_deb)
  rw [aux_80_kozInner_self]
  calc R_KOZ * kozDist K r_ref r_deb
      ≤ kozDist K r_ref r_deb * kozDist K r_ref r_deb :=
        mul_le_mul_of_nonneg_right hRle hdnn
    _ = kozQuad K.P (vecSub r_ref r_deb) := by rw [← hd2]; ring

private lemma aux_81_koz_outer_safe (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r : Vec3)
    (hR : 0 ≤ R_KOZ) (hsafe : InKOZSafe K R_KOZ r_ref r_deb)
    (hlin : InLinearizedKOZ K R_KOZ r_ref r_deb r) :
    InKOZSafe K R_KOZ r r_deb := by
  show R_KOZ ^ 2 ≤ kozQuad K.P (vecSub r r_deb)
  by_cases hR0 : R_KOZ = 0
  · have hnn : 0 ≤ kozQuad K.P (vecSub r r_deb) :=
      aux_81_kozQuad_nonneg K (vecSub r r_deb)
    rw [hR0]
    norm_num
    exact hnn
  · have hRpos : 0 < R_KOZ := lt_of_le_of_ne hR (Ne.symm hR0)
    have hQrefnn : 0 ≤ kozQuad K.P (vecSub r_ref r_deb) :=
      aux_81_kozQuad_nonneg K (vecSub r_ref r_deb)
    have hd2 : (kozDist K r_ref r_deb) ^ 2 = kozQuad K.P (vecSub r_ref r_deb) :=
      Real.sq_sqrt hQrefnn
    have hdnn : 0 ≤ kozDist K r_ref r_deb := Real.sqrt_nonneg _
    have hQpos : 0 < kozQuad K.P (vecSub r_ref r_deb) :=
      lt_of_lt_of_le (pow_pos hRpos 2) hsafe
    have hlin' : R_KOZ * kozDist K r_ref r_deb ≤
        kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb) := hlin
    have h1 : (R_KOZ * kozDist K r_ref r_deb) ^ 2 ≤
        (kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb)) ^ 2 := by
      nlinarith [mul_nonneg (sub_nonneg.mpr hlin')
        (add_nonneg (mul_nonneg (le_of_lt hRpos) hdnn)
          (le_trans (mul_nonneg (le_of_lt hRpos) hdnn) hlin'))]
    have h2 := (aux_78_kozInner_cauchy_schwarz K (vecSub r_ref r_deb)
      (vecSub r r_deb)).2
    have h3 : R_KOZ ^ 2 * kozQuad K.P (vecSub r_ref r_deb) ≤
        kozQuad K.P (vecSub r r_deb) * kozQuad K.P (vecSub r_ref r_deb) := by
      nlinarith [h1, h2, hd2]
    exact le_of_mul_le_mul_right h3 hQpos

private lemma aux_81_koz_linearized_convex (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r₁ r₂ : Vec3)
    (θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (h₁ : InLinearizedKOZ K R_KOZ r_ref r_deb r₁)
    (h₂ : InLinearizedKOZ K R_KOZ r_ref r_deb r₂) :
    InLinearizedKOZ K R_KOZ r_ref r_deb (vecAdd (vecScale (1 - θ) r₁) (vecScale θ r₂)) := by
  have heq : kozInner K.P (vecSub r_ref r_deb)
        (vecSub (vecAdd (vecScale (1 - θ) r₁) (vecScale θ r₂)) r_deb) =
      (1 - θ) * kozInner K.P (vecSub r_ref r_deb) (vecSub r₁ r_deb) +
        θ * kozInner K.P (vecSub r_ref r_deb) (vecSub r₂ r_deb) := by
    simp only [kozInner, vecDot, Matrix.mulVec, dotProduct, vecSub, vecAdd, vecScale,
      Fin.sum_univ_three]
    ring
  show R_KOZ * kozDist K r_ref r_deb ≤
    kozInner K.P (vecSub r_ref r_deb)
      (vecSub (vecAdd (vecScale (1 - θ) r₁) (vecScale θ r₂)) r_deb)
  rw [heq]
  have ha : (1 - θ) * (R_KOZ * kozDist K r_ref r_deb) ≤
      (1 - θ) * kozInner K.P (vecSub r_ref r_deb) (vecSub r₁ r_deb) :=
    mul_le_mul_of_nonneg_left h₁ (sub_nonneg.mpr hθ1)
  have hb : θ * (R_KOZ * kozDist K r_ref r_deb) ≤
      θ * kozInner K.P (vecSub r_ref r_deb) (vecSub r₂ r_deb) :=
    mul_le_mul_of_nonneg_left h₂ hθ0
  linarith

private lemma aux_81_vecNorm_nonneg (x : Vec3) : 0 ≤ vecNorm x := Real.sqrt_nonneg _

private lemma aux_81_vecNorm_scale (c : ℝ) (x : Vec3) : vecNorm (vecScale c x) = |c| * vecNorm x := by
  have h : vecNormSq (vecScale c x) = c ^ 2 * vecNormSq x := by
    simp only [vecNormSq, vecDot, vecScale]
    ring
  show Real.sqrt (vecNormSq (vecScale c x)) = |c| * Real.sqrt (vecNormSq x)
  rw [h, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

private lemma aux_81_lamMax_pos (K : KOZMatrix) : 0 < K.lamMax := by
  have h1 := K.hSpecLower ![1, 0, 0]
  have h2 := K.hSpecUpper ![1, 0, 0]
  simp only [vecNormSq, vecDot, Matrix.cons_val_zero, Matrix.cons_val_one] at h1 h2
  nlinarith [K.hLamMinPos, h1, h2]

private lemma aux_81_kozDist_triangle (K : KOZMatrix) (a b c : Vec3) :
    kozDist K a c ≤ kozDist K b c + Real.sqrt K.lamMax * vecNorm (vecSub a b) := by
  have hlamnn : 0 ≤ K.lamMax := (aux_81_lamMax_pos K).le
  have hQ1 : 0 ≤ kozQuad K.P (vecSub b c) := aux_81_kozQuad_nonneg K _
  have hQ2 : 0 ≤ kozQuad K.P (vecSub a b) := aux_81_kozQuad_nonneg K _
  have hexp : kozQuad K.P (vecSub a c) =
      kozQuad K.P (vecSub b c) + kozInner K.P (vecSub b c) (vecSub a b) +
        kozInner K.P (vecSub a b) (vecSub b c) + kozQuad K.P (vecSub a b) := by
    simp only [kozQuad, kozInner, vecDot, Matrix.mulVec, dotProduct, vecSub,
      Fin.sum_univ_three]
    ring
  have hsymm := (aux_78_kozInner_cauchy_schwarz K (vecSub b c) (vecSub a b)).1
  have hCS := (aux_78_kozInner_cauchy_schwarz K (vecSub b c) (vecSub a b)).2
  have hinner_le : kozInner K.P (vecSub b c) (vecSub a b) ≤
      Real.sqrt (kozQuad K.P (vecSub b c)) * Real.sqrt (kozQuad K.P (vecSub a b)) := by
    have hle : kozInner K.P (vecSub b c) (vecSub a b) ≤
        Real.sqrt (kozQuad K.P (vecSub b c) * kozQuad K.P (vecSub a b)) :=
      Real.le_sqrt_of_sq_le hCS
    rwa [Real.sqrt_mul hQ1] at hle
  have hQle : kozQuad K.P (vecSub a c) ≤
      (Real.sqrt (kozQuad K.P (vecSub b c)) + Real.sqrt (kozQuad K.P (vecSub a b))) ^ 2 := by
    nlinarith [hexp, hsymm, hinner_le, Real.sq_sqrt hQ1, Real.sq_sqrt hQ2,
      mul_nonneg (Real.sqrt_nonneg (kozQuad K.P (vecSub b c)))
        (Real.sqrt_nonneg (kozQuad K.P (vecSub a b)))]
  have hsqrt_le : kozDist K a c ≤
      Real.sqrt (kozQuad K.P (vecSub b c)) + Real.sqrt (kozQuad K.P (vecSub a b)) :=
    (Real.sqrt_le_left (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).mpr hQle
  have hdiff_le : Real.sqrt (kozQuad K.P (vecSub a b)) ≤
      Real.sqrt K.lamMax * vecNorm (vecSub a b) := by
    have hup := K.hSpecUpper (vecSub a b)
    have hle := Real.sqrt_le_sqrt hup
    rw [Real.sqrt_mul hlamnn] at hle
    exact hle
  have hdist_eq : kozDist K b c = Real.sqrt (kozQuad K.P (vecSub b c)) := rfl
  show kozDist K a c ≤ kozDist K b c + Real.sqrt K.lamMax * vecNorm (vecSub a b)
  linarith [hsqrt_le, hdiff_le]

private lemma aux_82_cam_pos_lower_bound (α c₁ R_KOZ : ℝ) (r : Vec3) (hα : 1 < α) (hc₁ : c₁ < 0) (hR : 0 < R_KOZ) (hcond : 2 * (-c₁) * R_KOZ < (α - 1) * R_KOZ ^ 2) (hr1 : 0 ≤ r 1) (hsafe : R_KOZ ^ 2 ≤ vecNormSq r) : (R_KOZ - c₁) ^ 2 ≤ camAnisoCost α c₁ r := by
  have hcost : camAnisoCost α c₁ r = (r 1 - c₁) ^ 2 + α * ((r 0) ^ 2 + (r 2) ^ 2) := rfl
  have hnorm : vecNormSq r = (r 0) ^ 2 + (r 1) ^ 2 + (r 2) ^ 2 := by simp only [vecNormSq, vecDot]; ring
  rw [hcost]
  rw [hnorm] at hsafe
  by_cases hcase : r 1 ≤ R_KOZ
  · have hkey0 : 2 * (-c₁) < (α - 1) * R_KOZ := by
      have h := hcond
      have heq1 : (α - 1) * R_KOZ ^ 2 = ((α - 1) * R_KOZ) * R_KOZ := by ring
      have heq2 : 2 * (-c₁) * R_KOZ = (2 * (-c₁)) * R_KOZ := by ring
      rw [heq1, heq2] at h
      by_contra hcon
      have hcon2 : (α - 1) * R_KOZ ≤ 2 * (-c₁) := le_of_not_gt hcon
      have hmul := mul_le_mul_of_nonneg_right hcon2 hR.le
      nlinarith [h, hmul]
    have hprod : 0 ≤ (α - 1) * (r 1) := mul_nonneg (by linarith [hα]) hr1
    have h2 : 0 ≤ (R_KOZ - r 1) * ((α - 1) * (R_KOZ + r 1) + 2 * c₁) := by
      apply mul_nonneg (by linarith)
      nlinarith [hkey0, hprod]
    nlinarith [hsafe, h2, sq_nonneg (r 0), sq_nonneg (r 2), hα]
  · have hcase : R_KOZ < r 1 := lt_of_not_ge hcase
    have h1 : (R_KOZ - c₁) ^ 2 ≤ (r 1 - c₁) ^ 2 := by
      nlinarith [hcase, hR, hc₁]
    nlinarith [h1, sq_nonneg (r 0), sq_nonneg (r 2), hα]

private lemma aux_82_vecNormSq_nonneg (x : Vec3) : 0 ≤ vecNormSq x := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (x 0), sq_nonneg (x 1), sq_nonneg (x 2)]

private lemma aux_82_vecNormSq_eq (x : Vec3) : vecNormSq x = (vecNorm x) ^ 2 := by
  simp only [vecNorm]
  rw [Real.sq_sqrt (aux_82_vecNormSq_nonneg x)]

private lemma aux_82_koz_strict_ball (K : KOZMatrix) (R_KOZ ε : ℝ) (r_ref r_deb r : Vec3) (hR : 0 ≤ R_KOZ) (hε : 0 ≤ ε) (hdist : R_KOZ + ε ≤ kozDist K r_ref r_deb) (hstep : Real.sqrt K.lamMax * vecNorm (vecSub r r_ref) ≤ ε) : InLinearizedKOZ K R_KOZ r_ref r_deb r ∧ InKOZSafe K R_KOZ r r_deb := by
  have hDnn : 0 ≤ kozDist K r_ref r_deb := Real.sqrt_nonneg _
  have hDsq : (kozDist K r_ref r_deb) ^ 2 = kozQuad K.P (vecSub r_ref r_deb) := by
    unfold kozDist
    rw [Real.sq_sqrt (aux_81_kozQuad_nonneg K _)]
  have hsafe_ref : InKOZSafe K R_KOZ r_ref r_deb := by
    have hle : R_KOZ ^ 2 ≤ (kozDist K r_ref r_deb) ^ 2 := pow_le_pow_left₀ hR (by linarith [hdist, hε]) 2
    rw [hDsq] at hle
    exact hle
  have hlin : InLinearizedKOZ K R_KOZ r_ref r_deb r := by
    have hdecomp : vecSub r r_deb = vecAdd (vecSub r_ref r_deb) (vecSub r r_ref) := by
      funext i
      simp only [vecSub, vecAdd]
      ring
    have hinner_add : kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb) = kozQuad K.P (vecSub r_ref r_deb) + kozInner K.P (vecSub r_ref r_deb) (vecSub r r_ref) := by
      rw [hdecomp]
      have h1 : kozInner K.P (vecSub r_ref r_deb) (vecAdd (vecSub r_ref r_deb) (vecSub r r_ref)) = kozInner K.P (vecSub r_ref r_deb) (vecSub r_ref r_deb) + kozInner K.P (vecSub r_ref r_deb) (vecSub r r_ref) := by
        simp only [kozInner, vecDot, Matrix.mulVec, dotProduct, Fin.sum_univ_three, vecAdd]
        ring
      rw [h1, aux_80_kozInner_self]
    have hCS := (aux_78_kozInner_cauchy_schwarz K (vecSub r_ref r_deb) (vecSub r r_ref)).2
    have hQuadδ : kozQuad K.P (vecSub r r_ref) ≤ K.lamMax * vecNormSq (vecSub r r_ref) := K.hSpecUpper _
    have hQuad_u_nn : 0 ≤ kozQuad K.P (vecSub r_ref r_deb) := aux_81_kozQuad_nonneg K _
    have hprod_le : kozQuad K.P (vecSub r_ref r_deb) * kozQuad K.P (vecSub r r_ref) ≤ kozQuad K.P (vecSub r_ref r_deb) * (K.lamMax * vecNormSq (vecSub r r_ref)) := mul_le_mul_of_nonneg_left hQuadδ hQuad_u_nn
    have hbound_sq : (kozInner K.P (vecSub r_ref r_deb) (vecSub r r_ref)) ^ 2 ≤ (kozDist K r_ref r_deb * (Real.sqrt K.lamMax * vecNorm (vecSub r r_ref))) ^ 2 := by
      have hlamnn : 0 ≤ K.lamMax := (aux_81_lamMax_pos K).le
      have heq : (kozDist K r_ref r_deb * (Real.sqrt K.lamMax * vecNorm (vecSub r r_ref))) ^ 2 = kozQuad K.P (vecSub r_ref r_deb) * (K.lamMax * vecNormSq (vecSub r r_ref)) := by
        rw [mul_pow, mul_pow, hDsq, Real.sq_sqrt hlamnn, ← aux_82_vecNormSq_eq]
      rw [heq]
      exact le_trans hCS hprod_le
    have habs : |kozInner K.P (vecSub r_ref r_deb) (vecSub r r_ref)| ≤ kozDist K r_ref r_deb * (Real.sqrt K.lamMax * vecNorm (vecSub r r_ref)) := abs_le_of_sq_le_sq hbound_sq (mul_nonneg hDnn (mul_nonneg (Real.sqrt_nonneg _) (aux_81_vecNorm_nonneg _)))
    have hstep' : kozDist K r_ref r_deb * (Real.sqrt K.lamMax * vecNorm (vecSub r r_ref)) ≤ kozDist K r_ref r_deb * ε := mul_le_mul_of_nonneg_left hstep hDnn
    have hgoal : R_KOZ * kozDist K r_ref r_deb ≤ kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb) := by
      rw [hinner_add, ← hDsq]
      have h1 : R_KOZ * kozDist K r_ref r_deb ≤ kozDist K r_ref r_deb * (kozDist K r_ref r_deb - ε) := by
        have hle : R_KOZ ≤ kozDist K r_ref r_deb - ε := by linarith [hdist]
        have hmul := mul_le_mul_of_nonneg_right hle hDnn
        nlinarith [hmul]
      have h2 : kozDist K r_ref r_deb * (kozDist K r_ref r_deb - ε) ≤ (kozDist K r_ref r_deb) ^ 2 + kozInner K.P (vecSub r_ref r_deb) (vecSub r r_ref) := by
        have hneg := neg_abs_le (kozInner K.P (vecSub r_ref r_deb) (vecSub r r_ref))
        nlinarith [habs, hstep', hneg]
      exact le_trans h1 h2
    exact hgoal
  exact ⟨hlin, aux_81_koz_outer_safe K R_KOZ r_ref r_deb r hR hsafe_ref hlin⟩

private lemma aux_82_sens_pos (p : OrbitalParams) (T : ℝ) (hT : 0 < T) :
    0 < hcwSpecSup p.n T :=
  lt_of_lt_of_le (aux_78_hcwSpecNorm_pos p.n T p.hn hT)
    (aux_78_hcwSpecSup_ge p.n T T hT.le le_rfl)

private lemma aux_82_drift_deriv (p : OrbitalParams) (T t : ℝ) :
    HasDerivAt (fun s => hcwPertDriftIntegral p.n p.δ_pert (T - s))
      (-p.δ_pert * hcwSpecNorm p.n (T - t)) t := by
  have hcont : Continuous (hcwSpecNorm p.n) := aux_78_hcwSpecNorm_continuous p.n
  have hint : HasDerivAt (fun u => ∫ s in (0 : ℝ)..u, hcwSpecNorm p.n s)
      (hcwSpecNorm p.n (T - t)) (T - t) :=
    intervalIntegral.integral_hasDerivAt_right
      (hcont.intervalIntegrable _ _)
      (hcont.stronglyMeasurableAtFilter _ _)
      hcont.continuousAt
  have hsub : HasDerivAt (fun s => T - s) (-1) t := (hasDerivAt_id t).const_sub T
  have hcomp := (hint.comp t hsub).const_mul p.δ_pert
  refine hcomp.congr_deriv ?_
  ring

private lemma aux_84_vecDot_self (x : Vec3) : vecDot x x = vecNormSq x := by
  simp only [vecDot, vecNormSq]

private lemma aux_84_vecDot_scale_left (c : ℝ) (x y : Vec3) :
    vecDot (vecScale c x) y = c * vecDot x y := by
  simp only [vecDot, vecScale]
  ring

private lemma aux_84_vecDot_zero_left (y : Vec3) : vecDot vecZero y = 0 := by
  simp only [vecDot, vecZero]
  norm_num

private lemma aux_84_vecNorm_zero : vecNorm vecZero = 0 := by
  have h : vecNormSq vecZero = 0 := by
    rw [← aux_84_vecDot_self vecZero]
    exact aux_84_vecDot_zero_left vecZero
  simp only [vecNorm, h, Real.sqrt_zero]

private lemma aux_84_coord1_sq_le (x : Vec3) : (x 1) ^ 2 ≤ vecNormSq x := by
  simp only [vecNormSq, vecDot]
  nlinarith [sq_nonneg (x 0), sq_nonneg (x 2)]

private lemma aux_84_vecSub_one (a b : Vec3) : vecSub a b 1 = a 1 - b 1 := rfl

private lemma aux_84_vecDot_sub_left (lam a b : Vec3) :
    vecDot lam (vecSub a b) = vecDot lam a - vecDot lam b := by
  simp only [vecDot, vecSub]
  ring

private lemma aux_84_coast_zero (n : ℝ) (r v : Vec3) : hcwCoastPos n r v 0 = r := by
  funext i
  fin_cases i
  · simp [hcwCoastPos]; ring
  · simp [hcwCoastPos]
  · simp [hcwCoastPos]

private lemma aux_84_hcw_adj_deriv (p : OrbitalParams) (T : ℝ) (tr : RelTraj T)
    (htr : SatisfiesPerturbedHCW p T tr) (t : ℝ) (ht : t ∈ Set.Icc 0 T) (i : Fin 3) :
    HasDerivAt (fun s => hcwCoastPos p.n (tr.r s) (tr.v s) (T - s) i)
      (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t) i) t := by
  have ht' := htr t ht
  have hmpos : 0 < tr.m t := ht'.1
  have hn0 : p.n ≠ 0 := ne_of_gt p.hn
  have hm0 : tr.m t ≠ 0 := ne_of_gt hmpos
  have hr : ∀ j : Fin 3, HasDerivAt (fun s => tr.r s j) (tr.v t j) t := ht'.2.1
  have hv : ∀ j : Fin 3, HasDerivAt (fun s => tr.v s j)
      (hcwAccel p.n (tr.r t) (tr.v t) j + tr.u t j / tr.m t + tr.d_pert t j) t := ht'.2.2.1
  have ha0 : hcwAccel p.n (tr.r t) (tr.v t) 0 =
      3 * p.n ^ 2 * tr.r t 0 + 2 * p.n * tr.v t 1 := by
    simp [hcwAccel]
  have ha1 : hcwAccel p.n (tr.r t) (tr.v t) 1 = -2 * p.n * tr.v t 0 := by
    simp [hcwAccel]
  have ha2 : hcwAccel p.n (tr.r t) (tr.v t) 2 = -p.n ^ 2 * tr.r t 2 := by
    simp [hcwAccel]
  have hθ : HasDerivAt (fun s => p.n * (T - s)) (-p.n) t := by
    have h1 : HasDerivAt (fun s => T - s) (-1) t := by
      simpa using (hasDerivAt_id t).const_sub T
    simpa using h1.const_mul p.n
  have hsin : HasDerivAt (fun s => Real.sin (p.n * (T - s)))
      (Real.cos (p.n * (T - t)) * (-p.n)) t :=
    (Real.hasDerivAt_sin _).comp t hθ
  have hcos : HasDerivAt (fun s => Real.cos (p.n * (T - s)))
      (-Real.sin (p.n * (T - t)) * (-p.n)) t :=
    (Real.hasDerivAt_cos _).comp t hθ
  fin_cases i
  · have hA := ((hcos.const_mul 3).const_sub 4).mul (hr 0)
    have hB := (hsin.div_const p.n).mul (hv 0)
    have hC := (((hasDerivAt_const t (1 : ℝ)).sub hcos).const_mul (2 / p.n)).mul (hv 1)
    have hsum := (hA.add hB).add hC
    convert hsum using 1
    · funext s
      simp [hcwCoastPos]
    · simp only [Pi.sub_apply]
      rw [ha0, ha1]
      simp [hcwCoastPos, vecAdd, vecScale, vecZero]
      field_simp [hn0, hm0]
      ring_nf
  · have hA := ((hsin.sub hθ).const_mul 6).mul (hr 0)
    have hB := (((hasDerivAt_const t (1 : ℝ)).sub hcos).const_mul (2 / p.n)).mul (hv 0)
    have hC := (((hsin.const_mul 4).sub (hθ.const_mul 3)).div_const p.n).mul (hv 1)
    have hsum := ((hA.add (hr 1)).sub hB).add hC
    convert hsum using 1
    · funext s
      simp [hcwCoastPos]
      field_simp [hn0]
      ring_nf
      simp
    · simp only [Pi.sub_apply]
      rw [ha0, ha1]
      simp [hcwCoastPos, vecAdd, vecScale, vecZero]
      field_simp [hn0, hm0]
      ring_nf
  · have hA := hcos.mul (hr 2)
    have hB := (hsin.div_const p.n).mul (hv 2)
    have hsum := hA.add hB
    convert hsum using 1
    · funext s
      simp [hcwCoastPos]
    · rw [ha2]
      simp [hcwCoastPos, vecAdd, vecScale, vecZero]
      field_simp [hn0, hm0]
      ring_nf

private lemma aux_84_phase_deriv_le (p : OrbitalParams) (T : ℝ) (hT : 0 < T)
    (lam : Vec3) (hlam : vecNorm lam ≤ 1) (tr : RelTraj T)
    (htr : SatisfiesPerturbedHCW p T tr) (t : ℝ) (ht : t ∈ Set.Icc 0 T) :
    ∃ a' : ℝ,
      HasDerivAt (fun s => dualHJBPhase p T lam s (tr.r s) (tr.v s)) a' t ∧
      a' ≤ vecNorm (tr.u t) / (p.v_e * tr.m t) := by
  have ht' := htr t ht
  have hmpos : 0 < tr.m t := ht'.1
  have hm0 : tr.m t ≠ 0 := ne_of_gt hmpos
  have hv_e : 0 < p.v_e := p.hve
  have hve0 : p.v_e ≠ 0 := ne_of_gt hv_e
  have hΦ0 := aux_84_hcw_adj_deriv p T tr htr t ht 0
  have hΦ1 := aux_84_hcw_adj_deriv p T tr htr t ht 1
  have hΦ2 := aux_84_hcw_adj_deriv p T tr htr t ht 2
  have hvec : HasDerivAt
      (fun s => vecDot lam (hcwCoastPos p.n (tr.r s) (tr.v s) (T - s)))
      (vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t))) t := by
    have hsum := ((hΦ0.const_mul (lam 0)).add (hΦ1.const_mul (lam 1))).add
      (hΦ2.const_mul (lam 2))
    convert hsum using 1
    · funext s
      simp [vecDot]
    · simp [vecDot]
  have hdrift := aux_82_drift_deriv p T t
  have hphase := (hvec.add hdrift).div_const (p.v_e * hcwSpecSup p.n T)
  refine ⟨(vecDot lam (hcwCoastPos p.n vecZero
      (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
      -p.δ_pert * hcwSpecNorm p.n (T - t)) / (p.v_e * hcwSpecSup p.n T), ?_, ?_⟩
  · convert hphase using 1
    funext s
    simp [dualHJBPhase]
  · have hTt : 0 ≤ T - t := by linarith [ht.2]
    have hTt_le : T - t ≤ T := by linarith [ht.1]
    have hSTt_nn : 0 ≤ hcwSpecNorm p.n (T - t) := aux_78_hcwSpecNorm_nonneg p.n (T - t) p.hn
    have hST_pos : 0 < hcwSpecSup p.n T := aux_82_sens_pos p T hT
    have hΦnorm : vecNorm (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) ≤
        hcwSpecNorm p.n (T - t) *
          vecNorm (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) :=
      aux_78_hcw_sens_bound p.n (T - t) p.hn _
    have hdot : vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) ≤
        vecNorm (hcwCoastPos p.n vecZero
          (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) :=
      le_trans (aux_78_vecDot_le lam _)
        (mul_le_of_le_one_left (aux_81_vecNorm_nonneg _) hlam)
    have hw_norm : vecNorm (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) ≤
        vecNorm (tr.u t) / tr.m t + p.δ_pert := by
      have h1 := aux_78_vecNorm_add_le (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)
      have h2 : vecNorm (vecScale (1 / tr.m t) (tr.u t)) = vecNorm (tr.u t) / tr.m t := by
        rw [aux_81_vecNorm_scale, abs_of_pos (by positivity : (0 : ℝ) < 1 / tr.m t)]
        ring
      have h3 : vecNorm (tr.d_pert t) ≤ p.δ_pert := ht'.2.2.2.2.2
      linarith [h1, h2, h3]
    have hnum_le : vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
        -p.δ_pert * hcwSpecNorm p.n (T - t) ≤
        hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t) := by
      have hmul := mul_le_mul_of_nonneg_left hw_norm hSTt_nn
      have heq : hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t + p.δ_pert) +
          -p.δ_pert * hcwSpecNorm p.n (T - t) =
          hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t) := by ring
      linarith [hdot, hΦnorm, hmul, heq]
    have hden_pos : 0 < p.v_e * hcwSpecSup p.n T := mul_pos hv_e hST_pos
    have hstep1 : (vecDot lam (hcwCoastPos p.n vecZero
        (vecAdd (vecScale (1 / tr.m t) (tr.u t)) (tr.d_pert t)) (T - t)) +
        -p.δ_pert * hcwSpecNorm p.n (T - t)) / (p.v_e * hcwSpecSup p.n T) ≤
        (hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t)) /
          (p.v_e * hcwSpecSup p.n T) := by
      gcongr
    have hmono : hcwSpecNorm p.n (T - t) ≤ hcwSpecSup p.n T :=
      aux_78_hcwSpecSup_ge p.n T (T - t) hTt hTt_le
    have hU : 0 ≤ vecNorm (tr.u t) / tr.m t :=
      div_nonneg (aux_81_vecNorm_nonneg _) (le_of_lt hmpos)
    have hstep2 : hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t) ≤
        hcwSpecSup p.n T * (vecNorm (tr.u t) / tr.m t) :=
      mul_le_mul_of_nonneg_right hmono hU
    have hstep3 : (hcwSpecNorm p.n (T - t) * (vecNorm (tr.u t) / tr.m t)) /
        (p.v_e * hcwSpecSup p.n T) ≤
        (hcwSpecSup p.n T * (vecNorm (tr.u t) / tr.m t)) /
          (p.v_e * hcwSpecSup p.n T) := by
      gcongr
    have heq2 : (hcwSpecSup p.n T * (vecNorm (tr.u t) / tr.m t)) /
        (p.v_e * hcwSpecSup p.n T) = vecNorm (tr.u t) / (p.v_e * tr.m t) := by
      field_simp [hve0, hm0, ne_of_gt hST_pos]
    linarith [hstep1, hstep3, heq2]

private lemma aux_84_target5_part1 :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (lam : Vec3) (a_ref : ℝ),
      0 < T → vecNorm lam ≤ 1 →
      IsDualHJBCertificate p K R_KOZ T r_deb (explicitDualHJB p T lam a_ref) := by
  intro p K R_KOZ T r_deb lam a_ref hT hlam
  simp only [IsDualHJBCertificate]
  intro tr htr _hsafe t ht
  have ht' := htr t ht
  have hmpos : 0 < tr.m t := ht'.1
  have hv_e : 0 < p.v_e := p.hve
  obtain ⟨a', ha', ha'le⟩ := aux_84_phase_deriv_le p T hT lam hlam tr htr t ht
  have hmderiv := ht'.2.2.2.1
  have hexp : HasDerivAt
      (fun s => Real.exp (dualHJBPhase p T lam s (tr.r s) (tr.v s) - a_ref))
      (Real.exp (dualHJBPhase p T lam t (tr.r t) (tr.v t) - a_ref) * a') t :=
    (Real.hasDerivAt_exp _).comp t (ha'.sub_const a_ref)
  have hprod := hmderiv.mul hexp
  have hV := hmderiv.sub hprod
  have hV' : HasDerivAt
      (fun s => explicitDualHJB p T lam a_ref s (tr.r s) (tr.v s) (tr.m s))
      ((-vecNorm (tr.u t) / p.v_e) -
        ((-vecNorm (tr.u t) / p.v_e) *
            Real.exp (dualHJBPhase p T lam t (tr.r t) (tr.v t) - a_ref) +
          tr.m t * (Real.exp (dualHJBPhase p T lam t (tr.r t) (tr.v t) - a_ref) * a'))) t := by
    convert hV using 1
    funext s
    simp [explicitDualHJB]
    ring
  refine ⟨_, hV', ?_⟩
  have hma : tr.m t * a' ≤ vecNorm (tr.u t) / p.v_e := by
    have h1 := mul_le_mul_of_nonneg_left ha'le (le_of_lt hmpos)
    have heq : tr.m t * (vecNorm (tr.u t) / (p.v_e * tr.m t)) =
        vecNorm (tr.u t) / p.v_e := by
      field_simp [ne_of_gt hv_e, ne_of_gt hmpos]
    rw [heq] at h1
    exact h1
  have heq : ((-vecNorm (tr.u t) / p.v_e) -
        ((-vecNorm (tr.u t) / p.v_e) *
            Real.exp (dualHJBPhase p T lam t (tr.r t) (tr.v t) - a_ref) +
          tr.m t * (Real.exp (dualHJBPhase p T lam t (tr.r t) (tr.v t) - a_ref) * a'))) +
        vecNorm (tr.u t) / p.v_e =
      Real.exp (dualHJBPhase p T lam t (tr.r t) (tr.v t) - a_ref) *
        (vecNorm (tr.u t) / p.v_e - tr.m t * a') := by ring
  rw [heq]
  exact mul_nonneg (le_of_lt (Real.exp_pos _)) (by linarith [hma])

private lemma aux_84_target5_part2 :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
      (tr : RelTraj T),
      0 ≤ R_KOZ → 0 < T → SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
      InKOZSafe K R_KOZ (tr.r T) (r_deb T) →
      hcwDualDvLB p K R_KOZ T (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T) ≤
        ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t ∧
      tr.m 0 * (1 - Real.exp (-(hcwDualDvLB p K R_KOZ T
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) T) (r_deb T)) / p.v_e)) ≤
        tr.m 0 - tr.m T := by
  intro p K R_KOZ T r_deb tr hR hT htr hcont hsafeT
  have hv_e : 0 < p.v_e := p.hve
  have hve0 : p.v_e ≠ 0 := ne_of_gt hv_e
  set Δv : ℝ := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t with hΔv_def
  set r_coast_T : Vec3 := hcwCoastPos p.n (tr.r 0) (tr.v 0) T with hrcoast_def
  set diff : Vec3 := vecSub (tr.r T) r_coast_T with hdiff_def
  set lam : Vec3 := if vecNorm diff = 0 then vecZero
    else vecScale (1 / vecNorm diff) diff with hlam_def
  have hlam_norm : vecNorm lam ≤ 1 := by
    by_cases hz : vecNorm diff = 0
    · simp [hlam_def, hz, aux_84_vecNorm_zero]
    · have hpos : 0 < vecNorm diff := lt_of_le_of_ne (aux_81_vecNorm_nonneg diff) (Ne.symm hz)
      have hnorm_eq : vecNorm lam = 1 := by
        simp only [hlam_def, hz, ↓reduceIte]
        rw [aux_81_vecNorm_scale,
          abs_of_pos (by positivity : (0 : ℝ) < 1 / vecNorm diff)]
        exact one_div_mul_cancel hz
      rw [hnorm_eq]
  have hdotdiff : vecDot lam diff = vecNorm diff := by
    by_cases hz : vecNorm diff = 0
    · simp [hlam_def, hz, aux_84_vecDot_zero_left]
    · have hpos : 0 < vecNorm diff := lt_of_le_of_ne (aux_81_vecNorm_nonneg diff) (Ne.symm hz)
      have h1 : vecDot lam diff = (1 / vecNorm diff) * vecDot diff diff := by
        simp [hlam_def, hz, aux_84_vecDot_scale_left]
      rw [h1, aux_84_vecDot_self, aux_82_vecNormSq_eq]
      field_simp [hz]
  set a : ℝ → ℝ := fun s => dualHJBPhase p T lam s (tr.r s) (tr.v s) with ha_def
  set V : ℝ → Vec3 → Vec3 → ℝ → ℝ := explicitDualHJB p T lam (a T) with hV_def
  have hcert : IsDualHJBCertificate p K 0 T r_deb V :=
    aux_84_target5_part1 p K 0 T r_deb lam (a T) hT hlam_norm
  have hterm : ∀ m_T : ℝ, 0 < m_T → m_T ≤ tr.m 0 → V T (tr.r T) (tr.v T) m_T ≤ 0 := by
    intro m_T _ _
    simp [hV_def, explicitDualHJB, ha_def]
  have hfeas0 : IsFeasibleCAMTraj p K 0 T r_deb (tr.r 0) (tr.v 0) (tr.m 0) (tr.r T) (tr.v T) tr := by
    refine ⟨htr, rfl, rfl, rfl, rfl, rfl, ?_⟩
    intro t _
    unfold InKOZSafe
    have hnn : 0 ≤ K.lamMin * vecNormSq (vecSub (tr.r t) (r_deb t)) :=
      mul_nonneg (le_of_lt K.hLamMinPos) (aux_45_vecNormSq_nonneg _)
    have hq := K.hSpecLower (vecSub (tr.r t) (r_deb t))
    linarith
  have hdual := aux_48_t3_part2_exact p K 0 T r_deb (tr.r 0) (tr.v 0) (tr.m 0)
    (tr.r T) (tr.v T) V 0 hT.le hcert hterm tr hfeas0
  have hmem0 : (0 : ℝ) ∈ Set.Icc 0 T := ⟨le_refl 0, hT.le⟩
  have hmT_eq : tr.m T = tr.m 0 * Real.exp (-Δv / p.v_e) :=
    (aux_49_tsiol_part p T tr hT.le htr hcont).1
  have hm0pos : 0 < tr.m 0 := (htr 0 hmem0).1
  have ha_le : a T - a 0 ≤ Δv / p.v_e := by
    have h1 : tr.m 0 * (1 - Real.exp (a 0 - a T)) ≤ tr.m 0 * (1 - Real.exp (-Δv / p.v_e)) := by
      simp only [hV_def, explicitDualHJB, sub_zero] at hdual
      change tr.m 0 * (1 - Real.exp (a 0 - a T)) ≤ tr.m 0 - tr.m T at hdual
      rw [hmT_eq] at hdual
      linarith
    have h2 : 1 - Real.exp (a 0 - a T) ≤ 1 - Real.exp (-Δv / p.v_e) :=
      le_of_mul_le_mul_left h1 hm0pos
    have h3 : Real.exp (-Δv / p.v_e) ≤ Real.exp (a 0 - a T) := by linarith
    have h4 := Real.exp_le_exp.mp h3
    have hneg : -Δv / p.v_e = -(Δv / p.v_e) := by ring
    rw [hneg] at h4
    linarith [h4]
  have hST_pos : 0 < hcwSpecSup p.n T := aux_82_sens_pos p T hT
  have hST0 : hcwSpecSup p.n T ≠ 0 := ne_of_gt hST_pos
  have ha_diff : a T - a 0 =
      (vecNorm diff - hcwPertDriftIntegral p.n p.δ_pert T) /
        (p.v_e * hcwSpecSup p.n T) := by
    have hdot : vecDot lam diff = vecDot lam (tr.r T) - vecDot lam r_coast_T :=
      aux_84_vecDot_sub_left lam (tr.r T) r_coast_T
    have hdot' : vecDot lam (tr.r T) = vecNorm diff + vecDot lam r_coast_T := by
      linarith [hdot, hdotdiff]
    have h1 : a T = (vecDot lam (tr.r T) + hcwPertDriftIntegral p.n p.δ_pert 0) /
        (p.v_e * hcwSpecSup p.n T) := by
      simp [ha_def, dualHJBPhase, aux_84_coast_zero]
    have h2 : a 0 = (vecDot lam r_coast_T + hcwPertDriftIntegral p.n p.δ_pert T) /
        (p.v_e * hcwSpecSup p.n T) := by
      simp [ha_def, dualHJBPhase, hrcoast_def]
    have hdrift0 : hcwPertDriftIntegral p.n p.δ_pert 0 = 0 := by
      simp [hcwPertDriftIntegral]
    rw [h1, h2, hdrift0, hdot']
    field_simp [hve0, hST0]
    ring
  have hnorm_le : (vecNorm diff - hcwPertDriftIntegral p.n p.δ_pert T) /
      hcwSpecSup p.n T ≤ Δv := by
    have h1 : p.v_e * (a T - a 0) ≤ Δv := by
      have h2 := mul_le_mul_of_nonneg_left ha_le (le_of_lt hv_e)
      have heq : p.v_e * (Δv / p.v_e) = Δv := by field_simp [hve0]
      rw [heq] at h2
      exact h2
    rw [ha_diff] at h1
    have heq : p.v_e * ((vecNorm diff - hcwPertDriftIntegral p.n p.δ_pert T) /
        (p.v_e * hcwSpecSup p.n T)) =
        (vecNorm diff - hcwPertDriftIntegral p.n p.δ_pert T) /
          hcwSpecSup p.n T := by field_simp [hve0, hST0]
    rw [heq] at h1
    exact h1
  have hRle : R_KOZ ≤ kozDist K (tr.r T) (r_deb T) := by
    have hsafe' : R_KOZ ^ 2 ≤ kozQuad K.P (vecSub (tr.r T) (r_deb T)) := hsafeT
    have h := Real.sqrt_le_sqrt hsafe'
    rw [Real.sqrt_sq hR] at h
    exact h
  have htri : kozDist K (tr.r T) (r_deb T) ≤ kozDist K r_coast_T (r_deb T) +
      Real.sqrt K.lamMax * vecNorm diff :=
    aux_81_kozDist_triangle K (tr.r T) r_coast_T (r_deb T)
  have hsqrtpos : 0 < Real.sqrt K.lamMax := Real.sqrt_pos.mpr (aux_81_lamMax_pos K)
  have hnormdiff_ge : (R_KOZ - kozDist K r_coast_T (r_deb T)) / Real.sqrt K.lamMax ≤
      vecNorm diff := by
    rw [div_le_iff₀ hsqrtpos]
    linarith [hRle, htri]
  have hlb_le : hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T) ≤ Δv := by
    have h1 : ((R_KOZ - kozDist K r_coast_T (r_deb T)) / Real.sqrt K.lamMax -
        hcwPertDriftIntegral p.n p.δ_pert T) / hcwSpecSup p.n T ≤
        (vecNorm diff - hcwPertDriftIntegral p.n p.δ_pert T) /
          hcwSpecSup p.n T := by
      gcongr
    have h2 : hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T) =
        ((R_KOZ - kozDist K r_coast_T (r_deb T)) / Real.sqrt K.lamMax -
          hcwPertDriftIntegral p.n p.δ_pert T) / hcwSpecSup p.n T := rfl
    rw [h2]
    exact le_trans h1 hnorm_le
  refine ⟨hlb_le, ?_⟩
  have hexpmono : Real.exp (-Δv / p.v_e) ≤
      Real.exp (-(hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T)) / p.v_e) := by
    apply Real.exp_le_exp.mpr
    have hdiv : hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T) / p.v_e ≤ Δv / p.v_e := by
      gcongr
    have hneg1 : -Δv / p.v_e = -(Δv / p.v_e) := by ring
    have hneg2 : -(hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T)) / p.v_e =
        -((hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T)) / p.v_e) := by ring
    rw [hneg1, hneg2]
    linarith [hdiv]
  have hmass : tr.m 0 * (1 - Real.exp
        (-(hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T)) / p.v_e)) ≤
      tr.m 0 * (1 - Real.exp (-Δv / p.v_e)) :=
    mul_le_mul_of_nonneg_left (by linarith [hexpmono]) (le_of_lt hm0pos)
  rw [hmT_eq]
  have heq : tr.m 0 - tr.m 0 * Real.exp (-Δv / p.v_e) =
      tr.m 0 * (1 - Real.exp (-Δv / p.v_e)) := by ring
  linarith [hmass, heq]

private lemma aux_84_one_sub_cos_le (θ : ℝ) : 1 - Real.cos θ ≤ θ ^ 2 / 2 := by
  have h1 : 1 - Real.cos θ = 2 * Real.sin (θ / 2) ^ 2 := by
    have hc := Real.cos_two_mul (θ / 2)
    have hs := Real.sin_sq_add_cos_sq (θ / 2)
    have heq : 2 * (θ / 2) = θ := by ring
    rw [heq] at hc
    nlinarith
  have h2 : |Real.sin (θ / 2)| ≤ |θ / 2| := Real.abs_sin_le_abs
  have h3 : Real.sin (θ / 2) ^ 2 ≤ (θ / 2) ^ 2 := by
    nlinarith [sq_abs (Real.sin (θ / 2)), sq_abs (θ / 2), abs_nonneg (Real.sin (θ / 2)),
      abs_nonneg (θ / 2)]
  nlinarith

private lemma aux_84_cos_le_quad (u : ℝ) (hu0 : 0 ≤ u) (hu1 : u ≤ Real.pi / 2) :
    Real.cos u ≤ 1 - (3 / 10 : ℝ) * u ^ 2 := by
  set f : ℝ → ℝ := fun x => 1 - (3 / 10 : ℝ) * x ^ 2 - Real.cos x
  have hderiv : ∀ x ∈ Set.Icc (0 : ℝ) (Real.pi / 2),
      HasDerivAt f (Real.sin x - (3 / 5 : ℝ) * x) x := by
    intro x _
    have h1 : HasDerivAt (fun x : ℝ => (1 : ℝ) - (3 / 10 : ℝ) * x ^ 2) (-(3 / 5 : ℝ) * x) x := by
      have hp : HasDerivAt (fun y : ℝ => (3 / 10 : ℝ) * y ^ 2) ((3 / 10 : ℝ) * (2 * x)) x := by
        simpa using (hasDerivAt_pow 2 x).const_mul (3 / 10 : ℝ)
      have hsub := (hasDerivAt_const x (1 : ℝ)).sub hp
      refine hsub.congr_deriv ?_
      ring
    convert h1.sub (Real.hasDerivAt_cos x) using 1
    ring
  have hmono : MonotoneOn f (Set.Icc (0 : ℝ) (Real.pi / 2)) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    · exact fun x hx => (hderiv x hx).continuousAt.continuousWithinAt
    · intro x hx
      exact (hderiv x (interior_subset hx)).differentiableAt.differentiableWithinAt
    · intro x hx
      have hx' : x ∈ Set.Icc (0 : ℝ) (Real.pi / 2) := interior_subset hx
      rw [(hderiv x hx').deriv]
      have hsin : (2 / Real.pi) * x ≤ Real.sin x := Real.mul_le_sin hx'.1 hx'.2
      have hpi : Real.pi < 3.1416 := Real.pi_lt_d4
      have hpi_pos : 0 < Real.pi := Real.pi_pos
      have hcoef : (3 / 5 : ℝ) ≤ 2 / Real.pi := by
        rw [le_div_iff₀ hpi_pos]; linarith
      nlinarith [hx'.1]
  have hf0 : f 0 = 0 := by simp [f]
  have hfu : f 0 ≤ f u := hmono ⟨le_rfl, by positivity⟩ ⟨hu0, hu1⟩ hu0
  dsimp only [f] at hfu
  linarith

private lemma aux_84_spec_le_frob (n τ : ℝ) (hn : 0 < n) :
    let θ := n * τ
    let tr := Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 + (4 * Real.sin θ - 3 * θ) ^ 2
    hcwSpecNorm n τ ≤ Real.sqrt tr / n := by
  intro θ tr
  unfold hcwSpecNorm
  set a := Real.sin θ
  set b := 2 * (1 - Real.cos θ)
  set d := 4 * Real.sin θ - 3 * θ
  set det := a * d + b ^ 2
  have htr_nn : 0 ≤ tr := by
    dsimp only [tr]; nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
  have hsq_le : Real.sqrt (tr ^ 2 - 4 * det ^ 2) ≤ tr := by
    rw [Real.sqrt_le_left htr_nn]
    nlinarith [sq_nonneg det]
  have hhalf : (tr + Real.sqrt (tr ^ 2 - 4 * det ^ 2)) / 2 ≤ tr := by linarith
  exact div_le_div_of_nonneg_right (Real.sqrt_le_sqrt hhalf) hn.le

private lemma aux_84_spec_bound_first_half (n τ : ℝ) (hn : 0 < n)
    (hθ0 : 0 ≤ n * τ) (hθ1 : n * τ ≤ Real.pi / 2) :
    hcwSpecNorm n τ ≤ ((3 / 2 : ℝ) * (n * τ) + (4 / 5 : ℝ) * (n * τ) ^ 2) / n := by
  set θ := n * τ
  have hsin_le : Real.sin θ ≤ θ := Real.sin_le hθ0
  have hsin_ge : (2 / Real.pi) * θ ≤ Real.sin θ := Real.mul_le_sin hθ0 hθ1
  have hsin_nn : 0 ≤ Real.sin θ := Real.sin_nonneg_of_nonneg_of_le_pi hθ0 (by linarith [Real.pi_pos])
  have hcos_le : 1 - Real.cos θ ≤ θ ^ 2 / 2 := aux_84_one_sub_cos_le θ
  have hcos_nn : 0 ≤ 1 - Real.cos θ := by linarith [Real.cos_le_one θ]
  have hpi : Real.pi < 3.1416 := Real.pi_lt_d4
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have h2pi : (1 / 2 : ℝ) ≤ 2 / Real.pi := by rw [le_div_iff₀ hpi_pos]; linarith
  have hd_lo : -θ ≤ 4 * Real.sin θ - 3 * θ := by nlinarith
  have hd_hi : 4 * Real.sin θ - 3 * θ ≤ θ := by linarith
  have hd_sq : (4 * Real.sin θ - 3 * θ) ^ 2 ≤ θ ^ 2 := by nlinarith
  have ha_sq : Real.sin θ ^ 2 ≤ θ ^ 2 := by nlinarith
  have hb_sq : 2 * (2 * (1 - Real.cos θ)) ^ 2 ≤ 2 * θ ^ 4 := by nlinarith
  have htr_le : Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 + (4 * Real.sin θ - 3 * θ) ^ 2 ≤
      ((3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2) ^ 2 := by
    have hθ_ub : θ ≤ 1.571 := by linarith [Real.pi_lt_d4]
    have hpoly : 2 * θ ^ 2 + 2 * θ ^ 4 ≤ ((3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2) ^ 2 := by
      have hdiff : ((3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2) ^ 2 - (2 * θ ^ 2 + 2 * θ ^ 4) =
          θ ^ 2 * ((1 / 4 : ℝ) + (12 / 5 : ℝ) * θ - (34 / 25 : ℝ) * θ ^ 2) := by ring
      have hfac : 0 ≤ (1 / 4 : ℝ) + (12 / 5 : ℝ) * θ - (34 / 25 : ℝ) * θ ^ 2 := by nlinarith
      nlinarith [sq_nonneg θ]
    linarith
  have hrhs_nn : 0 ≤ (3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2 := by nlinarith [sq_nonneg θ]
  have hfrob := aux_84_spec_le_frob n τ hn
  have hsq : Real.sqrt (Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 +
      (4 * Real.sin θ - 3 * θ) ^ 2) ≤ (3 / 2 : ℝ) * θ + (4 / 5 : ℝ) * θ ^ 2 := by
    rw [Real.sqrt_le_left hrhs_nn]; exact htr_le
  exact le_trans hfrob (div_le_div_of_nonneg_right hsq hn.le)

private lemma aux_84_poly_quad_le (u : ℝ) (hu0 : 0 ≤ u) (hu_ub : u ≤ 1.571) :
    u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) +
      (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤ (11 - (22 / 5 : ℝ) * u) ^ 2 := by
  have hdiff : (11 - (22 / 5 : ℝ) * u) ^ 2 -
      (u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) +
        (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
      271 / 1600 + u * (77421 / 10000 - (1144529 / 250000) * u) := by ring
  have hfac : 0 ≤ 77421 / 10000 - (1144529 / 250000 : ℝ) * u := by linarith
  have hprod : 0 ≤ u * (77421 / 10000 - (1144529 / 250000 : ℝ) * u) := mul_nonneg hu0 hfac
  linarith

private lemma aux_84_poly_comb_le (u : ℝ) (hu0 : 0 ≤ u) (hcase : u ≤ 1 / 2) :
    let C : ℝ := (109 / 10 : ℝ) ^ 2
    u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 + (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤
      12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2 ∧
    C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) ≤
      C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 := by
  intro C
  constructor
  · have hu2 : u ^ 2 ≤ 1 / 4 := by
      calc u ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := by gcongr
        _ = 1 / 4 := by norm_num
    have hu4 : u ^ 4 ≤ (1 / 4 : ℝ) * u ^ 2 := by
      calc u ^ 4 = u ^ 2 * u ^ 2 := by ring
        _ ≤ (1 / 4 : ℝ) * u ^ 2 := mul_le_mul_of_nonneg_right hu2 (sq_nonneg u)
    have hdiff : (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) -
        (u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 +
          (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
        3 / 320 + (421 / 10000) * u + (60471 / 250000) * u ^ 2 - (18 / 25) * u ^ 4 := by ring
    have hu4_b : (18 / 25 : ℝ) * u ^ 4 ≤ (18 / 100 : ℝ) * u ^ 2 := by linarith
    have hu_nn : 0 ≤ (421 / 10000 : ℝ) * u := by positivity
    have hu2_nn : 0 ≤ (15471 / 250000 : ℝ) * u ^ 2 := by positivity
    linarith
  · have hdiff : C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 -
        C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) =
        148157 / 10000 + u * (2414649 / 200 - (1273427 / 500) * u) := by
      dsimp only [C]; ring
    have hfac : 0 ≤ 2414649 / 200 - (1273427 / 500 : ℝ) * u := by linarith
    have hprod : 0 ≤ u * (2414649 / 200 - (1273427 / 500 : ℝ) * u) := mul_nonneg hu0 hfac
    linarith

private lemma aux_84_poly_tail_le (u : ℝ) (hcase : 1 / 2 ≤ u) (hu_ub : u ≤ 1.571) :
    u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) + (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤
      (109 / 10 : ℝ) ^ 2 := by
  have hdiff : (109 / 10 : ℝ) ^ 2 -
      (u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) + (9425 / 1000 - (5546 / 1000) * u) ^ 2) =
      -3233 / 1600 + u * (1045421 / 10000 - (5984529 / 250000) * u) := by ring
  have hfac : 66 ≤ 1045421 / 10000 - (5984529 / 250000 : ℝ) * u := by linarith
  have hprod : 33 ≤ u * (1045421 / 10000 - (5984529 / 250000 : ℝ) * u) := by nlinarith
  linarith

private lemma aux_84_spec_cap_from_tr_det (tr det C : ℝ) (htr2C : tr ≤ 2 * C)
    (hpoly : C * tr ≤ C ^ 2 + det ^ 2) :
    (tr + Real.sqrt (tr ^ 2 - 4 * det ^ 2)) / 2 ≤ C := by
  have hsqrt_le : Real.sqrt (tr ^ 2 - 4 * det ^ 2) ≤ 2 * C - tr := by
    rw [Real.sqrt_le_left (by linarith)]
    have hdiff : (2 * C - tr) ^ 2 - (tr ^ 2 - 4 * det ^ 2) = 4 * (C ^ 2 + det ^ 2 - C * tr) := by
      ring
    linarith
  linarith

private lemma aux_84_second_half_tr_ub (n τ : ℝ)
    (hθ0 : Real.pi / 2 ≤ n * τ) (hθ1 : n * τ ≤ Real.pi) :
    let θ := n * τ
    let u := Real.pi - θ
    let tr := Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 + (4 * Real.sin θ - 3 * θ) ^ 2
    0 ≤ u ∧ u ≤ 1.571 ∧
    Real.sin θ ≤ u ∧
    4 - u ^ 2 ≤ 2 * (1 - Real.cos θ) ∧
    4 * Real.sin θ - 3 * θ ≤ 0 ∧
    -(4 * Real.sin θ - 3 * θ) ≤ 9425 / 1000 - (5546 / 1000) * u ∧
    tr ≤ u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 + (9425 / 1000 - (5546 / 1000) * u) ^ 2 ∧
    u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 + (9425 / 1000 - (5546 / 1000) * u) ^ 2 ≤
      u ^ 2 + (32 - (782 / 100 : ℝ) * u ^ 2) + (9425 / 1000 - (5546 / 1000) * u) ^ 2 := by
  intro θ u tr
  have hu0 : 0 ≤ u := by linarith
  have hu1 : u ≤ Real.pi / 2 := by linarith
  have hu_ub : u ≤ 1.571 := by linarith [Real.pi_lt_d4]
  have hsin_eq : Real.sin θ = Real.sin u := by
    have : θ = Real.pi - u := by dsimp only [u]; ring
    rw [this, Real.sin_pi_sub]
  have hcos_eq : Real.cos θ = -Real.cos u := by
    have : θ = Real.pi - u := by dsimp only [u]; ring
    rw [this, Real.cos_pi_sub]
  have ha_nn : 0 ≤ Real.sin θ := by
    rw [hsin_eq]; exact Real.sin_nonneg_of_nonneg_of_le_pi hu0 (by linarith [Real.pi_pos])
  have ha_le : Real.sin θ ≤ u := by rw [hsin_eq]; exact Real.sin_le hu0
  have ha_ge : (2 / Real.pi) * u ≤ Real.sin θ := by rw [hsin_eq]; exact Real.mul_le_sin hu0 hu1
  have hcos_u_le : Real.cos u ≤ 1 - (3 / 10 : ℝ) * u ^ 2 := aux_84_cos_le_quad u hu0 hu1
  have hcos_u_ge : 1 - u ^ 2 / 2 ≤ Real.cos u := by linarith [aux_84_one_sub_cos_le u]
  have hb_eq : 2 * (1 - Real.cos θ) = 2 * (1 + Real.cos u) := by rw [hcos_eq]; ring
  have hb_le : 2 * (1 - Real.cos θ) ≤ 4 - (3 / 5 : ℝ) * u ^ 2 := by linarith
  have hb_ge : 4 - u ^ 2 ≤ 2 * (1 - Real.cos θ) := by linarith
  have hb_nn : 0 ≤ 2 * (1 - Real.cos θ) := by linarith [Real.cos_le_one θ]
  have hpi_lt : Real.pi < 3.1416 := Real.pi_lt_d4
  have hpi_gt : 3.1415 < Real.pi := Real.pi_gt_d4
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have h8pi : (5546 / 1000 : ℝ) ≤ 3 + 8 / Real.pi := by
    have : (2546 / 1000 : ℝ) ≤ 8 / Real.pi := by rw [le_div_iff₀ hpi_pos]; linarith
    linarith
  have hd_neg : 4 * Real.sin θ - 3 * θ ≤ 0 := by
    have hsin1 : Real.sin θ ≤ 1 := Real.sin_le_one _
    linarith
  have hd_abs_le : -(4 * Real.sin θ - 3 * θ) ≤ 9425 / 1000 - (5546 / 1000) * u := by
    have h1 : -(4 * Real.sin θ - 3 * θ) = 3 * Real.pi - 3 * u - 4 * Real.sin θ := by
      dsimp only [u]; ring
    have h2 : 4 * ((2 / Real.pi) * u) ≤ 4 * Real.sin θ := by linarith
    have h3 : 3 * u + 4 * ((2 / Real.pi) * u) = (3 + 8 / Real.pi) * u := by ring
    nlinarith
  have htr_ub : tr ≤ u ^ 2 + 2 * (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 +
      (9425 / 1000 - (5546 / 1000) * u) ^ 2 := by
    have h1 : Real.sin θ ^ 2 ≤ u ^ 2 := pow_le_pow_left₀ ha_nn ha_le 2
    have h2 : (2 * (1 - Real.cos θ)) ^ 2 ≤ (4 - (3 / 5 : ℝ) * u ^ 2) ^ 2 :=
      pow_le_pow_left₀ hb_nn hb_le 2
    have h3 : (4 * Real.sin θ - 3 * θ) ^ 2 ≤ (9425 / 1000 - (5546 / 1000) * u) ^ 2 := by
      have hpos : 0 ≤ -(4 * Real.sin θ - 3 * θ) := by linarith
      have heq : (4 * Real.sin θ - 3 * θ) ^ 2 = (-(4 * Real.sin θ - 3 * θ)) ^ 2 := by ring
      rw [heq]
      exact pow_le_pow_left₀ hpos hd_abs_le 2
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
    linarith [hdiff, hu4]
  exact ⟨hu0, hu_ub, ha_le, hb_ge, hd_neg, hd_abs_le, htr_ub, htr_quad⟩

private lemma aux_84_spec_bound_second_half (n τ : ℝ) (hn : 0 < n)
    (hθ0 : Real.pi / 2 ≤ n * τ) (hθ1 : n * τ ≤ Real.pi) :
    hcwSpecNorm n τ ≤ (11 - (22 / 5 : ℝ) * (Real.pi - n * τ)) / n ∧
    hcwSpecNorm n τ ≤ (109 / 10 : ℝ) / n := by
  obtain ⟨hu0, hu_ub, ha_le, hb_ge, hd_neg, hd_abs_le, htr_ub, htr_quad⟩ :=
    aux_84_second_half_tr_ub n τ hθ0 hθ1
  set θ := n * τ
  set u := Real.pi - θ
  set tr := Real.sin θ ^ 2 + 2 * (2 * (1 - Real.cos θ)) ^ 2 + (4 * Real.sin θ - 3 * θ) ^ 2
  set det := Real.sin θ * (4 * Real.sin θ - 3 * θ) + (2 * (1 - Real.cos θ)) ^ 2
  constructor
  · have hrhs_nn : 0 ≤ 11 - (22 / 5 : ℝ) * u := by linarith only [hu_ub]
    have hpoly := aux_84_poly_quad_le u hu0 hu_ub
    have hsq : Real.sqrt tr ≤ 11 - (22 / 5 : ℝ) * u :=
      (Real.sqrt_le_left hrhs_nn).mpr (le_trans htr_ub (le_trans htr_quad hpoly))
    exact le_trans (aux_84_spec_le_frob n τ hn) (div_le_div_of_nonneg_right hsq hn.le)
  · unfold hcwSpecNorm
    apply div_le_div_of_nonneg_right _ hn.le
    rw [Real.sqrt_le_left (by norm_num : (0 : ℝ) ≤ 109 / 10)]
    set C : ℝ := (109 / 10 : ℝ) ^ 2
    have hCpos : 0 ≤ C := by dsimp only [C]; norm_num
    have htr_le_2C : tr ≤ 2 * C := by
      have h1 : (11 - (22 / 5 : ℝ) * u) ^ 2 ≤ 121 := by
        have hnn : 0 ≤ 11 - (22 / 5 : ℝ) * u := by linarith only [hu_ub]
        have hle11 : 11 - (22 / 5 : ℝ) * u ≤ 11 := by linarith only [hu0]
        exact le_trans (pow_le_pow_left₀ hnn hle11 2) (by norm_num)
      have htr_le_121 : tr ≤ 121 :=
        le_trans htr_ub (le_trans htr_quad (le_trans (aux_84_poly_quad_le u hu0 hu_ub) h1))
      exact le_trans htr_le_121 (by dsimp only [C]; norm_num)
    have hdet_poly : C * tr ≤ C ^ 2 + det ^ 2 := by
      by_cases hcase : u ≤ 1 / 2
      · obtain ⟨htr_small_ub', hcomb⟩ := aux_84_poly_comb_le u hu0 hcase
        have htr_small_ub : tr ≤ 12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2 :=
          le_trans htr_ub htr_small_ub'
        have hb_lo_nn : 0 ≤ 4 - u ^ 2 := by
          have hsq : u ^ 2 ≤ 1 / 4 := le_trans (pow_le_pow_left₀ hu0 hcase 2) (by norm_num)
          linarith only [hsq]
        have hdet_ge : 16 - (107 / 10 : ℝ) * u ≤ det := by
          have h1 : (4 - u ^ 2) ^ 2 ≤ (2 * (1 - Real.cos θ)) ^ 2 :=
            pow_le_pow_left₀ hb_lo_nn hb_ge 2
          have h2 : -(u * (9425 / 1000 - (5546 / 1000) * u)) ≤
              Real.sin θ * (4 * Real.sin θ - 3 * θ) := by
            have hm : Real.sin θ * -(4 * Real.sin θ - 3 * θ) ≤
                u * (9425 / 1000 - (5546 / 1000) * u) :=
              mul_le_mul ha_le hd_abs_le (by linarith only [hd_neg]) hu0
            linarith only [hm]
          have h3 : 16 - (107 / 10 : ℝ) * u ≤
              (4 - u ^ 2) ^ 2 - u * (9425 / 1000 - (5546 / 1000) * u) := by
            have hdiff : ((4 - u ^ 2) ^ 2 - u * (9425 / 1000 - (5546 / 1000) * u)) -
                (16 - (107 / 10 : ℝ) * u) =
                u * (1275 / 1000 - (2454 / 1000) * u) + u ^ 4 := by ring
            have hprod : 0 ≤ u * (1275 / 1000 - (2454 / 1000 : ℝ) * u) :=
              mul_nonneg hu0 (by linarith only [hcase])
            have hu4_nn : 0 ≤ u ^ 4 := by positivity
            linarith only [hdiff, hprod, hu4_nn]
          dsimp only [det]; linarith only [h1, h2, h3]
        have hdet_sq : (16 - (107 / 10 : ℝ) * u) ^ 2 ≤ det ^ 2 :=
          pow_le_pow_left₀ (by linarith only [hcase]) hdet_ge 2
        have hCtr : C * tr ≤ C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) :=
          mul_le_mul_of_nonneg_left htr_small_ub hCpos
        change C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) ≤
          C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 at hcomb
        calc C * tr ≤ C * (12084 / 100 - (1045 / 10 : ℝ) * u + (224 / 10 : ℝ) * u ^ 2) := hCtr
          _ ≤ C ^ 2 + (16 - (107 / 10 : ℝ) * u) ^ 2 := hcomb
          _ ≤ C ^ 2 + det ^ 2 := by gcongr
      · push Not at hcase
        have htr_small : tr ≤ C :=
          le_trans htr_ub (le_trans htr_quad (aux_84_poly_tail_le u hcase.le hu_ub))
        have hCtr : C * tr ≤ C ^ 2 := by
          simpa [sq] using mul_le_mul_of_nonneg_left htr_small hCpos
        exact le_trans hCtr (le_add_of_nonneg_right (sq_nonneg det))
    exact aux_84_spec_cap_from_tr_det tr det C htr_le_2C hdet_poly

private lemma aux_84_target5_part3 :
    ∀ (p : OrbitalParams) (K : KOZMatrix) (r_deb : ℝ → Vec3)
      (tr : RelTraj (5739 / 2)),
      p.n = 109482 / 100000000 → p.δ_pert = 115 / 10000000 →
      K.lamMax = 1 → SatisfiesPerturbedHCW p (5739 / 2) tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 (5739 / 2)) →
      kozDist K (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ≤ 45 →
      InKOZSafe K 1000 (tr.r (5739 / 2)) (r_deb (5739 / 2)) →
      81 / 1000 < hcwDualDvLB p K 1000 (5739 / 2)
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ∧
        81 / 1000 < ∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t ∧
        100747 / 1000000 - (∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t) <
          20 / 1000 := by
  intro p K r_deb tr hn_eq hδ_eq hKlam htr hcont hkoz hsafe
  let T : ℝ := 5739 / 2
  have hTpos : 0 < T := by norm_num [T]
  have hpart2 := aux_84_target5_part2 p K 1000 (5739 / 2) r_deb tr
    (by norm_num) hTpos htr hcont hsafe
  have hlb_le := hpart2.1
  have hn_pos : 0 < p.n := p.hn
  have hnT_le_pi : p.n * T ≤ Real.pi := by
    have hpi : 3.14159 < Real.pi := by
      have := Real.pi_gt_d6; linarith
    rw [hn_eq]; norm_num [T] at *; linarith
  have hS_ub : hcwSpecSup p.n T ≤ (109 / 10 : ℝ) / p.n := by
    apply csSup_le
    · exact ⟨hcwSpecNorm p.n 0, ⟨0, ⟨le_rfl, hTpos.le⟩, rfl⟩⟩
    · rintro _ ⟨s, ⟨hs0, hsT⟩, rfl⟩
      have hθ0 : 0 ≤ p.n * s := mul_nonneg hn_pos.le hs0
      have hθT : p.n * s ≤ Real.pi := le_trans (mul_le_mul_of_nonneg_left hsT hn_pos.le) hnT_le_pi
      by_cases hmid : p.n * s ≤ Real.pi / 2
      · have h1 := aux_84_spec_bound_first_half p.n s hn_pos hθ0 hmid
        have hθ_ub : p.n * s ≤ 1.571 := by linarith [Real.pi_lt_d4]
        have h2 : (3 / 2 : ℝ) * (p.n * s) + (4 / 5 : ℝ) * (p.n * s) ^ 2 ≤ 109 / 10 := by nlinarith
        exact le_trans h1 (div_le_div_of_nonneg_right h2 hn_pos.le)
      · push Not at hmid
        exact (aux_84_spec_bound_second_half p.n s hn_pos hmid.le hθT).2
  set T_mid : ℝ := Real.pi / (2 * p.n)
  set T_pi : ℝ := Real.pi / p.n
  have hT_le_Tpi : T ≤ T_pi := by
    rw [le_div_iff₀ hn_pos]; linarith
  have hTmid_nn : 0 ≤ T_mid := by positivity
  have hint_le_pi : ∫ s in (0 : ℝ)..T, hcwSpecNorm p.n s ≤
      ∫ s in (0 : ℝ)..T_pi, hcwSpecNorm p.n s := by
    have hcont_s := aux_78_hcwSpecNorm_continuous p.n
    have hadd := intervalIntegral.integral_add_adjacent_intervals
      (hcont_s.intervalIntegrable (μ := MeasureTheory.volume) 0 T)
      (hcont_s.intervalIntegrable (μ := MeasureTheory.volume) T T_pi)
    have htail_nn : 0 ≤ ∫ s in T..T_pi, hcwSpecNorm p.n s :=
      intervalIntegral.integral_nonneg hT_le_Tpi (fun s _ => aux_78_hcwSpecNorm_nonneg p.n s hn_pos)
    linarith
  have hcont_s := aux_78_hcwSpecNorm_continuous p.n
  have hsplit : ∫ s in (0 : ℝ)..T_pi, hcwSpecNorm p.n s =
      (∫ s in (0 : ℝ)..T_mid, hcwSpecNorm p.n s) +
      (∫ s in T_mid..T_pi, hcwSpecNorm p.n s) :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hcont_s.intervalIntegrable 0 T_mid) (hcont_s.intervalIntegrable T_mid T_pi)).symm
  have hint1 : ∫ s in (0 : ℝ)..T_mid, hcwSpecNorm p.n s ≤
      ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3) / p.n ^ 2 := by
    set g1 : ℝ → ℝ := fun s => ((3 / 2 : ℝ) * (p.n * s) + (4 / 5 : ℝ) * (p.n * s) ^ 2) / p.n
    have hg1_cont : Continuous g1 := by dsimp only [g1]; fun_prop
    have hle : ∫ s in (0 : ℝ)..T_mid, hcwSpecNorm p.n s ≤ ∫ s in (0 : ℝ)..T_mid, g1 s := by
      apply intervalIntegral.integral_mono_on hTmid_nn
        (hcont_s.intervalIntegrable 0 T_mid) (hg1_cont.intervalIntegrable _ _)
      intro s hs
      have hθ0 : 0 ≤ p.n * s := mul_nonneg hn_pos.le hs.1
      have hθ1 : p.n * s ≤ Real.pi / 2 := by
        have := mul_le_mul_of_nonneg_left hs.2 hn_pos.le
        have heq : p.n * T_mid = Real.pi / 2 := by dsimp only [T_mid]; field_simp [hn_pos.ne']
        linarith
      exact aux_84_spec_bound_first_half p.n s hn_pos hθ0 hθ1
    set G1 : ℝ → ℝ := fun s => ((3 / 4 : ℝ) * (p.n * s) ^ 2 + (4 / 15 : ℝ) * (p.n * s) ^ 3) / p.n ^ 2
    have hFTC : ∫ s in (0 : ℝ)..T_mid, g1 s = G1 T_mid - G1 0 := by
      apply intervalIntegral.integral_eq_sub_of_hasDerivAt
      · intro s _
        have hlin : HasDerivAt (fun x : ℝ => p.n * x) p.n s := by
          simpa using (hasDerivAt_id s).const_mul p.n
        have hd1 : HasDerivAt (fun x : ℝ => (p.n * x) ^ 2) (2 * (p.n * s) * p.n) s := by
          refine ((hasDerivAt_pow 2 (p.n * s)).comp s hlin).congr_deriv ?_
          norm_num
        have hd2 : HasDerivAt (fun x : ℝ => (p.n * x) ^ 3) (3 * (p.n * s) ^ 2 * p.n) s := by
          refine ((hasDerivAt_pow 3 (p.n * s)).comp s hlin).congr_deriv ?_
          norm_num
        have hsum := ((hd1.const_mul (3 / 4 : ℝ)).add (hd2.const_mul (4 / 15 : ℝ))).div_const (p.n ^ 2)
        refine hsum.congr_deriv ?_
        dsimp only [g1]; field_simp [hn_pos.ne']; ring
      · exact hg1_cont.intervalIntegrable _ _
    have hG1_eq : G1 T_mid - G1 0 =
        ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3) / p.n ^ 2 := by
      dsimp only [G1, T_mid]
      have : p.n * (Real.pi / (2 * p.n)) = Real.pi / 2 := by field_simp [hn_pos.ne']
      rw [this]; ring
    linarith
  have hint2 : ∫ s in T_mid..T_pi, hcwSpecNorm p.n s ≤
      (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) / p.n ^ 2 := by
    have hmid_le_pi : T_mid ≤ T_pi := by
      dsimp only [T_mid, T_pi]
      rw [div_le_div_iff₀ (by positivity) hn_pos]; nlinarith [Real.pi_pos]
    set g2 : ℝ → ℝ := fun s => (11 - (22 / 5 : ℝ) * (Real.pi - p.n * s)) / p.n
    have hg2_cont : Continuous g2 := by dsimp only [g2]; fun_prop
    have hle : ∫ s in T_mid..T_pi, hcwSpecNorm p.n s ≤ ∫ s in T_mid..T_pi, g2 s := by
      apply intervalIntegral.integral_mono_on hmid_le_pi
        (hcont_s.intervalIntegrable T_mid T_pi) (hg2_cont.intervalIntegrable _ _)
      intro s hs
      have hθ0 : Real.pi / 2 ≤ p.n * s := by
        have := mul_le_mul_of_nonneg_left hs.1 hn_pos.le
        have heq : p.n * T_mid = Real.pi / 2 := by dsimp only [T_mid]; field_simp [hn_pos.ne']
        linarith
      have hθ1 : p.n * s ≤ Real.pi := by
        have := mul_le_mul_of_nonneg_left hs.2 hn_pos.le
        have heq : p.n * T_pi = Real.pi := by dsimp only [T_pi]; field_simp [hn_pos.ne']
        linarith
      exact (aux_84_spec_bound_second_half p.n s hn_pos hθ0 hθ1).1
    set G2 : ℝ → ℝ := fun s =>
      (-11 * (Real.pi - p.n * s) + (11 / 5 : ℝ) * (Real.pi - p.n * s) ^ 2) / p.n ^ 2
    have hFTC : ∫ s in T_mid..T_pi, g2 s = G2 T_pi - G2 T_mid := by
      apply intervalIntegral.integral_eq_sub_of_hasDerivAt
      · intro s _
        have hu : HasDerivAt (fun x : ℝ => Real.pi - p.n * x) (-p.n) s := by
          simpa using ((hasDerivAt_id s).const_mul p.n).const_sub Real.pi
        have hd1 := hu.const_mul (-11 : ℝ)
        have hd2 : HasDerivAt (fun x : ℝ => (11 / 5 : ℝ) * (Real.pi - p.n * x) ^ 2)
            ((11 / 5 : ℝ) * (2 * (Real.pi - p.n * s) * (-p.n))) s := by
          simpa using ((hasDerivAt_pow 2 (Real.pi - p.n * s)).comp s hu).const_mul (11 / 5 : ℝ)
        have hsum := (hd1.add hd2).div_const (p.n ^ 2)
        refine hsum.congr_deriv ?_
        dsimp only [g2]; field_simp [hn_pos.ne']; ring
      · exact hg2_cont.intervalIntegrable _ _
    have hG2_eq : G2 T_pi - G2 T_mid =
        (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) / p.n ^ 2 := by
      dsimp only [G2, T_mid, T_pi]
      have h1 : p.n * (Real.pi / p.n) = Real.pi := by field_simp [hn_pos.ne']
      have h2 : p.n * (Real.pi / (2 * p.n)) = Real.pi / 2 := by field_simp [hn_pos.ne']
      rw [h1, h2]; ring
    linarith
  have hpi_ub : Real.pi < 3.1416 := Real.pi_lt_d4
  have hpi_lb : 3.1415 < Real.pi := Real.pi_gt_d4
  have hnum_int : (3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3 +
      (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) ≤ 1474 / 100 := by
    nlinarith [sq_nonneg (Real.pi / 2)]
  have hint_ub : ∫ s in (0 : ℝ)..T, hcwSpecNorm p.n s ≤ (1474 / 100 : ℝ) / p.n ^ 2 := by
    have hsum_le : ∫ s in (0 : ℝ)..T_pi, hcwSpecNorm p.n s ≤
        ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3 +
          (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2)) / p.n ^ 2 := by
      rw [hsplit]
      have hadd := add_le_add hint1 hint2
      have heq : ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3) / p.n ^ 2 +
          (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2) / p.n ^ 2 =
          ((3 / 4 : ℝ) * (Real.pi / 2) ^ 2 + (4 / 15 : ℝ) * (Real.pi / 2) ^ 3 +
            (11 * (Real.pi / 2) - (11 / 5 : ℝ) * (Real.pi / 2) ^ 2)) / p.n ^ 2 := by ring
      linarith
    exact le_trans hint_le_pi (le_trans hsum_le (div_le_div_of_nonneg_right hnum_int (sq_nonneg _)))
  have hdrift_ub : hcwPertDriftIntegral p.n p.δ_pert T ≤
      (115 / 10000000 : ℝ) * ((1474 / 100 : ℝ) / (109482 / 100000000 : ℝ) ^ 2) := by
    simp only [hcwPertDriftIntegral]
    rw [hδ_eq]
    have h1 := mul_le_mul_of_nonneg_left hint_ub (by norm_num : (0 : ℝ) ≤ 115 / 10000000)
    have h2 : (1474 / 100 : ℝ) / p.n ^ 2 = (1474 / 100 : ℝ) / (109482 / 100000000 : ℝ) ^ 2 := by
      rw [hn_eq]
    rw [h2] at h1
    exact h1
  have hSpos : 0 < hcwSpecSup p.n T := aux_82_sens_pos p T hTpos
  have hlb81 : (81 : ℝ) / 1000 < hcwDualDvLB p K 1000 (5739 / 2)
      (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) := by
    have hlb_eq : hcwDualDvLB p K 1000 (5739 / 2)
        (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) =
        ((1000 - kozDist K (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2))) /
          Real.sqrt K.lamMax - hcwPertDriftIntegral p.n p.δ_pert T) / hcwSpecSup p.n T := rfl
    rw [hlb_eq, hKlam, Real.sqrt_one, lt_div_iff₀ hSpos]
    simp only [div_one]
    have hS_ub' : hcwSpecSup p.n T ≤ (109 / 10 : ℝ) / (109482 / 100000000 : ℝ) := by
      rw [← hn_eq]; exact hS_ub
    have hnum : (81 : ℝ) / 1000 * ((109 / 10 : ℝ) / (109482 / 100000000 : ℝ)) <
        (1000 - 45) - (115 / 10000000 : ℝ) * ((1474 / 100 : ℝ) / (109482 / 100000000 : ℝ) ^ 2) := by
      norm_num
    nlinarith [hS_ub', hdrift_ub, hkoz]
  refine ⟨hlb81, by linarith [hlb_le, hlb81], ?_⟩
  linarith [hlb_le, hlb81]

private lemma aux_84_target6_part7b :
    ∀ (R_KOZ c₁ α δ_gap Δ_tr : ℝ) (r_seq : ℕ → Vec3),
      0 < R_KOZ → c₁ < 0 → -R_KOZ < c₁ →
      1 + 2 * (-c₁) / R_KOZ < α → 0 < δ_gap →
      2 * (-c₁) * δ_gap + (α - 1) * δ_gap ^ 2 <
        (α - 1) * R_KOZ ^ 2 - 2 * (-c₁) * R_KOZ →
      Δ_tr < 2 * δ_gap → δ_gap < r_seq 0 1 →
      R_KOZ ^ 2 ≤ vecNormSq (r_seq 0) →
      camAnisoCost α c₁ (r_seq 0) < (-δ_gap - c₁) ^ 2 + α * (R_KOZ ^ 2 - δ_gap ^ 2) →
      (∀ k : ℕ, R_KOZ ^ 2 ≤ vecNormSq (r_seq (k + 1))) →
      (∀ k : ℕ, camAnisoCost α c₁ (r_seq (k + 1)) ≤ camAnisoCost α c₁ (r_seq k)) →
      (∀ k : ℕ, vecNorm (vecSub (r_seq (k + 1)) (r_seq k)) ≤ Δ_tr) →
      let r_star := ![0, -R_KOZ, 0];
      (∀ k : ℕ, δ_gap < r_seq k 1 ∧ (R_KOZ - c₁) ^ 2 ≤ camAnisoCost α c₁ (r_seq k)) ∧
      R_KOZ ^ 2 ≤ vecNormSq r_star ∧
      (∀ r : Vec3, R_KOZ ^ 2 ≤ vecNormSq r →
        camAnisoCost α c₁ r_star ≤ camAnisoCost α c₁ r) ∧
      ∀ k : ℕ, camAnisoCost α c₁ r_star + 4 * R_KOZ * (-c₁) ≤
        camAnisoCost α c₁ (r_seq k) := by
  intro R_KOZ c₁ α δ_gap Δ_tr r_seq hR hc₁ hc₁R hα_div hδ _hgap hΔlt hinit1 hsafe0 hcost0 hsafe_succ hcost_mono hstep
  have hα1 : 1 < α := by
    have hpos_div : 0 < 2 * (-c₁) / R_KOZ := div_pos (by linarith) hR
    linarith
  have hcond : 2 * (-c₁) * R_KOZ < (α - 1) * R_KOZ ^ 2 := by
    have h1 : 2 * (-c₁) / R_KOZ < α - 1 := by linarith
    have h2 : 2 * (-c₁) < (α - 1) * R_KOZ := (div_lt_iff₀ hR).mp h1
    have h3 := mul_lt_mul_of_pos_right h2 hR
    nlinarith [h3]
  have hΔnn : 0 ≤ Δ_tr := le_trans (aux_81_vecNorm_nonneg _) (hstep 0)
  have hsafe_all : ∀ k : ℕ, R_KOZ ^ 2 ≤ vecNormSq (r_seq k) := by
    intro k
    cases k with
    | zero => exact hsafe0
    | succ k => exact hsafe_succ k
  have hcost_all : ∀ k : ℕ, camAnisoCost α c₁ (r_seq k) <
      (-δ_gap - c₁) ^ 2 + α * (R_KOZ ^ 2 - δ_gap ^ 2) := by
    intro k
    induction k with
    | zero => exact hcost0
    | succ k ih => exact lt_of_le_of_lt (hcost_mono k) ih
  have hgt : ∀ k : ℕ, δ_gap < r_seq k 1 := by
    intro k
    induction k with
    | zero => exact hinit1
    | succ k ih =>
      have hcoord := aux_84_coord1_sq_le (vecSub (r_seq (k + 1)) (r_seq k))
      rw [aux_84_vecSub_one, aux_82_vecNormSq_eq] at hcoord
      have hnorm := hstep k
      have hnonneg := aux_81_vecNorm_nonneg (vecSub (r_seq (k + 1)) (r_seq k))
      have hsq : (r_seq (k + 1) 1 - r_seq k 1) ^ 2 ≤ Δ_tr ^ 2 := by
        have hpow : (vecNorm (vecSub (r_seq (k + 1)) (r_seq k))) ^ 2 ≤ Δ_tr ^ 2 :=
          pow_le_pow_left₀ hnonneg hnorm 2
        linarith [hcoord, hpow]
      have habs : |r_seq (k + 1) 1 - r_seq k 1| ≤ Δ_tr :=
        abs_le_of_sq_le_sq hsq hΔnn
      have hlow : -δ_gap < r_seq (k + 1) 1 := by
        have h := abs_le.mp habs
        linarith [ih, h.1, hΔlt]
      have hnot := aux_80_cam_forbidden_slab α c₁ R_KOZ δ_gap (r_seq (k + 1))
        hα1 hc₁ hR hδ (hsafe_all (k + 1)) (hcost_all (k + 1))
      by_contra hcon
      exact hnot ⟨le_of_lt hlow, le_of_not_gt hcon⟩
  have hstar_norm : vecNormSq ![0, -R_KOZ, 0] = R_KOZ ^ 2 := by
    simp [vecNormSq, vecDot]
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k
    refine ⟨hgt k, ?_⟩
    have hr1 : 0 ≤ r_seq k 1 := by linarith [hgt k, hδ]
    exact aux_82_cam_pos_lower_bound α c₁ R_KOZ (r_seq k) hα1 hc₁ hR hcond hr1 (hsafe_all k)
  · rw [hstar_norm]
  · intro r hr
    rw [aux_80_camAnisoCost_star]
    exact aux_80_cam_lower_bound α c₁ R_KOZ r (le_of_lt hα1) (le_of_lt hc₁)
      (le_of_lt hR) (le_of_lt hc₁R) hr
  · intro k
    rw [aux_80_camAnisoCost_gap]
    have hr1 : 0 ≤ r_seq k 1 := by linarith [hgt k, hδ]
    exact aux_82_cam_pos_lower_bound α c₁ R_KOZ (r_seq k) hα1 hc₁ hR hcond hr1 (hsafe_all k)


-- ============================================================================
-- Public Certified Theorems (target_1 .. target_7)
-- ============================================================================

theorem target_1 :
    -- Part 1: Exact analytical HCW coasting solution & conservation of Jacobi energy + drift rate
    (∀ (n : ℝ) (r₀ v₀ : Vec3), 0 < n →
      hcwCoastPos n r₀ v₀ 0 = r₀ ∧
      hcwCoastVel n r₀ v₀ 0 = v₀ ∧
      (∀ τ : ℝ,
        (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastPos n r₀ v₀ s i) (hcwCoastVel n r₀ v₀ τ i) τ) ∧
        (∀ i : Fin 3, HasDerivAt (fun s => hcwCoastVel n r₀ v₀ s i)
          (hcwAccel n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) i) τ) ∧
        hcwEnergy n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwEnergy n r₀ v₀ ∧
        hcwDriftRate n (hcwCoastPos n r₀ v₀ τ) (hcwCoastVel n r₀ v₀ τ) = hcwDriftRate n r₀ v₀)) ∧
    -- Part 2: Tsiolkovsky variable-mass propellant balance & impulse-mass lower bound
    (∀ (p : OrbitalParams) (T : ℝ) (tr : RelTraj T),
      0 ≤ T →
      SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc (0 : ℝ) T) →
      let Δv : ℝ := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t
      tr.m T = tr.m 0 * Real.exp (- Δv / p.v_e) ∧
      tr.m 0 - tr.m T = tr.m 0 * (1 - Real.exp (- Δv / p.v_e)) ∧
      tr.m T ≤ tr.m 0 ∧
      tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e) ∧
    -- Part 3: Strict non-convexity of the Keep-Out Ellipsoid (KOZ) safe set
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_deb : Vec3),
      0 < R_KOZ →
      ∃ r₁ r₂ : Vec3,
        InKOZSafe K R_KOZ r₁ r_deb ∧
        InKOZSafe K R_KOZ r₂ r_deb ∧
        ¬ InKOZSafe K R_KOZ (vecScale (1 / 2) (vecAdd r₁ r₂)) r_deb)  :=
  ⟨aux_49_hcw_part1, aux_49_tsiol_part, aux_49_koz_part⟩

theorem target_2 : -- Part 1: Perturbed HCW coasting deviation Grönwall tube under bounded J2/SRP perturbation
    (∀ (p : OrbitalParams) (T t_f : ℝ) (tr coast : RelTraj T),
      0 ≤ t_f → t_f ≤ T →
      IsCoastingFrom p T t_f tr coast →
      ∀ t ∈ Set.Icc t_f T,
        vecNorm (vecSub (coast.r t) (hcwCoastPos p.n (tr.r t_f) (tr.v t_f) (t - t_f))) ≤
          hcwPertTube p.n p.δ_pert (t - t_f)) ∧
    -- Part 2: Post-Commit Passive Drift-Safety Invariance Theorem (any thruster failure t_f ∈ [t_commit, T])
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ t_commit T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ →
      0 < t_commit →
      t_commit ≤ T →
      (∀ t_f ∈ Set.Icc t_commit T, SatisfiesDriftBarrier p K R_KOZ T r_deb t_f (tr.r t_f) (tr.v t_f)) →
      ∀ t_f ∈ Set.Icc t_commit T, ∀ coast : RelTraj T,
        IsCoastingFrom p T t_f tr coast →
        ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (coast.r t) (r_deb t)) ∧
    -- Part 3: Scalar Control Barrier Function (CBF) differential forward-invariance on the KOZ
    (∀ (K : KOZMatrix) (R_KOZ t_f T α : ℝ) (r r_deb : ℝ → Vec3),
      t_f ≤ T →
      InKOZSafe K R_KOZ (r t_f) (r_deb t_f) →
      (∀ t ∈ Set.Icc t_f T,
        ∃ dh : ℝ,
          HasDerivAt (fun s => kozQuad K.P (vecSub (r s) (r_deb s)) - R_KOZ ^ 2) dh t ∧
          0 ≤ dh + α * (kozQuad K.P (vecSub (r t) (r_deb t)) - R_KOZ ^ 2)) →
      ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (r t) (r_deb t)) ∧
    -- Part 4: Necessity Counterexample / Naive Single-Point Clearance Failure Witness
    (∃ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
        (tr coast : RelTraj T) (t_f t_hit : ℝ),
      0 < R_KOZ ∧ 0 < T ∧
      t_f ∈ Set.Icc (0 : ℝ) T ∧ t_hit ∈ Set.Icc t_f T ∧
      SatisfiesPerturbedHCW p T tr ∧
      (∀ t ∈ Set.Icc (0 : ℝ) T, InKOZSafe K R_KOZ (tr.r t) (r_deb t)) ∧
      IsCoastingFrom p T t_f tr coast ∧
      ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit)) := aux_47_target2_exact

theorem target_3 : -- Part 1: Lossless Convexification Zero-Gap & Bang-Bang (Max-Min) Switching under Transversality
    (∀ (p_v : Vec3) (p_m m v_e T_min T_max : ℝ) (u_star : Vec3) (Γ_star : ℝ),
      0 < m → 0 < v_e → 0 < T_min → T_min ≤ T_max →
      p_v ≠ vecZero →
      IsRelaxedHamiltonianMax p_v p_m m v_e T_min T_max u_star Γ_star →
      u_star = vecScale (Γ_star / vecNorm p_v) p_v ∧
      vecNorm u_star = Γ_star ∧
      T_min ≤ vecNorm u_star ∧ vecNorm u_star ≤ T_max ∧
      (0 < switchingFunction p_v p_m m v_e → Γ_star = T_max) ∧
      (switchingFunction p_v p_m m v_e < 0 → Γ_star = T_min)) ∧
    -- Part 2: Dual HJB Global Propellant Lower-Bound Certificate (across all branches)
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
        (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3) (V : ℝ → Vec3 → Vec3 → ℝ → ℝ)
        (V_max_T : ℝ),
      0 ≤ T →
      IsDualHJBCertificate p K R_KOZ T r_deb V →
      (∀ m_T : ℝ, 0 < m_T → m_T ≤ m₀ → V T r_T v_T m_T ≤ V_max_T) →
      ∀ tr : RelTraj T,
        IsFeasibleCAMTraj p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T tr →
        V 0 r₀ v₀ m₀ - V_max_T ≤ tr.m 0 - tr.m T) ∧
    -- Part 3: Equal-Radius Opposite-Side Asymmetric Cost Witness (α > 1, c₁ < 0)
    (∃ (K : KOZMatrix) (R_KOZ : ℝ) (r_deb : Vec3)
        (r_left r_right : ℝ → Vec3) (α c₁ : ℝ),
      0 < R_KOZ ∧ 1 < α ∧ c₁ < 0 ∧
      ContinuousOn r_left (Set.Icc (0 : ℝ) 1) ∧
      ContinuousOn r_right (Set.Icc (0 : ℝ) 1) ∧
      r_left 0 = r_right 0 ∧ r_left 1 = r_right 1 ∧
      (∀ t ∈ Set.Icc (0 : ℝ) 1, InKOZSafe K R_KOZ (r_left t) r_deb) ∧
      (∀ t ∈ Set.Icc (0 : ℝ) 1, InKOZSafe K R_KOZ (r_right t) r_deb) ∧
      vecNormSq (vecSub (r_left (1 / 2)) r_deb) = vecNormSq (vecSub (r_right (1 / 2)) r_deb) ∧
      (r_left (1 / 2) 1 - r_deb 1 < 0 ∧ 0 < r_right (1 / 2) 1 - r_deb 1) ∧
      ¬ InKOZSafe K R_KOZ (vecScale (1 / 2) (vecAdd (r_left (1 / 2)) (r_right (1 / 2)))) r_deb ∧
      0 < camAnisoCost α c₁ (r_left (1 / 2)) ∧
      camAnisoCost α c₁ (r_left (1 / 2)) < camAnisoCost α c₁ (r_right (1 / 2))) :=
  ⟨aux_48_t3_part1_exact, aux_48_t3_part2_exact, aux_46_t3_part3⟩

theorem target_4 :
    -- 1. Perturbed HCW dynamics and Tsiolkovsky propellant balance
    (∀ (p : OrbitalParams) (T : ℝ) (tr : RelTraj T),
      0 ≤ T →
      SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc (0 : ℝ) T) →
      let Δv : ℝ := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t
      tr.m T = tr.m 0 * Real.exp (- Δv / p.v_e) ∧
      tr.m 0 - tr.m T ≤ p.T_max * T / p.v_e) ∧
    -- 2. Post-Commit Passive Drift-Safety Invariance under thruster failure t_f ∈ [t_commit, T]
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ t_commit T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ →
      0 < t_commit →
      t_commit ≤ T →
      (∀ t_f ∈ Set.Icc t_commit T, SatisfiesDriftBarrier p K R_KOZ T r_deb t_f (tr.r t_f) (tr.v t_f)) →
      ∀ t_f ∈ Set.Icc t_commit T, ∀ coast : RelTraj T,
        IsCoastingFrom p T t_f tr coast →
        ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (coast.r t) (r_deb t)) ∧
    -- 3. Pointwise Lossless Convexification Zero-Gap on the relaxed second-order thrust cone
    (∀ (p_v : Vec3) (p_m m v_e T_min T_max : ℝ) (u_star : Vec3) (Γ_star : ℝ),
      0 < m → 0 < v_e → 0 < T_min → T_min ≤ T_max →
      p_v ≠ vecZero →
      IsRelaxedHamiltonianMax p_v p_m m v_e T_min T_max u_star Γ_star →
      vecNorm u_star = Γ_star ∧ T_min ≤ vecNorm u_star ∧ vecNorm u_star ≤ T_max) ∧
    -- 4. Dual HJB Propellant Lower-Bound Gap Comparison (unconstrained comparison trajectory tr_num)
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3)
        (r₀ v₀ : Vec3) (m₀ : ℝ) (r_T v_T : Vec3) (V : ℝ → Vec3 → Vec3 → ℝ → ℝ)
        (V_max_T : ℝ) (tr_num : RelTraj T),
      0 ≤ T →
      IsDualHJBCertificate p K R_KOZ T r_deb V →
      (∀ m_T : ℝ, 0 < m_T → m_T ≤ m₀ → V T r_T v_T m_T ≤ V_max_T) →
      ∀ tr_alt : RelTraj T,
        IsFeasibleCAMTraj p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T tr_alt →
        (tr_num.m 0 - tr_num.m T) - (tr_alt.m 0 - tr_alt.m T) ≤
          (tr_num.m 0 - tr_num.m T) - (V 0 r₀ v₀ m₀ - V_max_T)) := by
  refine ⟨?_, aux_47_target2_exact.2.1, ?_, ?_⟩
  · intro p T tr hT hhcw hcont
    have h := aux_49_tsiol_part p T tr hT hhcw hcont
    exact ⟨h.1, h.2.2.2⟩
  · intro p_v p_m m v_e T_min T_max u_star Γ_star hm hv hTmin hTle hpv hmax
    have h := aux_48_t3_part1_exact p_v p_m m v_e T_min T_max u_star Γ_star hm hv hTmin hTle hpv hmax
    exact ⟨h.2.1, h.2.2.1, h.2.2.2.1⟩
  · intro p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T V V_max_T tr_num hT hcert hVmax tr_alt halt
    have h := aux_48_t3_part2_exact p K R_KOZ T r_deb r₀ v₀ m₀ r_T v_T V V_max_T hT hcert hVmax tr_alt halt
    linarith

theorem target_5 :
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
      p.n = 109482 / 100000000 → p.δ_pert = 115 / 10000000 →
      K.lamMax = 1 → SatisfiesPerturbedHCW p (5739 / 2) tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 (5739 / 2)) →
      kozDist K (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ≤ 45 →
      InKOZSafe K 1000 (tr.r (5739 / 2)) (r_deb (5739 / 2)) →
      81 / 1000 < hcwDualDvLB p K 1000 (5739 / 2)
          (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ∧
        81 / 1000 < ∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t ∧
        100747 / 1000000 - (∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t) <
          20 / 1000) :=
  ⟨aux_84_target5_part1, aux_84_target5_part2, aux_84_target5_part3⟩

theorem target_6 :
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r : Vec3),
      0 ≤ R_KOZ → InKOZSafe K R_KOZ r_ref r_deb →
      InLinearizedKOZ K R_KOZ r_ref r_deb r → InKOZSafe K R_KOZ r r_deb) ∧
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r₁ r₂ : Vec3) (θ : ℝ),
      θ ∈ Set.Icc 0 1 →
      InLinearizedKOZ K R_KOZ r_ref r_deb r₁ →
      InLinearizedKOZ K R_KOZ r_ref r_deb r₂ →
      InLinearizedKOZ K R_KOZ r_ref r_deb
        (vecAdd (vecScale (1 - θ) r₁) (vecScale θ r₂))) ∧
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb : Vec3),
      0 ≤ R_KOZ → InKOZSafe K R_KOZ r_ref r_deb →
      InLinearizedKOZ K R_KOZ r_ref r_deb r_ref) ∧
    (∀ (K : KOZMatrix) (R_KOZ ε : ℝ) (r_ref r_deb r : Vec3),
      0 ≤ R_KOZ → 0 ≤ ε → R_KOZ + ε ≤ kozDist K r_ref r_deb →
      Real.sqrt K.lamMax * vecNorm (vecSub r r_ref) ≤ ε →
      InLinearizedKOZ K R_KOZ r_ref r_deb r ∧ InKOZSafe K R_KOZ r r_deb) ∧
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_deb : Vec3) (r_seq : ℕ → Vec3),
      0 ≤ R_KOZ → InKOZSafe K R_KOZ (r_seq 0) r_deb →
      (∀ k : ℕ, InLinearizedKOZ K R_KOZ (r_seq k) r_deb (r_seq (k + 1))) →
      ∀ k : ℕ, InKOZSafe K R_KOZ (r_seq k) r_deb) ∧
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_ref r_deb r : Vec3),
      0 < R_KOZ → InKOZSafe K R_KOZ r_ref r_deb →
      kozInner K.P (vecSub r_ref r_deb) (vecSub r r_deb) ≤ 0 →
      ¬ InLinearizedKOZ K R_KOZ r_ref r_deb r) ∧
    (∀ (R_KOZ c₁ α δ_gap Δ_tr : ℝ) (r_seq : ℕ → Vec3),
      0 < R_KOZ → c₁ < 0 → -R_KOZ < c₁ →
      1 + 2 * (-c₁) / R_KOZ < α → 0 < δ_gap →
      2 * (-c₁) * δ_gap + (α - 1) * δ_gap ^ 2 <
        (α - 1) * R_KOZ ^ 2 - 2 * (-c₁) * R_KOZ →
      Δ_tr < 2 * δ_gap → δ_gap < r_seq 0 1 →
      R_KOZ ^ 2 ≤ vecNormSq (r_seq 0) →
      camAnisoCost α c₁ (r_seq 0) < (-δ_gap - c₁) ^ 2 + α * (R_KOZ ^ 2 - δ_gap ^ 2) →
      (∀ k : ℕ, R_KOZ ^ 2 ≤ vecNormSq (r_seq (k + 1))) →
      (∀ k : ℕ, camAnisoCost α c₁ (r_seq (k + 1)) ≤ camAnisoCost α c₁ (r_seq k)) →
      (∀ k : ℕ, vecNorm (vecSub (r_seq (k + 1)) (r_seq k)) ≤ Δ_tr) →
      let r_star := ![0, -R_KOZ, 0];
      (∀ k : ℕ, δ_gap < r_seq k 1 ∧
        (R_KOZ - c₁) ^ 2 ≤ camAnisoCost α c₁ (r_seq k)) ∧
      R_KOZ ^ 2 ≤ vecNormSq r_star ∧
      (∀ r : Vec3, R_KOZ ^ 2 ≤ vecNormSq r →
        camAnisoCost α c₁ r_star ≤ camAnisoCost α c₁ r) ∧
      ∀ k : ℕ, camAnisoCost α c₁ r_star + 4 * R_KOZ * (-c₁) ≤
        camAnisoCost α c₁ (r_seq k)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro K R_KOZ r_ref r_deb r hR hsafe hlin
    exact aux_81_koz_outer_safe K R_KOZ r_ref r_deb r hR hsafe hlin
  · intro K R_KOZ r_ref r_deb r₁ r₂ θ hθ h₁ h₂
    exact aux_81_koz_linearized_convex K R_KOZ r_ref r_deb r₁ r₂ θ hθ.1 hθ.2 h₁ h₂
  · intro K R_KOZ r_ref r_deb hR hsafe
    exact aux_81_koz_self_feas K R_KOZ r_ref r_deb hR hsafe
  · intro K R_KOZ ε r_ref r_deb r hR hε hdist hstep
    exact aux_82_koz_strict_ball K R_KOZ ε r_ref r_deb r hR hε hdist hstep
  · intro K R_KOZ r_deb r_seq hR h0 hstep k
    induction k with
    | zero => exact h0
    | succ k ih =>
        exact aux_81_koz_outer_safe K R_KOZ (r_seq k) r_deb (r_seq (k + 1)) hR ih (hstep k)
  · intro K R_KOZ r_ref r_deb r hR hsafe hinner
    have hquad : 0 < kozQuad K.P (vecSub r_ref r_deb) :=
      lt_of_lt_of_le (pow_pos hR 2) hsafe
    have hdistpos : 0 < kozDist K r_ref r_deb := Real.sqrt_pos.mpr hquad
    exact aux_80_koz_halfspace_obstruction K R_KOZ r_ref r_deb r hR hsafe hdistpos hinner
  · intro R_KOZ c₁ α δ_gap Δ_tr r_seq hR hc1 hc1b hα hδ hgap hΔ hδseq hsq0 hcost0 hsq hcostmono hstep
    have h := aux_84_target6_part7b R_KOZ c₁ α δ_gap Δ_tr r_seq hR hc1 hc1b hα hδ hgap hΔ hδseq hsq0 hcost0 hsq hcostmono hstep
    obtain ⟨h1, h2, h3, h4⟩ := h
    exact ⟨h1, h2, h3, h4⟩

theorem target_7 :
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ t_commit T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ →
      0 < t_commit →
      t_commit ≤ T →
      (∀ t_f ∈ Set.Icc t_commit T, SatisfiesDriftBarrier p K R_KOZ T r_deb t_f (tr.r t_f) (tr.v t_f)) →
      ∀ t_f ∈ Set.Icc t_commit T, ∀ (coast : RelTraj T),
        IsCoastingFrom p T t_f tr coast → ∀ t ∈ Set.Icc t_f T, InKOZSafe K R_KOZ (coast.r t) (r_deb t)) ∧
    (∀ (p_v : Vec3) (p_m m v_e T_min T_max : ℝ) (u_star : Vec3) (Γ_star : ℝ),
      0 < m → 0 < v_e → 0 < T_min → T_min ≤ T_max → p_v ≠ vecZero →
      IsRelaxedHamiltonianMax p_v p_m m v_e T_min T_max u_star Γ_star →
      vecNorm u_star = Γ_star ∧ T_min ≤ vecNorm u_star ∧ vecNorm u_star ≤ T_max) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3) (lam : Vec3) (a_ref : ℝ),
      0 < T → vecNorm lam ≤ 1 →
      IsDualHJBCertificate p K R_KOZ T r_deb (explicitDualHJB p T lam a_ref)) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (R_KOZ T : ℝ) (r_deb : ℝ → Vec3) (tr : RelTraj T),
      0 ≤ R_KOZ → 0 < T → SatisfiesPerturbedHCW p T tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T) →
      InKOZSafe K R_KOZ (tr.r T) (r_deb T) →
      let r_coast_T := hcwCoastPos p.n (tr.r 0) (tr.v 0) T;
      let Δv := ∫ t in (0 : ℝ)..T, vecNorm (tr.u t) / tr.m t;
      hcwDualDvLB p K R_KOZ T r_coast_T (r_deb T) ≤ Δv) ∧
    (∀ (p : OrbitalParams) (K : KOZMatrix) (r_deb : ℝ → Vec3) (tr : RelTraj (5739 / 2)),
      p.n = 109482 / 100000000 → p.δ_pert = 115 / 10000000 →
      K.lamMax = 1 → SatisfiesPerturbedHCW p (5739 / 2) tr →
      ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 (5739 / 2)) →
      kozDist K (hcwCoastPos p.n (tr.r 0) (tr.v 0) (5739 / 2)) (r_deb (5739 / 2)) ≤ 45 →
      InKOZSafe K 1000 (tr.r (5739 / 2)) (r_deb (5739 / 2)) →
      let Δv := ∫ t in (0 : ℝ)..(5739 / 2), vecNorm (tr.u t) / tr.m t;
      81 / 1000 < Δv ∧ 100747 / 1000000 - Δv < 20 / 1000) ∧
    (∀ (K : KOZMatrix) (R_KOZ : ℝ) (r_deb : Vec3) (r_seq : ℕ → Vec3),
      0 ≤ R_KOZ → InKOZSafe K R_KOZ (r_seq 0) r_deb →
      (∀ k : ℕ, InLinearizedKOZ K R_KOZ (r_seq k) r_deb (r_seq (k + 1))) →
      ∀ k : ℕ, InKOZSafe K R_KOZ (r_seq k) r_deb) ∧
    (∀ (R_KOZ c₁ α δ_gap Δ_tr : ℝ) (r_seq : ℕ → Vec3),
      0 < R_KOZ → c₁ < 0 → -R_KOZ < c₁ →
      1 + 2 * (-c₁) / R_KOZ < α → 0 < δ_gap →
      2 * (-c₁) * δ_gap + (α - 1) * δ_gap ^ 2 <
        (α - 1) * R_KOZ ^ 2 - 2 * (-c₁) * R_KOZ →
      Δ_tr < 2 * δ_gap → δ_gap < r_seq 0 1 →
      R_KOZ ^ 2 ≤ vecNormSq (r_seq 0) →
      camAnisoCost α c₁ (r_seq 0) < (-δ_gap - c₁) ^ 2 + α * (R_KOZ ^ 2 - δ_gap ^ 2) →
      (∀ k : ℕ, R_KOZ ^ 2 ≤ vecNormSq (r_seq (k + 1))) →
      (∀ k : ℕ, camAnisoCost α c₁ (r_seq (k + 1)) ≤ camAnisoCost α c₁ (r_seq k)) →
      (∀ k : ℕ, vecNorm (vecSub (r_seq (k + 1)) (r_seq k)) ≤ Δ_tr) →
      let r_star := ![0, -R_KOZ, 0];
      (∀ k : ℕ, δ_gap < r_seq k 1 ∧
        camAnisoCost α c₁ r_star + 4 * R_KOZ * (-c₁) ≤
          camAnisoCost α c₁ (r_seq k)) ∧
      ∀ r : Vec3, R_KOZ ^ 2 ≤ vecNormSq r →
        camAnisoCost α c₁ r_star ≤ camAnisoCost α c₁ r) := by
  refine ⟨target_2.2.1, ?_, target_5.1, ?_, ?_,
    target_6.2.2.2.2.1, ?_⟩
  · intro p_v p_m m v_e T_min T_max u_star Γ_star hm hve hTmin hle hpv hmax
    have h := target_3.1 p_v p_m m v_e T_min T_max u_star Γ_star hm hve hTmin hle hpv hmax
    exact ⟨h.2.1, h.2.2.1, h.2.2.2.1⟩
  · intro p K R_KOZ T r_deb tr hR hT htr hcont hsafe
    exact (aux_84_target5_part2 p K R_KOZ T r_deb tr hR hT htr hcont hsafe).1
  · intro p K r_deb tr hn hδ hlam htr hcont hdist hsafe
    have h := aux_84_target5_part3 p K r_deb tr hn hδ hlam htr hcont hdist hsafe
    exact ⟨h.2.1, h.2.2⟩
  · intro R_KOZ c₁ α δ_gap Δ_tr r_seq hR hc1 hc1b hα hδ hgap hΔ hδseq hsq0 hcost0 hsq hcostmono hstep
    have h := target_6.2.2.2.2.2.2 R_KOZ c₁ α δ_gap Δ_tr r_seq hR hc1 hc1b hα hδ hgap hΔ hδseq hsq0 hcost0 hsq hcostmono hstep
    obtain ⟨h1, _h2, h3, h4⟩ := h
    exact ⟨fun k => ⟨(h1 k).1, h4 k⟩, h3⟩

end Bounty

end
