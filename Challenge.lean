module

public import Mathlib

/-!
# Perturbed LEO/GEO Passive Drift-Safety, Lossless Convexification, Constructive Dual HJB Lower Bounds, and Anisotropic Cost-Sublevel Trapping (Challenge Specification)

Statement-only specification of `Bounty.target_1` through `Bounty.target_7` for Palomar Registry
comparison against `Solution.lean`.

## Modeling Scope
Relative orbital motion is modeled by linearized Hill-Clohessy-Wiltshire (HCW) equations augmented
with an explicit bounded L-infinity perturbation term `δ_pert` enclosing differential J2, radial
two-body remainder, solar radiation pressure (SRP), and 550 km atmospheric drag accelerations,
coupled to variable-mass Tsiolkovsky propulsion and non-convex Keep-Out Ellipsoid (KOZ)
constraints. All seven theorem bodies carry intentional `sorry` placeholders here and are proved
without `sorry` in `Solution.lean`.

## Literature Attribution & Novelty Calibration
Several constituent results formalized here are classical or established in the astrodynamics and
control literature---specifically HCW coasting dynamics and invariants (Hill 1878; Clohessy &
Wiltshire 1960), Tsiolkovsky propellant balance, passive drift-safety concepts (Fehse 2003; Breger
& How 2008), scalar Control Barrier Function forward invariance (Ames et al. 2019), second-order-cone
pointwise lossless convexification (Lawden 1963; Acikmese & Ploen 2007), reachable-set impulsive
fuel-optimal control (Koenig & D'Amico 2018), classical smooth HJB verification and convex duality
(Vinter 1993; Fleming & Soner 2006), and tangent-hyperplane keep-out outer-convexification in
SCvx/SCP (Morgan, Chung, & Hadaegh 2014; Mao, Szmuk, & Acikmese 2016). The formalization integrates
these into a unified perturbed-HCW certification package: a Gronwall post-commit passive
drift-safety barrier, an exact HCW spectral-norm `C^1` directional dual HJB subsolution family
yielding a certified fuel lower bound across differentiable trajectories with continuous thrust
norm within the `δ_pert` envelope (instantiated to a 550 km LEO tudatpy+pygmo+SLSQP conjunction
benchmark at `r_max = 1100 m` with 550 km drag), and a static 3D anisotropic cost-sublevel
trapping proxy with closed-form global minimizer; wider literature priority for individual
analytical estimates is not claimed.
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
-- Target Theorems (target_1 .. target_7)
-- ============================================================================

/-- **Theorem 2.1 (HCW Relative Dynamics, Tsiolkovsky Propellant Balance, and Non-Convex KOZ).**
(1) For every `n > 0` and initial LVLH state `(r₀, v₀)`, the closed-form unperturbed Clohessy-Wiltshire
coasting solution `(hcwCoastPos, hcwCoastVel)` satisfies the HCW ODEs for all `τ ∈ ℝ` and conserves
both the Jacobi relative energy `hcwEnergy` and secular drift invariant `hcwDriftRate`.
(2) For every `p : OrbitalParams`, `T ≥ 0`, and `tr` satisfying `SatisfiesPerturbedHCW p T tr` with
`ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T)`, exact Tsiolkovsky mass depletion
`m(T) = m(0) exp(-Δv / v_e)`, monotonicity `m(T) ≤ m(0)`, and the thrust-impulse ceiling
`m(0) - m(T) ≤ T_max * T / v_e` hold.
(3) For every `K : KOZMatrix`, `R_KOZ > 0`, and debris position `r_deb`, the Keep-Out Ellipsoid safe
set `InKOZSafe K R_KOZ · r_deb` is strictly non-convex (two safe points exist whose midpoint violates KOZ). -/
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
        ¬ InKOZSafe K R_KOZ (vecScale (1 / 2) (vecAdd r₁ r₂)) r_deb) := by
  sorry

/-- **Theorem 3.1 (Post-Commit Passive Drift-Safety Invariance under Thruster Failure).**
(1) For any `p : OrbitalParams`, `0 ≤ t_f ≤ T`, and zero-thrust coasting branch `coast` satisfying
`IsCoastingFrom p T t_f tr coast`, the position deviation from nominal HCW coasting is bounded by
`hcwPertTube p.n p.δ_pert (t - t_f)` for all `t ∈ [t_f, T]`.
(2) For `R_KOZ ≥ 0` and minimum commit epoch `0 < t_commit ≤ T`, if `tr` satisfies
`SatisfiesDriftBarrier` at every post-commit failure epoch `t_f ∈ [t_commit, T]`, then every
zero-thrust post-failure coasting branch `coast` (`IsCoastingFrom p T t_f tr coast`) remains
`InKOZSafe` for all `t ∈ [t_f, T]`.
(3) Scalar differential Control Barrier Function (CBF) forward invariance: for `t_f ≤ T`, any
`α : ℝ`, initial safety `InKOZSafe K R_KOZ (r t_f) (r_deb t_f)`, and `dh + α * h(t) ≥ 0` on
`[t_f, T]`, `InKOZSafe K R_KOZ (r t) (r_deb t)` holds for all `t ∈ [t_f, T]`. (Note: this is a
first-order scalar comparison lemma on `h`; position-only KOZ barriers have relative degree 2 with
respect to HCW thrust `u`, requiring high-order/exponential CBFs for thrust synthesis.)
(4) Necessity / counterexample witness: there exist `R_KOZ > 0`, `T > 0`, `t_f ∈ [0, T]`, `t_hit ∈ [t_f, T]`,
and a feasible perturbed HCW trajectory `tr` that is KOZ-safe on `[0, T]` whose zero-thrust coasting
branch `coast` after failure at `t_f` violates `InKOZSafe` at `t_hit`. -/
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
      ¬ InKOZSafe K R_KOZ (coast.r t_hit) (r_deb t_hit)) := by
  sorry

/-- **Theorem 4.1 (Pointwise Lossless Convexification, Abstract Dual HJB Lower Bound, and Equal-Radius Asymmetric Branch Witness).**
(1) For `m > 0`, `v_e > 0`, `0 < T_min ≤ T_max`, and exogenous non-zero primer vector `p_v ≠ 0`,
any maximizer `(u*, Γ*)` of the relaxed second-order cone control Hamiltonian (`IsRelaxedHamiltonianMax`)
satisfies exact pointwise recovery `u* = (Γ* / ‖p_v‖) p_v`, `‖u*‖ = Γ* ∈ [T_min, T_max]`, and
bang-bang (max-min) switching determined by the sign of `switchingFunction p_v p_m m v_e`.
(2) For `T ≥ 0`, any `V` satisfying `IsDualHJBCertificate` with terminal upper bound
`V(T, r_T, v_T, m_T) ≤ V_max_T` for all `0 < m_T ≤ m₀` certifies the global propellant lower bound
`V(0, r₀, v₀, m₀) - V_max_T ≤ m(0) - m(T)` across all feasible CAM trajectories (`IsFeasibleCAMTraj`).
(3) Equal-radius opposite-side asymmetric cost witness: there exist `K`, `R_KOZ > 0`, `r_deb`,
strictly anisotropic `α > 1`, strictly asymmetric `c₁ < 0`, and two `ContinuousOn` KOZ-safe paths
`r_left, r_right` on `[0, 1]` sharing endpoints that pass at equal Euclidean radius on opposite
along-track sides of `r_deb` at `t = 1/2`, whose Euclidean midpoint violates `InKOZSafe`, and whose
anisotropic asymmetric costs strictly separate (`0 < camAnisoCost α c₁ (r_left (1/2)) < camAnisoCost α c₁ (r_right (1/2))`). -/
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
      camAnisoCost α c₁ (r_left (1 / 2)) < camAnisoCost α c₁ (r_right (1 / 2))) := by
  sorry

/-- **Corollary 4.1 (Summary Conjunction: Tsiolkovsky Balance, Post-Commit Drift-Safety, Pointwise Lossless Convexification, and Dual-HJB Gap).**
Convenience conjunction combining: (1) Tsiolkovsky propellant balance (`T ≥ 0`, `SatisfiesPerturbedHCW`,
`ContinuousOn` thrust norm); (2) post-commit passive drift-safety invariance (`R_KOZ ≥ 0`,
`0 < t_commit ≤ T`, `SatisfiesDriftBarrier` at all `t_f ∈ [t_commit, T]`, `IsCoastingFrom`);
(3) pointwise lossless convexification zero-gap on the relaxed second-order thrust cone (`m > 0`,
`v_e > 0`, `0 < T_min ≤ T_max`, `p_v ≠ 0`, `IsRelaxedHamiltonianMax`); and (4) dual HJB
lower-bound gap comparison (`T ≥ 0`, `IsDualHJBCertificate`, terminal bound `V(T, r_T, v_T, m_T) ≤ V_max_T`
for `0 < m_T ≤ m₀`, `IsFeasibleCAMTraj` on `tr_alt`). -/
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
  sorry

/-- **Theorem 5.1 (Exact Spectral-Norm Directional Dual HJB Family, Certified Fuel Lower Bound, and 550 km LEO Certification).**
(1) For `T > 0` and any unit-bounded direction `‖lam‖ ≤ 1`, the explicit closed-form `C^1`
(`C^{1,1}`, and `C^∞` away from `t = T`) function `explicitDualHJB p T lam a_ref` (built from the
exact HCW spectral norm `hcwSpecNorm`, its running supremum `hcwSpecSup`, and exact drift integral
`hcwPertDriftIntegral`) globally satisfies `IsDualHJBCertificate`.
(2) For `R_KOZ ≥ 0`, `T > 0`, and any `tr` satisfying `SatisfiesPerturbedHCW p T tr` with
`ContinuousOn (fun t => vecNorm (tr.u t)) (Set.Icc 0 T)` and terminal `InKOZSafe K R_KOZ (tr.r T) (r_deb T)`,
selecting the trajectory-adaptive direction `lam(tr) = (r(T) - r_coast_T) / ‖r(T) - r_coast_T‖`
inside `explicitDualHJB` and applying `target_3(2)` yields both the certified fuel lower bound
`hcwDualDvLB ≤ Δv` and the corresponding Tsiolkovsky propellant lower bound across all differentiable
trajectories with continuous thrust norm within the `δ_pert` envelope.
(3) Instantiation to the 550 km Starlink-altitude LEO conjunction parameters under the `r_max = 1100 m`
3D J2 Jacobian + radial 2-body + SRP + quiet-solar (`F_10.7 = 70`) 550 km atmospheric drag envelope
(`n = 0.00109482 rad/s`, `T = 2869.5 s`, `δ_pert = 1.15e-5 m/s²`, `K.lamMax = 1`, `SatisfiesPerturbedHCW`,
`ContinuousOn` thrust norm, unmaneuvered miss `≤ 45 m`, terminal `InKOZSafe` at `R_KOZ = 1000 m`):
certifies `hcwDualDvLB > 0.081 m/s`, `Δv > 0.081 m/s`, and lower-bound gap ceiling
`0.100747 - Δv < 0.020 m/s` relative to the converged numerical `pygmo` + SLSQP impulsive retrograde solution. -/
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
          20 / 1000) := by
  sorry

/-- **Theorem 6.1 (SCvx Outer-Convexification Safety Monotonicity, Trust-Region Feasibility, and Static 3D Anisotropic Sublevel-Barrier Trapping Proxy).**
(1) For `R_KOZ ≥ 0` and a KOZ-safe reference `r_ref`, `InLinearizedKOZ` implies `InKOZSafe`.
(2) For `θ ∈ [0, 1]`, `InLinearizedKOZ` is convex.
(3)-(5) Zero artificial infeasibility (`r_ref` is self-feasible for `R_KOZ ≥ 0`), perturbation-robust
trust-region strict feasibility inside a ball of radius `ε / √λ_max` (`R_KOZ ≥ 0`, `ε ≥ 0`, clearance
`≥ R_KOZ + ε`), and inductive multi-step SCvx safety invariance for all `k ∈ ℕ`.
(6) Half-space obstruction: for `R_KOZ > 0` and KOZ-safe `r_ref`, any point with
`⟨r_ref - r_deb, P (r - r_deb)⟩ ≤ 0` strictly violates `InLinearizedKOZ`.
(7) Static 3D anisotropic cost-sublevel barrier trapping proxy and closed-form global minimizer
(independent of `InLinearizedKOZ`, `KOZMatrix`, and HCW dynamics): for `R_KOZ > 0`, `-R_KOZ < c₁ < 0`,
`α > 1 + 2(-c₁)/R_KOZ`, `δ_gap > 0` satisfying the basin non-vacuity inequality
`2(-c₁)δ_gap + (α-1)δ_gap² < (α-1)R_KOZ² - 2(-c₁)R_KOZ` (identically equivalent to
`camAnisoCost α c₁ ![0, R_KOZ, 0] < (-δ_gap - c₁)² + α(R_KOZ² - δ_gap²)`, ensuring the suboptimal
starting basin is non-empty), and `Δ_tr < 2 δ_gap`, every sequence `r_seq` starting at
`r_seq 0 1 > δ_gap` with spherical KOZ feasibility `R_KOZ² ≤ vecNormSq (r_seq k)` for all `k`,
strict initial barrier-sublevel cap `camAnisoCost α c₁ (r_seq 0) < (-δ_gap - c₁)² + α(R_KOZ² - δ_gap²)`,
monotone descent `camAnisoCost α c₁ (r_seq (k+1)) ≤ camAnisoCost α c₁ (r_seq k)`, and step bound
`vecNorm (vecSub (r_seq (k+1)) (r_seq k)) ≤ Δ_tr` remains permanently trapped at `r_seq k 1 > δ_gap`
with `camAnisoCost α c₁ (r_seq k) ≥ (R_KOZ - c₁)²` and permanent suboptimality `≥ 4 R_KOZ (-c₁)`
relative to the certified global minimizer `r_star = ![0, -R_KOZ, 0]`. -/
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
  sorry

/-- **Corollary 7.1 (7-Way Summary Conjunction: Post-Commit Drift-Safety, Lossless Convexification, Spectral-Norm Dual HJB Lower Bound, and Anisotropic Sublevel-Barrier Trapping).**
Convenience 7-way conjunction uniting: (1) post-commit passive drift-safety invariance (`target_2`);
(2) pointwise lossless convexification zero-gap (`target_3`); (3) explicit spectral-norm directional
`C^1` dual HJB certificate (`target_5`); (4) trajectory-adaptive certified Δv lower bound (`target_5`);
(5) 550 km Starlink LEO certification under `r_max = 1100 m` + quiet-solar drag `δ_pert = 1.15e-5 m/s²`
(`target_5`); (6) inductive multi-step SCvx outer-convexification safety (`target_6`); and (7) static
3D anisotropic sublevel-barrier trapping with certified global minimizer `r_star = ![0, -R_KOZ, 0]` (`target_6`). -/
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
  sorry

end Bounty

end
