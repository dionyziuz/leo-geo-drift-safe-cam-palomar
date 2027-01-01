#!/usr/bin/env python3
"""Tudat + Pygmo + SLSQP LEO Starlink-Altitude (550 km) Conjunction & Drift-Safe CAM Benchmark (v3).

Propagates a 550 km LEO conjunction scenario under Earth spherical-harmonic J2 gravity,
Sun cannonball Solar Radiation Pressure (SRP) with Earth occultation, AND real Earth
ExponentialAtmosphere aerodynamic drag (C_D = 2.2, quiet F10.7=70 and active F10.7=200)
using `tudatpy 1.1.0`.

Computes:
1. Full J2 reference-orbit (radius & mean-motion n_eff) + differential J2 + Coriolis + 2-body
   + SRP + drag perturbation envelope, verified against osculating-LVLH nonlinear residuals.
2. Fixed-epoch (t=0) prograde and retrograde branches via `pygmo 2.19.7` DE + `SciPy` SLSQP,
   plus a free-epoch single-impulse timing sweep (0.50 to 1.25 orbits).
3. Exact 3D spectral-norm and 2D encounter B-plane spectral-norm dual-HJB lower bounds
   alongside the unperturbed HCW / Koenig-D'Amico impulsive reachable-set limit (delta=0).
4. Physically valid, self-consistent post-commit passive drift-safety demonstration using
   the exact spectral-norm tube I_pert(tau) extending through and past the prograde closest
   approach (T_safe = 2900.0 s > t_CA_prograde ~ 2869.57 s).
5. Unpinned-TCA robustness tests (quiet->active 10x solar-flux drag jump and open-loop
   HCW-planned execution without TCA re-pinning).
6. 16-case sweep across lead times (0.25-1.25 orbits), miss distances (0-500 m), crossing
   angles (25-150 deg), and active-solar propagation, written to `data/tudat_benchmark_baseline.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pygmo as pg
from scipy.optimize import minimize
from tudatpy.astro import element_conversion
from tudatpy.dynamics import environment_setup, propagation_setup, simulator
from tudatpy.interface import spice


# --- Physical & Orbital Constants (LEO Starlink-class, 550 km circular, i = 53 deg) ---
R_EARTH = 6378.137e3        # m (WGS84 equatorial radius)
ALTITUDE = 550.0e3          # m
SMA = R_EARTH + ALTITUDE    # 6928.137 km
ECC = 1.0e-4
INC_DEG = 53.0
RAAN_DEG = 20.0
AOP_DEG = 0.0
TA_DEG = 0.0
J2 = 1.08263e-3

SC_MASS = 260.0             # kg (Starlink-class)
SC_AREA = 10.0              # m^2
SC_CR = 1.2
DEB_MASS = 50.0             # kg (debris fragment)
DEB_AREA = 1.0              # m^2
DEB_CR = 1.2

R_KOZ = 1000.0              # m (1.0 km Keep-Out Sphere radius)
R_B_TILT_MARGIN = 0.5       # m velocity-tilt margin (R_B = 999.5 m covers -257 mm tilt at 150 deg)
R_B_CERT = R_KOZ - R_B_TILT_MARGIN
R_MAX_ENVELOPE = 1100.0     # m (encloses baseline converged arcs: ~1004 m retro, ~1036 m pro)
V_MAX_ENVELOPE = 0.70       # m/s (encloses baseline converged max LVLH speeds: ~0.67 m/s)
G0 = 9.80665                # m/s^2
ISP_HALL = 1640.0           # s (Hall-effect electric propulsion)
ISP_CHEM = 230.0            # s (hydrazine chemical thruster)
CD_DRAG = 2.2               # standard LEO satellite/debris drag coefficient
H_SCALE = 65.0e3            # m (thermospheric density scale height near 550 km)
RHO_550_QUIET = 1.5e-13     # kg/m^3 (550 km quiet solar, F10.7 = 70)
RHO_550_ACTIVE = 1.5e-12    # kg/m^3 (550 km active solar, F10.7 = 200)
P_SUN = 4.56e-6             # N/m^2 (1 AU solar radiation pressure)


def hcw_phi_rv(n: float, tau: float) -> np.ndarray:
    """Exact 3x3 HCW velocity-to-position state transition block Phi_rv(n, tau)."""
    th = n * tau
    a = math.sin(th)
    b = 2.0 * (1.0 - math.cos(th))
    d = 4.0 * math.sin(th) - 3.0 * th
    return np.array([[a, b, 0.0], [-b, d, 0.0], [0.0, 0.0, a]], dtype=float) / n


def hcw_coast_pos(n: float, r0: np.ndarray, v0: np.ndarray, tau: float) -> np.ndarray:
    """Exact unperturbed HCW coasting position r_HCW(n, r0, v0, tau)."""
    th = n * tau
    s = math.sin(th)
    c = math.cos(th)
    return np.array([
        (4.0 - 3.0 * c) * r0[0] + (s / n) * v0[0] + (2.0 / n) * (1.0 - c) * v0[1],
        6.0 * (s - th) * r0[0] + r0[1] - (2.0 / n) * (1.0 - c) * v0[0]
        + ((4.0 * s - 3.0 * th) / n) * v0[1],
        c * r0[2] + (s / n) * v0[2],
    ], dtype=float)


def hcw_coast_vel(n: float, r0: np.ndarray, v0: np.ndarray, tau: float) -> np.ndarray:
    """Exact unperturbed HCW coasting velocity v_HCW(n, r0, v0, tau)."""
    th = n * tau
    s = math.sin(th)
    c = math.cos(th)
    return np.array([
        3.0 * n * s * r0[0] + c * v0[0] + 2.0 * s * v0[1],
        6.0 * n * (c - 1.0) * r0[0] - 2.0 * s * v0[0] + (4.0 * c - 3.0) * v0[1],
        -n * s * r0[2] + c * v0[2],
    ], dtype=float)


def hcw_spec_norm(n: float, tau: float) -> float:
    """Exact 2-norm ||Phi_rv(n, tau)||_2 of the 3x3 HCW velocity-to-position block."""
    th = n * tau
    a = math.sin(th)
    b = 2.0 * (1.0 - math.cos(th))
    d = 4.0 * math.sin(th) - 3.0 * th
    tr = a * a + 2.0 * b * b + d * d
    det = a * d + b * b
    disc = max(0.0, tr * tr - 4.0 * det * det)
    return math.sqrt((tr + math.sqrt(disc)) / 2.0) / n


def hcw_bplane_spec_norm(n: float, e1: np.ndarray, e2: np.ndarray, tau: float) -> float:
    """Exact 2-norm ||[e1, e2]^T Phi_rv(n, tau)||_2 on an orthonormal 2D B-plane basis."""
    phi_t = hcw_phi_rv(n, tau).T
    q1 = phi_t @ e1
    q2 = phi_t @ e2
    g11 = float(np.dot(q1, q1))
    g22 = float(np.dot(q2, q2))
    g12 = float(np.dot(q1, q2))
    disc = max(0.0, (g11 - g22) ** 2 + 4.0 * g12 ** 2)
    return math.sqrt(((g11 + g22) + math.sqrt(disc)) / 2.0)


def encounter_bplane_basis(angle_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal B-plane basis (e1, e2) orthogonal to relative encounter velocity u_rel in LVLH."""
    psi = math.radians(angle_deg)
    v_rel = np.array([0.0, 1.0 - math.cos(psi), -math.sin(psi)], dtype=float)
    u_rel = v_rel / np.linalg.norm(v_rel)
    e1 = np.array([1.0, 0.0, 0.0], dtype=float)  # radial axis is orthogonal to u_rel
    e2 = np.cross(u_rel, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2, u_rel


def hcw_phi_vv_spec_norm(n: float, tau: float) -> float:
    """Exact 2-norm ||Phi_vv(n, tau)||_2 of the 3x3 HCW velocity-to-velocity STM block."""
    th = n * tau
    c, s = math.cos(th), math.sin(th)
    phi_vv = np.array([
        [c, 2.0 * s, 0.0],
        [-2.0 * s, 4.0 * c - 3.0, 0.0],
        [0.0, 0.0, c],
    ], dtype=float)
    return float(np.linalg.norm(phi_vv, ord=2))


def hcw_coast_vel(n: float, r0: np.ndarray, v0: np.ndarray, tau: float) -> np.ndarray:
    """Exact unperturbed HCW coasting velocity v_hcw(n, r0, v0, tau)."""
    th = n * tau
    c, s = math.cos(th), math.sin(th)
    vx = 3.0 * n * s * r0[0] + c * v0[0] + 2.0 * s * v0[1]
    vy = 6.0 * n * (c - 1.0) * r0[0] - 2.0 * s * v0[0] + (4.0 * c - 3.0) * v0[1]
    vz = -n * s * r0[2] + c * v0[2]
    return np.array([vx, vy, vz], dtype=float)


def compute_exact_spectral_dv_lb(
    n: float,
    delta_pert: float,
    r_koz: float,
    miss0: float,
    t_lead: float,
    n_grid: int = 4000,
) -> Tuple[float, float, float, float]:
    """Exact 3D spectral-norm sup, I_pert, perturbed dv_LB, and unperturbed (delta=0) dv_LB."""
    ts = np.linspace(0.0, t_lead, n_grid + 1)
    vals = np.array([hcw_spec_norm(n, float(t)) for t in ts], dtype=float)
    s_sup = float(np.max(vals))
    i_pert = float(delta_pert * np.trapezoid(vals, ts))
    dv_lb = ((r_koz - miss0) - i_pert) / s_sup
    dv_lb_unpert = (r_koz - miss0) / s_sup
    return s_sup, i_pert, dv_lb, dv_lb_unpert


def compute_bplane_dv_lb(
    n: float,
    e1: np.ndarray,
    e2: np.ndarray,
    delta_pert: float,
    r_koz: float,
    miss0: float,
    t_lead: float,
    n_grid: int = 4000,
) -> Tuple[float, float, float, float]:
    """Exact 2D B-plane spectral-norm sup, I_B, perturbed dv_LB_B, and unperturbed dv_LB_B."""
    ts = np.linspace(0.0, t_lead, n_grid + 1)
    vals = np.array([hcw_bplane_spec_norm(n, e1, e2, float(t)) for t in ts], dtype=float)
    s_sup = float(np.max(vals))
    i_b = float(delta_pert * np.trapezoid(vals, ts))
    dv_lb = ((r_koz - miss0) - i_b) / s_sup
    dv_lb_unpert = (r_koz - miss0) / s_sup
    return s_sup, i_b, dv_lb, dv_lb_unpert


_BODIES = None


def lvlh_basis(r_vec: np.ndarray, v_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal LVLH (Radial, Along-Track, Cross-Track) basis from inertial (r, v)."""
    r_hat = r_vec / np.linalg.norm(r_vec)
    h_vec = np.cross(r_vec, v_vec)
    c_hat = h_vec / np.linalg.norm(h_vec)
    t_hat = np.cross(c_hat, r_hat)
    return r_hat, t_hat, c_hat


def create_environment(rho_550: float = RHO_550_QUIET):
    """Creates Tudat Earth + Sun environment with ExponentialAtmosphere + SRP + drag bodies."""
    bodies_to_create = ["Earth", "Sun"]
    body_settings = environment_setup.get_default_body_settings(
        bodies_to_create, "Earth", "J2000"
    )
    # Anchor exponential atmosphere so density at nominal orbital radius SMA equals rho_550
    tmp_bodies = environment_setup.create_system_of_bodies(body_settings)
    r_shape_avg = float(tmp_bodies.get("Earth").shape_model.average_radius)
    h_nom = SMA - r_shape_avg
    rho0 = rho_550 * math.exp(h_nom / H_SCALE)
    body_settings.get("Earth").atmosphere_settings = environment_setup.atmosphere.exponential(
        H_SCALE, rho0
    )
    bodies = environment_setup.create_system_of_bodies(body_settings)

    for name, mass, area, cr in [
        ("Spacecraft", SC_MASS, SC_AREA, SC_CR),
        ("Debris", DEB_MASS, DEB_AREA, DEB_CR),
    ]:
        bodies.create_empty_body(name)
        bodies.get(name).mass = mass
        rad_settings = environment_setup.radiation_pressure.cannonball_radiation_target(
            reference_area=area,
            radiation_pressure_coefficient=cr,
            per_source_occulting_bodies={"Sun": ["Earth"]},
        )
        environment_setup.add_radiation_pressure_target_model(bodies, name, rad_settings)
        aero_settings = environment_setup.aerodynamic_coefficients.constant(
            reference_area=area,
            constant_force_coefficient=[CD_DRAG, 0.0, 0.0],
        )
        environment_setup.add_aerodynamic_coefficient_interface(bodies, name, aero_settings)

    return bodies


def propagate_body(
    bodies,
    body_name: str,
    initial_state: np.ndarray,
    t0: float,
    t1: float,
    step: float = 9.565,
    record_drag: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Propagates a single body under Earth J2 + aerodynamic drag + Sun SRP in Tudat."""
    accel_settings = {
        body_name: {
            "Earth": [
                propagation_setup.acceleration.spherical_harmonic_gravity(2, 0),
                propagation_setup.acceleration.aerodynamic(),
            ],
            "Sun": [propagation_setup.acceleration.radiation_pressure()],
        }
    }
    accel_models = propagation_setup.create_acceleration_models(
        bodies, accel_settings, [body_name], ["Earth"]
    )
    termination = propagation_setup.propagator.time_termination(
        t1, terminate_exactly_on_final_condition=True
    )
    integrator = propagation_setup.integrator.runge_kutta_fixed_step(
        time_step=step if t1 >= t0 else -abs(step),
        coefficient_set=propagation_setup.integrator.CoefficientSets.rk_4,
    )
    dep_vars = []
    if record_drag:
        dep_vars = [
            propagation_setup.dependent_variable.single_acceleration_norm(
                propagation_setup.acceleration.aerodynamic_type, body_name, "Earth"
            ),
            propagation_setup.dependent_variable.density(body_name, "Earth"),
            propagation_setup.dependent_variable.single_acceleration_norm(
                propagation_setup.acceleration.radiation_pressure_type, body_name, "Sun"
            ),
        ]
    prop_settings = propagation_setup.propagator.translational(
        ["Earth"],
        accel_models,
        [body_name],
        initial_state,
        t0,
        integrator,
        termination,
        output_variables=dep_vars,
    )
    sim = simulator.create_dynamics_simulator(bodies, prop_settings)
    hist = sim.propagation_results.state_history
    times = np.array(sorted(hist.keys()), dtype=float)
    states = np.array([hist[t] for t in times], dtype=float)
    diag: Dict[str, float] = {}
    if record_drag:
        dh = sim.propagation_results.dependent_variable_history
        arr = np.array([dh[t] for t in sorted(dh.keys())], dtype=float)
        diag = {
            "max_drag_accel_mps2": float(np.max(arr[:, 0])),
            "mean_drag_accel_mps2": float(np.mean(arr[:, 0])),
            "max_density_kg_m3": float(np.max(arr[:, 1])),
            "mean_density_kg_m3": float(np.mean(arr[:, 1])),
            "max_srp_accel_mps2": float(np.max(arr[:, 2])),
        }
    return times, states, diag


def min_miss_hermite(
    sc_times: np.ndarray,
    sc_states: np.ndarray,
    deb_times: np.ndarray,
    deb_states: np.ndarray,
) -> Tuple[float, float]:
    """Continuous-time closest approach via cubic Hermite interpolation around discrete min."""
    if len(sc_times) == len(deb_times) and np.allclose(sc_times, deb_times):
        rel_pos = sc_states[:, :3] - deb_states[:, :3]
        rel_vel = sc_states[:, 3:] - deb_states[:, 3:]
    else:
        deb_pos = np.column_stack([
            np.interp(sc_times, deb_times, deb_states[:, i]) for i in range(3)
        ])
        deb_vel = np.column_stack([
            np.interp(sc_times, deb_times, deb_states[:, i + 3]) for i in range(3)
        ])
        rel_pos = sc_states[:, :3] - deb_pos
        rel_vel = sc_states[:, 3:] - deb_vel

    dists = np.linalg.norm(rel_pos, axis=1)
    idx = int(np.argmin(dists))
    best_d = float(dists[idx])
    best_t = float(sc_times[idx])
    s = np.linspace(0.0, 1.0, 4001)
    h00 = 2.0 * s**3 - 3.0 * s**2 + 1.0
    h10 = s**3 - 2.0 * s**2 + s
    h01 = -2.0 * s**3 + 3.0 * s**2
    h11 = s**3 - s**2
    for j in range(max(0, idx - 1), min(len(sc_times) - 1, idx + 1)):
        t_a, t_b = sc_times[j], sc_times[j + 1]
        h = t_b - t_a
        if h <= 0.0:
            continue
        pts = (
            h00[:, None] * rel_pos[j]
            + h10[:, None] * (h * rel_vel[j])
            + h01[:, None] * rel_pos[j + 1]
            + h11[:, None] * (h * rel_vel[j + 1])
        )
        ds = np.linalg.norm(pts, axis=1)
        k = int(np.argmin(ds))
        if ds[k] < best_d:
            best_d = float(ds[k])
            best_t = float(t_a + s[k] * h)
    return best_d, best_t


def eval_miss_distance(
    bodies,
    sc_state0: np.ndarray,
    deb_times: np.ndarray,
    deb_states: np.ndarray,
    dv_lvlh: np.ndarray,
    t0: float,
    t_tca: float,
    t_end: float,
    step: float,
) -> Tuple[float, float, float]:
    """Applies impulsive LVLH Δv at t0, coasts with u=0 under J2+SRP+drag, returns continuous min miss."""
    r_hat, t_hat, c_hat = lvlh_basis(sc_state0[:3], sc_state0[3:])
    dv_inertial = dv_lvlh[0] * r_hat + dv_lvlh[1] * t_hat + dv_lvlh[2] * c_hat

    state_burn = sc_state0.copy()
    state_burn[3:] += dv_inertial

    sc_times, sc_states, _ = propagate_body(bodies, "Spacecraft", state_burn, t0, t_end, step=step)
    min_dist, t_min = min_miss_hermite(sc_times, sc_states, deb_times, deb_states)
    idx_tca = int(np.argmin(np.abs(sc_times - t_tca)))
    idx_deb = int(np.argmin(np.abs(deb_times - t_tca)))
    dist_at_tca = float(np.linalg.norm(sc_states[idx_tca, :3] - deb_states[idx_deb, :3]))
    return min_dist, t_min, dist_at_tca


def analyze_reference_orbit_j2(
    mu_earth: float,
    t_ref_fine: np.ndarray,
    s_ref_fine: np.ndarray,
    n_kep: float,
) -> Dict[str, float]:
    """Computes J2-perturbed reference-orbit radius/angular-rate statistics and exact operator norms."""
    # Drop final sample if non-uniform tail step exists
    dt = float(t_ref_fine[1] - t_ref_fine[0])
    if len(t_ref_fine) >= 4 and abs((t_ref_fine[-1] - t_ref_fine[-2]) - dt) > 1e-4 * dt:
        ss = s_ref_fine[:-1]
    else:
        ss = s_ref_fine

    r_norms = np.linalg.norm(ss[:, :3], axis=1)
    h_norms = np.linalg.norm(np.cross(ss[:, :3], ss[:, 3:]), axis=1)
    omega_z_inst = h_norms / (r_norms ** 2)
    n_eff = float(np.mean(omega_z_inst))
    r_min = float(np.min(r_norms))
    r_max_ref = float(np.max(r_norms))
    r_mean = float(np.mean(r_norms))

    Qs = np.array([np.vstack(lvlh_basis(ss[k, :3], ss[k, 3:])) for k in range(len(ss))])
    omegas = np.zeros((len(ss) - 2, 3))
    for k in range(1, len(ss) - 1):
        S = -((Qs[k + 1] - Qs[k - 1]) / (2.0 * dt)) @ Qs[k].T
        omegas[k - 1] = [S[2, 1], S[0, 2], S[1, 0]]
    omega_dots = (omegas[2:] - omegas[:-2]) / (2.0 * dt)

    def a_j2_eci(r: np.ndarray) -> np.ndarray:
        rn = float(np.linalg.norm(r))
        z2 = (r[2] / rn) ** 2
        return (-1.5 * J2 * mu_earth * (R_EARTH ** 2) / (rn ** 5)) * np.array([
            r[0] * (1.0 - 5.0 * z2),
            r[1] * (1.0 - 5.0 * z2),
            r[2] * (3.0 - 5.0 * z2),
        ])

    def jac_j2(r: np.ndarray, eps: float = 1.0) -> np.ndarray:
        J = np.zeros((3, 3))
        for j in range(3):
            dr = np.zeros(3)
            dr[j] = eps
            J[:, j] = (a_j2_eci(r + dr) - a_j2_eci(r - dr)) / (2.0 * eps)
        return J

    def skew(w: np.ndarray) -> np.ndarray:
        return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])

    out: Dict[str, float] = {
        "n_kep_rad_s": n_kep,
        "n_eff_rad_s": n_eff,
        "r_ref_min_km": r_min / 1e3,
        "r_ref_max_km": r_max_ref / 1e3,
        "r_ref_mean_km": r_mean / 1e3,
        "max_abs_dr_ref_from_sma_m": float(np.max(np.abs(r_norms - SMA))),
        "max_abs_domega_from_nkep_rel": float(np.max(np.abs(omega_z_inst - n_kep)) / n_kep),
        "max_abs_domega_from_neff_rel": float(np.max(np.abs(omega_z_inst - n_eff)) / n_eff),
    }

    for tag, n_use in [("nkep", n_kep), ("neff", n_eff)]:
        A_hcw = np.diag([3.0 * n_use ** 2, 0.0, -(n_use ** 2)])
        B_hcw = np.array([[0.0, 2.0 * n_use, 0.0], [-2.0 * n_use, 0.0, 0.0], [0.0, 0.0, 0.0]])
        m_j2, m_ref, m_full, m_cor = 0.0, 0.0, 0.0, 0.0
        for j in range(len(omega_dots)):
            k = j + 2
            r = ss[k, :3]
            rn = float(np.linalg.norm(r))
            Q = Qs[k]
            W = skew(omegas[j + 1])
            Wd = skew(omega_dots[j])
            G_2b = np.diag([2.0 * mu_earth / rn ** 3, -mu_earth / rn ** 3, -mu_earth / rn ** 3])
            G_j2 = Q @ jac_j2(r) @ Q.T
            A_ref = G_2b - (W @ W) - Wd
            A_full = A_ref + G_j2
            B_full = -2.0 * W
            m_j2 = max(m_j2, float(np.linalg.norm(G_j2, 2)))
            m_ref = max(m_ref, float(np.linalg.norm(A_ref - A_hcw, 2)))
            m_full = max(m_full, float(np.linalg.norm(A_full - A_hcw, 2)))
            m_cor = max(m_cor, float(np.linalg.norm(B_full - B_hcw, 2)))
        out[f"op_diff_j2_{tag}_s2"] = m_j2
        out[f"op_ref_j2_frame_{tag}_s2"] = m_ref
        out[f"op_combined_{tag}_s2"] = m_full
        out[f"op_coriolis_{tag}_s1"] = m_cor
    return out


def compute_perturbation_budget(
    mu_earth: float,
    ref_j2: Dict[str, float],
    r_max: float,
    v_max: float,
    rho_550: float,
    use_neff: bool = True,
) -> Dict[str, float]:
    """Full honest perturbation envelope including J2 reference-orbit + differential + Coriolis + 2-body + SRP + drag."""
    tag = "neff" if use_neff else "nkep"
    r_min_m = ref_j2["r_ref_min_km"] * 1e3
    v_orb = math.sqrt(mu_earth / r_min_m)
    b_sc = CD_DRAG * SC_AREA / SC_MASS
    b_deb = CD_DRAG * DEB_AREA / DEB_MASS

    d_diff_j2 = ref_j2[f"op_diff_j2_{tag}_s2"] * r_max
    d_ref_j2 = ref_j2[f"op_ref_j2_frame_{tag}_s2"] * r_max
    d_comb_j2 = ref_j2[f"op_combined_{tag}_s2"] * r_max
    d_cor = ref_j2[f"op_coriolis_{tag}_s1"] * v_max
    # Exact Lagrange upper bound on inward 3D 2-body nonlinearity: 3*mu*r_max^2 / (r_min - r_max)^4
    d_2b_nl = 3.0 * mu_earth / ((r_min_m - r_max) ** 4) * (r_max ** 2)
    # Conservative full-spacecraft SRP including Earth perihelion (0.983 AU at J2000 Jan 1) & eclipse splits
    d_srp = (SC_CR * SC_AREA / SC_MASS) * P_SUN / (0.983 ** 2)
    # Conservative full-spacecraft drag upper-bounding differential drag (altitude & ballistic-coeff variations)
    rho_max_box = rho_550 * math.exp((SMA - (r_min_m - r_max)) / H_SCALE)
    d_drag_sc = 0.5 * rho_max_box * b_sc * (v_orb ** 2)
    d_drag_diff = 0.5 * rho_max_box * abs(b_sc - b_deb) * (v_orb ** 2)
    # Differential drag between maneuvered SC and unmaneuvered SC reference (same B_sc, altitude diff <= r_max):
    d_drag_sc_ref = d_drag_sc * (1.0 - math.exp(-r_max / H_SCALE))

    total_exact = d_comb_j2 + d_cor + d_2b_nl + d_srp + d_drag_sc
    return {
        "r_max_m": r_max,
        "v_max_mps": v_max,
        "delta_diff_j2_only_mps2": d_diff_j2,
        "delta_ref_j2_frame_only_mps2": d_ref_j2,
        "delta_combined_j2_ref_and_diff_mps2": d_comb_j2,
        "delta_coriolis_frame_mps2": d_cor,
        "delta_2body_nl_mps2": d_2b_nl,
        "delta_srp_mps2": d_srp,
        "delta_drag_sc_conservative_mps2": d_drag_sc,
        "delta_drag_sc_vs_deb_diff_mps2": d_drag_diff,
        "delta_drag_sc_vs_ref_diff_mps2": d_drag_sc_ref,
        "delta_total_exact_mps2": total_exact,
    }


def measure_lvlh_residual(
    bodies,
    sc_state0: np.ndarray,
    t_ref_fine: np.ndarray,
    s_ref_fine: np.ndarray,
    dv_lvlh: np.ndarray,
    t0: float,
    t_tca: float,
    step_fine: float,
    n_kep: float,
    n_eff: float,
) -> Dict[str, float]:
    """Measures max LVLH excursion, speed, and nonlinear residuals under both n_kep and n_eff."""
    r_hat0, t_hat0, c_hat0 = lvlh_basis(sc_state0[:3], sc_state0[3:])
    state_burn = sc_state0.copy()
    state_burn[3:] += dv_lvlh[0] * r_hat0 + dv_lvlh[1] * t_hat0 + dv_lvlh[2] * c_hat0
    t_man, s_man, _ = propagate_body(bodies, "Spacecraft", state_burn, t0, t_tca, step=step_fine)
    if len(t_man) != len(t_ref_fine) or not np.allclose(t_man, t_ref_fine):
        s_man = np.column_stack([
            np.interp(t_ref_fine, t_man, s_man[:, i]) for i in range(6)
        ])

    r_lvlh = np.zeros((len(t_ref_fine), 3))
    for k in range(len(t_ref_fine)):
        rh, th, ch = lvlh_basis(s_ref_fine[k, :3], s_ref_fine[k, 3:])
        dr = s_man[k, :3] - s_ref_fine[k, :3]
        r_lvlh[k] = [np.dot(dr, rh), np.dot(dr, th), np.dot(dr, ch)]

    dt = step_fine
    if len(t_ref_fine) >= 4 and abs((t_ref_fine[-1] - t_ref_fine[-2]) - dt) > 1e-4 * dt:
        r_use = r_lvlh[:-1]
    else:
        r_use = r_lvlh
    v_lvlh = (r_use[2:] - r_use[:-2]) / (2.0 * dt)
    a_lvlh = (r_use[2:] - 2.0 * r_use[1:-1] + r_use[:-2]) / (dt ** 2)
    r_mid = r_use[1:-1]

    def calc_res(n_val: float) -> Tuple[float, float]:
        a_hcw = np.column_stack([
            3.0 * n_val ** 2 * r_mid[:, 0] + 2.0 * n_val * v_lvlh[:, 1],
            -2.0 * n_val * v_lvlh[:, 0],
            -(n_val ** 2) * r_mid[:, 2],
        ])
        norms = np.linalg.norm(a_lvlh - a_hcw, axis=1)
        return float(np.max(norms)), float(np.mean(norms))

    max_rk, mean_rk = calc_res(n_kep)
    max_re, mean_re = calc_res(n_eff)
    return {
        "max_lvlh_excursion_m": float(np.max(np.linalg.norm(r_lvlh, axis=1))),
        "max_lvlh_speed_mps": float(np.max(np.linalg.norm(v_lvlh, axis=1))),
        "max_lvlh_residual_nkep_mps2": max_rk,
        "mean_lvlh_residual_nkep_mps2": mean_rk,
        "max_lvlh_residual_neff_mps2": max_re,
        "mean_lvlh_residual_neff_mps2": mean_re,
    }


class DriftSafeCAMProblem:
    """Pygmo UDP minimizing fixed-epoch (t=0) Δv subject to coasting miss ≥ R_KOZ under J2+SRP+drag."""

    def __init__(
        self,
        sc_state0: np.ndarray,
        deb_times: np.ndarray,
        deb_states: np.ndarray,
        t0: float,
        t_tca: float,
        t_end: float,
        step: float,
        dv_bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        r_koz: float = R_KOZ,
    ):
        self.sc_state0 = sc_state0
        self.deb_times = deb_times
        self.deb_states = deb_states
        self.t0 = t0
        self.t_tca = t_tca
        self.t_end = t_end
        self.step = step
        self.lb = list(dv_bounds[0])
        self.ub = list(dv_bounds[1])
        self.r_koz = r_koz

    def fitness(self, x):
        dv = np.array(x, dtype=float)
        dv_norm = float(np.linalg.norm(dv))
        min_dist, _, _ = eval_miss_distance(
            _BODIES, self.sc_state0, self.deb_times, self.deb_states,
            dv, self.t0, self.t_tca, self.t_end, self.step
        )
        violation = max(0.0, self.r_koz - min_dist)
        penalty = 1.0e4 * (violation / self.r_koz) ** 2 + (50.0 if violation > 0.0 else 0.0)
        return [dv_norm + penalty]

    def get_bounds(self):
        return (self.lb, self.ub)


def main() -> None:
    global _BODIES
    spice.load_standard_kernels()
    bodies_q = create_environment(RHO_550_QUIET)
    bodies_a = create_environment(RHO_550_ACTIVE)
    _BODIES = bodies_q
    mu_earth = float(bodies_q.get("Earth").gravitational_parameter)

    n_kep = math.sqrt(mu_earth / (SMA ** 3))
    t_orb = 2.0 * math.pi / n_kep
    t0 = 0.0
    t_tca = 2869.5               # exact 5739 / 2 s (0.5 * T_orb = 2869.4964 s)
    step = 9.565                 # t_tca / 300 exact RK4 steps
    t_end = 390 * step           # 3730.35 s (0.65 * T_orb)
    step_fine = 0.9565           # t_tca / 3000 for LVLH residual & J2 ref-orbit analysis

    # 1. Construct spacecraft nominal state at t_tca
    sc_kep_tca = np.array([
        SMA, ECC, math.radians(INC_DEG), math.radians(AOP_DEG),
        math.radians(RAAN_DEG), math.radians(TA_DEG),
    ])
    sc_state_tca = np.array(
        element_conversion.keplerian_to_cartesian(sc_kep_tca, mu_earth), dtype=float
    )

    # 2. Construct crossing debris state at t_tca (45 m radial miss, 25 deg azimuth)
    r_hat, t_hat, c_hat = lvlh_basis(sc_state_tca[:3], sc_state_tca[3:])
    deb_state_tca = sc_state_tca.copy()
    deb_state_tca[:3] = sc_state_tca[:3] + 45.0 * r_hat
    v_mag = float(np.linalg.norm(sc_state_tca[3:]))
    cross_angle = math.radians(25.0)
    deb_state_tca[3:] = v_mag * (math.cos(cross_angle) * t_hat + math.sin(cross_angle) * c_hat)

    # 3. Back-propagate under full J2 + SRP + quiet atmospheric drag
    _, sc_back, _ = propagate_body(bodies_q, "Spacecraft", sc_state_tca, t_tca, t0, step=step)
    _, deb_back, _ = propagate_body(bodies_q, "Debris", deb_state_tca, t_tca, t0, step=step)
    sc_state0 = sc_back[0]
    deb_state0 = deb_back[0]

    # 4. Forward-propagate debris & unmaneuvered spacecraft over [t0, t_end] (recording real drag!)
    deb_times, deb_states, deb_diag_q = propagate_body(
        bodies_q, "Debris", deb_state0, t0, t_end, step=step, record_drag=True
    )
    sc_ref_times, sc_ref_states, sc_diag_q = propagate_body(
        bodies_q, "Spacecraft", sc_state0, t0, t_end, step=step, record_drag=True
    )
    unman_min_dist, unman_t_min = min_miss_hermite(sc_ref_times, sc_ref_states, deb_times, deb_states)
    idx_tca = int(np.argmin(np.abs(sc_ref_times - t_tca)))
    unman_dist_tca = float(np.linalg.norm(sc_ref_states[idx_tca, :3] - deb_states[idx_tca, :3]))

    # Fine reference propagation for J2 reference-orbit analysis & LVLH residuals
    t_ref_fine, s_ref_fine, _ = propagate_body(
        bodies_q, "Spacecraft", sc_state0, t0, t_tca, step=step_fine
    )
    ref_j2 = analyze_reference_orbit_j2(mu_earth, t_ref_fine, s_ref_fine, n_kep)
    n_eff = ref_j2["n_eff_rad_s"]
    # Rationalized n_eff for Lean 4 exact instantiation: 0.00109640 rad/s
    n_eff_lean = round(n_eff, 8)

    # 5. Complete Perturbation Budget (Point 1 + Point 3)
    budget_quiet_1100 = compute_perturbation_budget(
        mu_earth, ref_j2, R_MAX_ENVELOPE, V_MAX_ENVELOPE, RHO_550_QUIET, use_neff=True
    )
    budget_active_1100 = compute_perturbation_budget(
        mu_earth, ref_j2, R_MAX_ENVELOPE, V_MAX_ENVELOPE, RHO_550_ACTIVE, use_neff=True
    )
    budget_nkep_quiet_1100 = compute_perturbation_budget(
        mu_earth, ref_j2, R_MAX_ENVELOPE, V_MAX_ENVELOPE, RHO_550_QUIET, use_neff=False
    )

    # Certified rounded-up envelopes (strictly enclosing total exact budgets):
    delta_cert_quiet = math.ceil(budget_quiet_1100["delta_total_exact_mps2"] * 1e7) / 1e7
    delta_cert_active = math.ceil(budget_active_1100["delta_total_exact_mps2"] * 1e7) / 1e7

    spec_sup_tca, i_pert_quiet_tca, dv_lb_quiet_tca, dv_lb_unpert_tca = compute_exact_spectral_dv_lb(
        n_eff_lean, delta_cert_quiet, R_KOZ, 45.0, t_tca
    )
    _, i_pert_active_tca, dv_lb_active_tca, _ = compute_exact_spectral_dv_lb(
        n_eff_lean, delta_cert_active, R_KOZ, 45.0, t_tca
    )
    e1_25, e2_25, _ = encounter_bplane_basis(25.0)
    b_sup_25, i_b_quiet_25, dv_lb_b_quiet_25, dv_lb_b_unpert_25 = compute_bplane_dv_lb(
        n_eff_lean, e1_25, e2_25, delta_cert_quiet, R_B_CERT, 45.0, t_tca
    )
    _, i_b_active_25, dv_lb_b_active_25, _ = compute_bplane_dv_lb(
        n_eff_lean, e1_25, e2_25, delta_cert_active, R_B_CERT, 45.0, t_tca
    )

    # 6. Fixed-epoch (t=0) Pygmo DE + SLSQP for BOTH prograde and retrograde branches (real J2+SRP+drag)
    results_branches: Dict[str, Dict[str, object]] = {}
    for branch_name, bounds in [
        ("branch_prograde", ((-1.0, 0.0, -1.0), (1.0, 2.0, 1.0))),
        ("branch_retrograde", ((-1.0, -2.0, -1.0), (1.0, 0.0, 1.0))),
    ]:
        udp = DriftSafeCAMProblem(
            sc_state0, deb_times, deb_states, t0, t_tca, t_end, step, bounds, R_KOZ
        )
        prob = pg.problem(udp)
        algo = pg.algorithm(pg.de(gen=35, seed=42))
        pop = pg.population(prob, size=18, seed=42)
        pop = algo.evolve(pop)
        de_dv = np.array(pop.champion_x, dtype=float)
        de_min_dist, _, _ = eval_miss_distance(
            bodies_q, sc_state0, deb_times, deb_states, de_dv, t0, t_tca, t_end, step=step
        )

        slsqp_bounds = list(zip(bounds[0], bounds[1]))
        res = minimize(
            lambda x: float(np.linalg.norm(x)),
            de_dv,
            method="SLSQP",
            bounds=slsqp_bounds,
            constraints=[{
                "type": "ineq",
                "fun": lambda x: eval_miss_distance(
                    bodies_q, sc_state0, deb_times, deb_states,
                    np.asarray(x, dtype=float), t0, t_tca, t_end, step=step
                )[0] - R_KOZ,
            }],
            options={"ftol": 1e-9, "eps": 1e-5, "maxiter": 200},
        )
        best_dv = np.array(res.x, dtype=float)
        min_dist, t_min, dist_tca = eval_miss_distance(
            bodies_q, sc_state0, deb_times, deb_states, best_dv, t0, t_tca, t_end, step=step
        )
        res_diag = measure_lvlh_residual(
            bodies_q, sc_state0, t_ref_fine, s_ref_fine,
            best_dv, t0, t_tca, step_fine, n_kep, n_eff
        )
        dv_norm = float(np.linalg.norm(best_dv))
        dm_hall_g = SC_MASS * (1.0 - math.exp(-dv_norm / (ISP_HALL * G0))) * 1000.0
        dm_chem_g = SC_MASS * (1.0 - math.exp(-dv_norm / (ISP_CHEM * G0))) * 1000.0
        results_branches[branch_name] = {
            "epoch_type": "fixed_t0",
            "raw_de_dv_norm_mps": round(float(np.linalg.norm(de_dv)), 6),
            "raw_de_min_miss_m": round(float(de_min_dist), 3),
            "slsqp_converged": bool(res.success),
            "dv_lvlh_mps": [round(float(v), 6) for v in best_dv],
            "dv_norm_mps": round(dv_norm, 6),
            "coasting_min_miss_m": round(min_dist, 4),
            "time_of_min_miss_s": round(t_min, 4),
            "dist_at_nominal_tca_m": round(dist_tca, 3),
            "koz_cleared": bool(min_dist >= R_KOZ - 1e-4),
            "propellant_hall_g": round(dm_hall_g, 4),
            "propellant_chem_g": round(dm_chem_g, 4),
            "max_lvlh_excursion_m": round(res_diag["max_lvlh_excursion_m"], 2),
            "max_lvlh_speed_mps": round(res_diag["max_lvlh_speed_mps"], 4),
            "max_lvlh_residual_nkep_mps2": float(f"{res_diag['max_lvlh_residual_nkep_mps2']:.4e}"),
            "max_lvlh_residual_neff_mps2": float(f"{res_diag['max_lvlh_residual_neff_mps2']:.4e}"),
            "mean_lvlh_residual_neff_mps2": float(f"{res_diag['mean_lvlh_residual_neff_mps2']:.4e}"),
        }

    pro_dv = float(results_branches["branch_prograde"]["dv_norm_mps"])
    ret_dv = float(results_branches["branch_retrograde"]["dv_norm_mps"])
    branch_comparison = {
        "dv_diff_mps": round(pro_dv - ret_dv, 6),
        "retrograde_savings_pct": round((pro_dv - ret_dv) / pro_dv * 100.0, 2),
        "prograde_excess_penalty_pct": round((pro_dv - ret_dv) / ret_dv * 100.0, 2),
        "hall_diff_g": round(
            float(results_branches["branch_prograde"]["propellant_hall_g"])
            - float(results_branches["branch_retrograde"]["propellant_hall_g"]),
            4,
        ),
        "chem_diff_g": round(
            float(results_branches["branch_prograde"]["propellant_chem_g"])
            - float(results_branches["branch_retrograde"]["propellant_chem_g"]),
            4,
        ),
    }

    # 7. Point 4 + F1 + F2: Physically valid, non-circular TUBE-ENCLOSING post-commit passive drift-safety
    # extending strictly through and past the prograde closest approach (T_safe = 2900.0 s > 2869.57 s),
    # verified for BOTH post-burn coasting AND a genuine finite-duration smooth burn with mid-burn thruster cutoff!
    t_safe = 2900.0
    # Build debris LVLH trajectory on [0, t_safe] from fine Tudat propagation
    t_safe_fine, sc_ref_safe_f, _ = propagate_body(
        bodies_q, "Spacecraft", sc_state0, t0, t_safe, step=1.0
    )
    _, deb_safe_f, _ = propagate_body(
        bodies_q, "Debris", deb_state0, t0, t_safe, step=1.0
    )
    deb_lvlh_safe = np.zeros((len(t_safe_fine), 3))
    for k in range(len(t_safe_fine)):
        rk, tk, ck = lvlh_basis(sc_ref_safe_f[k, :3], sc_ref_safe_f[k, 3:])
        dr = deb_safe_f[k, :3] - sc_ref_safe_f[k, :3]
        deb_lvlh_safe[k] = [np.dot(dr, rk), np.dot(dr, tk), np.dot(dr, ck)]

    # Precompute unit-delta I_pert(tau) and I_v(tau) on 1 s grid for exact coupled tube-enclosing fixed point!
    spec_1s = np.array([hcw_spec_norm(n_eff_lean, float(t)) for t in t_safe_fine])
    spec_vv_1s = np.array([hcw_phi_vv_spec_norm(n_eff_lean, float(t)) for t in t_safe_fine])
    unit_i_pert_1s = np.zeros_like(spec_1s)
    unit_i_v_1s = np.zeros_like(spec_vv_1s)
    for k in range(1, len(spec_1s)):
        dt_k = t_safe_fine[k] - t_safe_fine[k - 1]
        unit_i_pert_1s[k] = unit_i_pert_1s[k - 1] + 0.5 * (spec_1s[k - 1] + spec_1s[k]) * dt_k
        unit_i_v_1s[k] = unit_i_v_1s[k - 1] + 0.5 * (spec_vv_1s[k - 1] + spec_vv_1s[k]) * dt_k

    # Dense 0.002 s flyby grid around TCA [2867.0, 2872.0] via cubic Hermite
    t_fly_dense = np.linspace(2867.0, 2872.0, 2501)
    deb_lvlh_dense = np.zeros((len(t_fly_dense), 3))
    for idx_d, td in enumerate(t_fly_dense):
        k0 = min(int(math.floor(td)), len(t_safe_fine) - 2)
        h = float(t_safe_fine[k0 + 1] - t_safe_fine[k0])
        u = (float(td) - float(t_safe_fine[k0])) / h
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        sc_p = h00 * sc_ref_safe_f[k0, :3] + h10 * h * sc_ref_safe_f[k0, 3:] + h01 * sc_ref_safe_f[k0 + 1, :3] + h11 * h * sc_ref_safe_f[k0 + 1, 3:]
        sc_v = (6 * u**2 - 6 * u) / h * sc_ref_safe_f[k0, :3] + (3 * u**2 - 4 * u + 1) * sc_ref_safe_f[k0, 3:] + (-6 * u**2 + 6 * u) / h * sc_ref_safe_f[k0 + 1, :3] + (3 * u**2 - 2 * u) * sc_ref_safe_f[k0 + 1, 3:]
        db_p = h00 * deb_safe_f[k0, :3] + h10 * h * deb_safe_f[k0, 3:] + h01 * deb_safe_f[k0 + 1, :3] + h11 * h * deb_safe_f[k0 + 1, 3:]
        rk, tk, ck = lvlh_basis(sc_p, sc_v)
        dr = db_p - sc_p
        deb_lvlh_dense[idx_d] = [np.dot(dr, rk), np.dot(dr, tk), np.dot(dr, ck)]

    def solve_coupled_tube_fp(r_nom: np.ndarray, v_nom: np.ndarray, rho_env: float) -> Tuple[float, float, float, float, float]:
        """Solves true pointwise tube-enclosing fixed point:
        r_box >= max_t(||r_nom(t)|| + delta * unit_I_pert(t)),
        v_box >= max_t(||v_nom(t)|| + delta * unit_I_v(t)).
        """
        r_norms = np.linalg.norm(r_nom, axis=1)
        v_norms = np.linalg.norm(v_nom, axis=1)
        rb = float(np.max(r_norms)) + 250.0
        vb = float(np.max(v_norms)) + 0.25
        for _ in range(30):
            b_it = compute_perturbation_budget(mu_earth, ref_j2, rb, vb, rho_env, use_neff=True)
            d_it = b_it["delta_total_exact_mps2"]
            rb_new = float(np.max(r_norms + d_it * unit_i_pert_1s))
            vb_new = float(np.max(v_norms + d_it * unit_i_v_1s))
            if abs(rb_new - rb) < 1e-4 and abs(vb_new - vb) < 1e-6:
                rb, vb = rb_new, vb_new
                break
            rb, vb = rb_new, vb_new
        # Round box up cleanly and verify strict enclosure at the rounded certified delta!
        r_box_cert = math.ceil(rb / 10.0) * 10.0 + 10.0
        v_box_cert = math.ceil(vb * 100.0) / 100.0 + 0.01
        for _ in range(10):
            b_cert = compute_perturbation_budget(mu_earth, ref_j2, r_box_cert, v_box_cert, rho_env, use_neff=True)
            d_cert = math.ceil(b_cert["delta_total_exact_mps2"] * 1e7) / 1e7
            r_tube_max = float(np.max(r_norms + d_cert * unit_i_pert_1s))
            v_tube_max = float(np.max(v_norms + d_cert * unit_i_v_1s))
            if r_tube_max <= r_box_cert and v_tube_max <= v_box_cert:
                return r_box_cert, v_box_cert, d_cert, r_tube_max, v_tube_max
            r_box_cert = math.ceil(r_tube_max / 10.0) * 10.0 + 10.0
            v_box_cert = math.ceil(v_tube_max * 100.0) / 100.0 + 0.01
        return r_box_cert, v_box_cert, d_cert, r_tube_max, v_tube_max

    drift_safe_examples: Dict[str, Dict[str, object]] = {}
    rh0, th0, ch0 = lvlh_basis(sc_state0[:3], sc_state0[3:])

    # 7a. Post-burn coasting tube-certified maneuvers (t_commit = 10 s, 1.36x scaling so coupled quiet tube clears KOZ!)
    t_commit_imp = 10.0
    for label, base_dv, scale in [
        ("retrograde_drift_safe", np.array(results_branches["branch_retrograde"]["dv_lvlh_mps"]), 1.36),
        ("prograde_drift_safe", np.array(results_branches["branch_prograde"]["dv_lvlh_mps"]), 1.36),
    ]:
        dv_cand = base_dv * scale
        hcw_arc = np.array([hcw_coast_pos(n_eff_lean, np.zeros(3), dv_cand, float(t)) for t in t_safe_fine])
        hcw_vel = np.array([hcw_coast_vel(n_eff_lean, np.zeros(3), dv_cand, float(t)) for t in t_safe_fine])
        r_box_q, v_box_q, d_cert_q, r_tube_q, v_tube_q = solve_coupled_tube_fp(hcw_arc, hcw_vel, RHO_550_QUIET)
        r_box_a, v_box_a, d_cert_a, r_tube_a, v_tube_a = solve_coupled_tube_fp(hcw_arc, hcw_vel, RHO_550_ACTIVE)

        def eval_coast_margin(delta_use: float, t_comm: float) -> Tuple[float, float, float]:
            """Returns (state_cond_margin, state_cond_t, t0_apriori_margin) over [t_comm, t_safe]."""
            min_m = 1e9
            min_t = 0.0
            min_apriori = 1e9
            sep_c = np.linalg.norm(hcw_arc - deb_lvlh_safe, axis=1)
            for k in range(int(t_comm), len(t_safe_fine)):
                tau_k = int(k - int(t_comm))
                m_k = float(sep_c[k] - (R_KOZ + delta_use * unit_i_pert_1s[tau_k]))
                m_ap = float(sep_c[k] - (R_KOZ + delta_use * unit_i_pert_1s[k]))
                if m_k < min_m:
                    min_m, min_t = m_k, float(t_safe_fine[k])
                if m_ap < min_apriori:
                    min_apriori = m_ap
            for idx_d, td in enumerate(t_fly_dense):
                r_h_d = hcw_coast_pos(n_eff_lean, np.zeros(3), dv_cand, float(td))
                sep_d = float(np.linalg.norm(r_h_d - deb_lvlh_dense[idx_d]))
                tau_d = float(td) - t_comm
                i_p_d = delta_use * float(np.interp(tau_d, t_safe_fine, unit_i_pert_1s))
                i_p_t0 = delta_use * float(np.interp(float(td), t_safe_fine, unit_i_pert_1s))
                m_d = sep_d - (R_KOZ + i_p_d)
                m_ap_d = sep_d - (R_KOZ + i_p_t0)
                if m_d < min_m:
                    min_m, min_t = m_d, float(td)
                if m_ap_d < min_apriori:
                    min_apriori = m_ap_d
            return min_m, min_t, min_apriori

        min_m_q, min_t_q, min_ap_q = eval_coast_margin(d_cert_q, t_commit_imp)
        min_m_a, min_t_a, min_ap_a = eval_coast_margin(d_cert_a, t_commit_imp)

        # Live Tudat execution (quiet & active unpinned)
        s_b = sc_state0.copy()
        s_b[3:] += dv_cand[0] * rh0 + dv_cand[1] * th0 + dv_cand[2] * ch0
        t_mq, s_mq, _ = propagate_body(bodies_q, "Spacecraft", s_b, t0, t_end, step=step)
        d_q, t_ca_q = min_miss_hermite(t_mq, s_mq, deb_times, deb_states)
        t_ma, s_ma, _ = propagate_body(bodies_a, "Spacecraft", s_b, t0, t_end, step=step)
        deb_ta, deb_sa, _ = propagate_body(bodies_a, "Debris", deb_state0, t0, t_end, step=step)
        d_a, t_ca_a = min_miss_hermite(t_ma, s_ma, deb_ta, deb_sa)

        t_mf, s_mf, _ = propagate_body(bodies_q, "Spacecraft", s_b, t0, t_safe, step=1.0)
        r_l = np.zeros((len(t_safe_fine), 3))
        for k in range(len(t_safe_fine)):
            rk, tk, ck = lvlh_basis(sc_ref_safe_f[k, :3], sc_ref_safe_f[k, 3:])
            dr = s_mf[k, :3] - sc_ref_safe_f[k, :3]
            r_l[k] = [np.dot(dr, rk), np.dot(dr, tk), np.dot(dr, ck)]
        v_l = (r_l[2:] - r_l[:-2]) / 2.0
        a_l = r_l[2:] - 2.0 * r_l[1:-1] + r_l[:-2]
        rm = r_l[1:-1]
        a_h = np.column_stack([
            3.0 * n_eff_lean ** 2 * rm[:, 0] + 2.0 * n_eff_lean * v_l[:, 1],
            -2.0 * n_eff_lean * v_l[:, 0],
            -(n_eff_lean ** 2) * rm[:, 2],
        ])
        max_dev_hcw = float(np.max(np.linalg.norm(r_l - hcw_arc, axis=1)))
        max_r_arc = float(np.max(np.linalg.norm(r_l, axis=1)))
        max_v_arc = float(np.max(np.linalg.norm(v_l, axis=1)))
        max_res_arc = float(np.max(np.linalg.norm(a_l - a_h, axis=1)))

        drift_safe_examples[label] = {
            "mode": "post_burn_coasting_coupled_tube_fp",
            "scale_factor": scale,
            "t_commit_s": t_commit_imp,
            "t_safe_horizon_s": t_safe,
            "r_max_coupled_tube_box_m": r_box_q,
            "v_max_coupled_tube_box_mps": round(v_box_q, 3),
            "worst_case_tube_r_max_m": round(r_tube_q, 2),
            "worst_case_tube_v_max_mps": round(v_tube_q, 4),
            "delta_pert_safe_cert_mps2": d_cert_q,
            "i_pert_at_2900s_m": round(float(d_cert_q * unit_i_pert_1s[-1]), 2),
            "i_pert_from_tcommit_2890s_m": round(float(d_cert_q * unit_i_pert_1s[int(t_safe - t_commit_imp)]), 2),
            "i_pert_to_tca_2859_5s_m": round(float(d_cert_q * np.interp(t_tca - t_commit_imp, t_safe_fine, unit_i_pert_1s)), 2),
            "gronwall_at_2900s_m": round(d_cert_q / (2.0 * n_eff_lean ** 2) * (math.exp(2.0 * n_eff_lean * t_safe) - 1.0), 1),
            "dv_lvlh_mps": [round(float(v), 6) for v in dv_cand],
            "dv_norm_mps": round(float(np.linalg.norm(dv_cand)), 6),
            "min_drift_barrier_margin_quiet_m": round(min_m_q, 2),
            "min_drift_barrier_margin_t0_apriori_quiet_m": round(min_ap_q, 2),
            "min_margin_epoch_quiet_s": round(min_t_q, 2),
            "active_coupled_delta_mps2": d_cert_a,
            "min_drift_barrier_margin_active_repinned_m": round(min_m_a, 2),
            "coupled_tube_self_consistent_quiet": bool(
                r_tube_q <= r_box_q
                and v_tube_q <= v_box_q
                and max_res_arc <= d_cert_q
                and min_m_q > 0.0
                and min_ap_q > 0.0
            ),
            "tudat_quiet_min_miss_m": round(d_q, 2),
            "tudat_quiet_t_ca_s": round(t_ca_q, 3),
            "tudat_active_unpinned_min_miss_m": round(d_a, 2),
            "tudat_active_unpinned_t_ca_s": round(t_ca_a, 3),
            "max_lvlh_excursion_m": round(max_r_arc, 2),
            "max_lvlh_speed_mps": round(max_v_arc, 4),
            "max_lvlh_residual_neff_mps2": float(f"{max_res_arc:.4e}"),
            "max_actual_dev_from_hcw_m": round(max_dev_hcw, 2),
        }

    # 7b. Genuine FINITE-DURATION smooth burn (T_burn = 60 s raised-cosine u(t) = u_peak * sin^2(pi*t/T_burn))
    # with MID-BURN commit epoch t_commit = 45.0 s < T_burn = 60.0 s (exercising actual mid-burn thruster cutoff!)
    t_burn = 60.0
    t_commit_fin = 45.0
    # Cumulative fraction of raised-cosine impulse delivered by t_commit = 45 s:
    # f(t) = t/T_b - sin(2*pi*t/T_b)/(2*pi); at 45/60 = 0.75: 0.75 + 1/(2*pi) = 0.909155!
    # Choose total burn scaling 1.55x so BOTH state-conditioned AND full t=0 a-priori [0, t_commit]-leakage
    # drift-barrier margins remain strictly positive (> +25 m) across every mid-burn cutoff t_f in [45, 60] s!
    _, deb_safe_a_1s, _ = propagate_body(bodies_a, "Debris", deb_state0, t0, t_safe, step=1.0)
    for label, base_dv, scale_fin in [
        ("finite_burn_midcutoff_retrograde", np.array(results_branches["branch_retrograde"]["dv_lvlh_mps"]), 1.55),
        ("finite_burn_midcutoff_prograde", np.array(results_branches["branch_prograde"]["dv_lvlh_mps"]), 1.55),
    ]:
        dv_tot_vec = base_dv * scale_fin
        # Integrate exact smooth raised-cosine thrust in HCW on [0, t_burn] using RK4 (dt = 0.1 s)
        n_sub = 600
        dt_b = t_burn / n_sub
        r_b = np.zeros((n_sub + 1, 3))
        v_b = np.zeros((n_sub + 1, 3))
        t_b_grid = np.linspace(0.0, t_burn, n_sub + 1)

        def hcw_rhs(t_now: float, y6: np.ndarray) -> np.ndarray:
            rx, ry, rz, vx, vy, vz = y6
            # Raised-cosine acceleration: integral_0^{T_burn} (2/T_burn)*sin^2(pi*t/T_burn) dt = 1
            a_ctrl = (2.0 / t_burn) * (math.sin(math.pi * t_now / t_burn) ** 2) * dv_tot_vec if 0.0 <= t_now <= t_burn else np.zeros(3)
            ax = 3.0 * (n_eff_lean ** 2) * rx + 2.0 * n_eff_lean * vy + a_ctrl[0]
            ay = -2.0 * n_eff_lean * vx + a_ctrl[1]
            az = -(n_eff_lean ** 2) * rz + a_ctrl[2]
            return np.array([vx, vy, vz, ax, ay, az], dtype=float)

        y_cur = np.zeros(6)
        for i_s in range(n_sub):
            ti = float(t_b_grid[i_s])
            k1 = hcw_rhs(ti, y_cur)
            k2 = hcw_rhs(ti + 0.5 * dt_b, y_cur + 0.5 * dt_b * k1)
            k3 = hcw_rhs(ti + 0.5 * dt_b, y_cur + 0.5 * dt_b * k2)
            k4 = hcw_rhs(ti + dt_b, y_cur + dt_b * k3)
            y_cur = y_cur + (dt_b / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            r_b[i_s + 1] = y_cur[:3]
            v_b[i_s + 1] = y_cur[3:]

        # Full nominal trajectory on 1 s grid [0, t_safe]: powered on [0, 60 s], coasting on [60, 2900 s]
        r_full_nom = np.zeros((len(t_safe_fine), 3))
        v_full_nom = np.zeros((len(t_safe_fine), 3))
        for k, tk in enumerate(t_safe_fine):
            if tk <= t_burn:
                idx_b = int(round(tk / dt_b))
                r_full_nom[k] = r_b[idx_b]
                v_full_nom[k] = v_b[idx_b]
            else:
                r_full_nom[k] = hcw_coast_pos(n_eff_lean, r_b[-1], v_b[-1], float(tk - t_burn))
                v_full_nom[k] = hcw_coast_vel(n_eff_lean, r_b[-1], v_b[-1], float(tk - t_burn))

        # Solve true pointwise coupled tube fixed point enclosing the full finite-burn + worst-case coasting tube!
        r_box_f, v_box_f, d_cert_f, r_tube_f, v_tube_f = solve_coupled_tube_fp(r_full_nom, v_full_nom, RHO_550_QUIET)

        # Sweep EVERY mid-burn cutoff epoch t_f in [45, 60] s (1 s steps) AND verify ALL post-burn t_f in [60, 2900] s!
        worst_cutoff_margin = 1e9
        worst_cutoff_apriori = 1e9
        worst_cutoff_tf = 0.0
        worst_cutoff_t = 0.0
        cutoff_margins_by_tf = {}
        for tf_int in list(range(int(t_commit_fin), int(t_burn) + 1)):
            idx_tf = int(round(tf_int / dt_b))
            r_tf, v_tf = r_b[idx_tf], v_b[idx_tf]
            m_tf = 1e9
            m_tf_ap = 1e9
            t_tf_min = 0.0
            for k in range(tf_int, len(t_safe_fine)):
                tk = float(t_safe_fine[k])
                r_c = hcw_coast_pos(n_eff_lean, r_tf, v_tf, tk - tf_int)
                sep = float(np.linalg.norm(r_c - deb_lvlh_safe[k]))
                m_k = sep - (R_KOZ + d_cert_f * float(unit_i_pert_1s[k - tf_int]))
                m_ap = sep - (R_KOZ + d_cert_f * float(unit_i_pert_1s[k]))
                if m_k < m_tf:
                    m_tf, t_tf_min = m_k, tk
                if m_ap < m_tf_ap:
                    m_tf_ap = m_ap
            for idx_d, td in enumerate(t_fly_dense):
                r_c = hcw_coast_pos(n_eff_lean, r_tf, v_tf, float(td) - tf_int)
                sep = float(np.linalg.norm(r_c - deb_lvlh_dense[idx_d]))
                i_p_d = d_cert_f * float(np.interp(float(td) - tf_int, t_safe_fine, unit_i_pert_1s))
                i_p_t0 = d_cert_f * float(np.interp(float(td), t_safe_fine, unit_i_pert_1s))
                m_d = sep - (R_KOZ + i_p_d)
                m_ap_d = sep - (R_KOZ + i_p_t0)
                if m_d < m_tf:
                    m_tf, t_tf_min = m_d, float(td)
                if m_ap_d < m_tf_ap:
                    m_tf_ap = m_ap_d
            if tf_int in (45, 50, 55, 60):
                cutoff_margins_by_tf[f"tf_{tf_int}s_margin_m"] = round(m_tf, 2)
                cutoff_margins_by_tf[f"tf_{tf_int}s_t0_apriori_margin_m"] = round(m_tf_ap, 2)
            if m_tf < worst_cutoff_margin:
                worst_cutoff_margin = m_tf
                worst_cutoff_tf = float(tf_int)
                worst_cutoff_t = t_tf_min
            if m_tf_ap < worst_cutoff_apriori:
                worst_cutoff_apriori = m_tf_ap

        # Live Tudat validation on EXACT MATCHING 1.0 s grid (eliminating any np.interp orbital sagitta error!)
        def propagate_from_lvlh_state(tf_s: float, r_lvlh_tf: np.ndarray, v_lvlh_tf: np.ndarray, env_bodies, deb_1s_states: np.ndarray) -> Tuple[float, float]:
            k_tf = int(round(tf_s))
            r_ref_tf = sc_ref_safe_f[k_tf, :3]
            v_ref_tf = sc_ref_safe_f[k_tf, 3:]
            rh, th, ch = lvlh_basis(r_ref_tf, v_ref_tf)
            h_vec = np.cross(r_ref_tf, v_ref_tf)
            omega_tf = h_vec / (np.linalg.norm(r_ref_tf) ** 2)
            dr_eci = r_lvlh_tf[0] * rh + r_lvlh_tf[1] * th + r_lvlh_tf[2] * ch
            dv_rot = v_lvlh_tf[0] * rh + v_lvlh_tf[1] * th + v_lvlh_tf[2] * ch
            dv_eci = dv_rot + np.cross(omega_tf, dr_eci)
            s_tf = np.concatenate([r_ref_tf + dr_eci, v_ref_tf + dv_eci])
            tp, sp, _ = propagate_body(env_bodies, "Spacecraft", s_tf, tf_s, t_safe, step=1.0)
            return min_miss_hermite(tp, sp, t_safe_fine[k_tf:], deb_1s_states[k_tf:])

        idx_45 = int(round(t_commit_fin / dt_b))
        d_cut45_q, t_cut45_q = propagate_from_lvlh_state(t_commit_fin, r_b[idx_45], v_b[idx_45], bodies_q, deb_safe_f)
        d_full60_q, t_full60_q = propagate_from_lvlh_state(t_burn, r_b[-1], v_b[-1], bodies_q, deb_safe_f)
        d_cut45_a, _ = propagate_from_lvlh_state(t_commit_fin, r_b[idx_45], v_b[idx_45], bodies_a, deb_safe_a_1s)

        u_peak_N = SC_MASS * float(np.linalg.norm((2.0 / t_burn) * dv_tot_vec))
        dv_at_commit = float(np.linalg.norm(dv_tot_vec)) * (t_commit_fin / t_burn - math.sin(2.0 * math.pi * t_commit_fin / t_burn) / (2.0 * math.pi))
        drift_safe_examples[label] = {
            "mode": "finite_duration_smooth_burn_midcutoff_coupled_tube_fp",
            "t_burn_s": t_burn,
            "t_commit_s": t_commit_fin,
            "t_safe_horizon_s": t_safe,
            "peak_thrust_N": round(u_peak_N, 4),
            "total_dv_mps": round(float(np.linalg.norm(dv_tot_vec)), 6),
            "dv_delivered_at_t_commit_mps": round(dv_at_commit, 6),
            "r_max_coupled_tube_box_m": r_box_f,
            "v_max_coupled_tube_box_mps": round(v_box_f, 3),
            "worst_case_tube_r_max_m": round(r_tube_f, 2),
            "worst_case_tube_v_max_mps": round(v_tube_f, 4),
            "delta_pert_safe_cert_mps2": d_cert_f,
            "i_pert_from_tcommit_2855s_m": round(float(d_cert_f * unit_i_pert_1s[int(t_safe - t_commit_fin)]), 2),
            "worst_midburn_cutoff_margin_m": round(worst_cutoff_margin, 2),
            "worst_midburn_cutoff_t0_apriori_margin_m": round(worst_cutoff_apriori, 2),
            "worst_midburn_cutoff_tf_s": worst_cutoff_tf,
            "worst_midburn_cutoff_epoch_s": round(worst_cutoff_t, 2),
            "cutoff_margins_sample": cutoff_margins_by_tf,
            "coupled_tube_self_consistent_quiet": bool(
                r_tube_f <= r_box_f and v_tube_f <= v_box_f and worst_cutoff_margin > 0.0 and worst_cutoff_apriori > 0.0
            ),
            "tudat_cutoff_45s_quiet_min_miss_m": round(d_cut45_q, 2),
            "tudat_cutoff_45s_quiet_t_ca_s": round(t_cut45_q, 3),
            "tudat_cutoff_45s_active_unpinned_min_miss_m": round(d_cut45_a, 2),
            "tudat_full_60s_quiet_min_miss_m": round(d_full60_q, 2),
            "tudat_full_60s_quiet_t_ca_s": round(t_full60_q, 3),
        }

    # 8. Point 10: Unpinned TCA Robustness Tests (NO TCA re-pinning!)
    sc_act_t, sc_act_s, sc_diag_a = propagate_body(
        bodies_a, "Spacecraft", sc_state0, t0, t_end, step=step, record_drag=True
    )
    deb_act_t, deb_act_s, deb_diag_a = propagate_body(
        bodies_a, "Debris", deb_state0, t0, t_end, step=step, record_drag=True
    )
    unman_act_miss, unman_act_t = min_miss_hermite(sc_act_t, sc_act_s, deb_act_t, deb_act_s)

    # Apply bare quiet-Sun 1000.0 m converged prograde & retrograde burns UNPINNED under active Sun (10x drag)
    bare_unpinned = {}
    for bname in ["branch_prograde", "branch_retrograde"]:
        dv_b = np.array(results_branches[bname]["dv_lvlh_mps"], dtype=float)
        d_act, t_act, _ = eval_miss_distance(
            bodies_a, sc_state0, deb_act_t, deb_act_s, dv_b, t0, t_tca, t_end, step=step
        )
        bare_unpinned[bname] = {
            "quiet_miss_m": float(results_branches[bname]["coasting_min_miss_m"]),
            "active_unpinned_miss_m": round(d_act, 3),
            "miss_shift_m": round(d_act - float(results_branches[bname]["coasting_min_miss_m"]), 3),
            "active_t_ca_s": round(t_act, 4),
            "koz_violated_under_solar_storm": bool(d_act < R_KOZ),
        }

    unpinned_tca_test = {
        "unmaneuvered_quiet_miss_m": round(unman_min_dist, 4),
        "unmaneuvered_active_unpinned_miss_m": round(unman_act_miss, 4),
        "unmaneuvered_miss_shift_m": round(unman_act_miss - unman_min_dist, 4),
        "unmaneuvered_tca_shift_s": round(unman_act_t - unman_t_min, 5),
        "bare_1000m_burns_under_unpinned_solar_storm": bare_unpinned,
        "i_pert_buffered_burns_under_unpinned_solar_storm": {
            k: {
                "quiet_miss_m": v.get("tudat_quiet_min_miss_m", v.get("tudat_cutoff_45s_quiet_min_miss_m")),
                "active_unpinned_miss_m": v.get("tudat_active_unpinned_min_miss_m", v.get("tudat_cutoff_45s_active_unpinned_min_miss_m")),
                "koz_cleared_under_solar_storm": bool(
                    v.get("tudat_active_unpinned_min_miss_m", v.get("tudat_cutoff_45s_active_unpinned_min_miss_m", 0.0)) >= R_KOZ
                ),
            }
            for k, v in drift_safe_examples.items()
        },
        "measured_tudat_drag_diagnostics": {
            "quiet_F107_70_sc": sc_diag_q,
            "quiet_F107_70_deb": deb_diag_q,
            "active_F107_200_sc": sc_diag_a,
            "active_F107_200_deb": deb_diag_a,
        },
    }

    # 9. Point 5: Fixed-epoch (t=0) vs Free-epoch (t_b in [0, T]) comparison at 0.50, 0.75, 1.00, 1.25 orbits
    free_vs_fixed: List[Dict[str, object]] = []
    for lead_orb in [0.50, 0.75, 1.00, 1.25]:
        t_lead = round(lead_orb * t_orb, 2)
        n_steps = max(150, int(round(t_lead / 9.565)))
        dt_c = t_lead / n_steps
        t_end_c = t_lead + 0.15 * t_orb
        _, sc_b, _ = propagate_body(bodies_q, "Spacecraft", sc_state_tca, t_lead, 0.0, step=dt_c)
        _, deb_b, _ = propagate_body(bodies_q, "Debris", deb_state_tca, t_lead, 0.0, step=dt_c)
        sc0_c, deb0_c = sc_b[0], deb_b[0]
        ts_sc_ref, ss_sc_ref, _ = propagate_body(bodies_q, "Spacecraft", sc0_c, 0.0, t_end_c, step=dt_c)
        ts_deb, ss_deb, _ = propagate_body(bodies_q, "Debris", deb0_c, 0.0, t_end_c, step=dt_c)

        def eval_at_idx(tb_idx: int, dv_vec: np.ndarray) -> float:
            tb = float(ts_sc_ref[tb_idx])
            s_tb = ss_sc_ref[tb_idx].copy()
            r_h, t_h, c_h = lvlh_basis(s_tb[:3], s_tb[3:])
            s_tb[3:] += dv_vec[0] * r_h + dv_vec[1] * t_h + dv_vec[2] * c_h
            ts_p, ss_p, _ = propagate_body(bodies_q, "Spacecraft", s_tb, tb, t_end_c, step=dt_c)
            d_min, _ = min_miss_hermite(ts_p, ss_p, ts_deb, ss_deb)
            return d_min

        fracs = [0.0, 0.10, 0.14, 0.18, 0.25, 0.35, 0.50] if lead_orb >= 1.0 else [0.0, 0.10, 0.20]
        epoch_grid = []
        best_free = (1e9, 0.0, 0.0, "")
        fixed_t0_dv = 1e9
        fixed_t0_br = ""
        for frac in fracs:
            tb_idx = int(round(frac * n_steps))
            tb_s = float(ts_sc_ref[tb_idx])
            rem_orb = (t_lead - tb_s) / t_orb
            b_dv = 1e9
            b_br = ""
            for bname, g, bnds in [
                ("retrograde", np.array([-0.02, -0.07 / max(rem_orb, 0.25), 0.0]), [(-2, 2), (-2, 0), (-2, 2)]),
                ("prograde", np.array([0.02, 0.07 / max(rem_orb, 0.25), 0.0]), [(-2, 2), (0, 2), (-2, 2)]),
            ]:
                res_e = minimize(
                    lambda x: float(np.linalg.norm(x)),
                    g,
                    method="SLSQP",
                    bounds=bnds,
                    constraints=[{"type": "ineq", "fun": lambda x: eval_at_idx(tb_idx, np.asarray(x)) - R_KOZ}],
                    options={"ftol": 1e-8, "eps": 1e-5, "maxiter": 120},
                )
                dm = eval_at_idx(tb_idx, np.asarray(res_e.x))
                nv = float(np.linalg.norm(res_e.x))
                if dm >= R_KOZ - 0.5 and nv < b_dv:
                    b_dv = nv
                    b_br = bname
            epoch_grid.append({
                "burn_frac": frac,
                "burn_epoch_s": round(tb_s, 1),
                "remaining_orbits": round(rem_orb, 3),
                "best_branch": b_br,
                "dv_mps": round(b_dv, 6),
            })
            if frac == 0.0:
                fixed_t0_dv = b_dv
                fixed_t0_br = b_br
            if b_dv < best_free[0]:
                best_free = (b_dv, tb_s, rem_orb, b_br)

        free_vs_fixed.append({
            "lead_orbits": lead_orb,
            "lead_time_s": t_lead,
            "fixed_t0_dv_mps": round(fixed_t0_dv, 6),
            "fixed_t0_branch": fixed_t0_br,
            "free_epoch_best_dv_mps": round(best_free[0], 6),
            "free_epoch_best_tb_s": round(best_free[1], 1),
            "free_epoch_remaining_orbits": round(best_free[2], 3),
            "free_epoch_best_branch": best_free[3],
            "free_vs_fixed_savings_pct": round((fixed_t0_dv - best_free[0]) / fixed_t0_dv * 100.0, 2),
            "epoch_grid": epoch_grid,
        })

    # 10. Expanded 16-case sweep (Points 7, 8, 12, 15) with real Tudat J2+SRP+drag
    def run_sweep_case(
        case_id: str,
        lead_orbits: float,
        miss0_m: float,
        angle_deg: float,
        solar_mode: str = "quiet",
    ) -> Dict[str, object]:
        b_env = bodies_q if solar_mode == "quiet" else bodies_a
        rho_use = RHO_550_QUIET if solar_mode == "quiet" else RHO_550_ACTIVE
        t_lead = round(lead_orbits * t_orb, 2)
        n_steps = max(150, int(round(t_lead / 9.565)))
        dt_c = t_lead / n_steps
        t_end_c = t_lead + 0.15 * t_orb
        dt_fine_c = dt_c / 10.0

        deb_tca_c = sc_state_tca.copy()
        deb_tca_c[:3] = sc_state_tca[:3] + miss0_m * r_hat
        ang_rad = math.radians(angle_deg)
        deb_tca_c[3:] = v_mag * (math.cos(ang_rad) * t_hat + math.sin(ang_rad) * c_hat)

        _, sc_b, _ = propagate_body(b_env, "Spacecraft", sc_state_tca, t_lead, 0.0, step=dt_c)
        _, deb_b, _ = propagate_body(b_env, "Debris", deb_tca_c, t_lead, 0.0, step=dt_c)
        sc0_c, deb0_c = sc_b[0], deb_b[0]
        deb_t_c, deb_s_c, _ = propagate_body(b_env, "Debris", deb0_c, 0.0, t_end_c, step=dt_c)

        best_dv_c = None
        best_norm_c = 1e9
        best_branch_c = ""
        for bname, init_guess, bnds in [
            ("retrograde", np.array([-0.03, -0.10 / max(lead_orbits, 0.2), 0.0]), [(-2.0, 2.0), (-3.0, 0.0), (-2.0, 2.0)]),
            ("prograde", np.array([0.03, 0.10 / max(lead_orbits, 0.2), 0.0]), [(-2.0, 2.0), (0.0, 3.0), (-2.0, 2.0)]),
        ]:
            res_c = minimize(
                lambda x: float(np.linalg.norm(x)),
                init_guess,
                method="SLSQP",
                bounds=bnds,
                constraints=[{
                    "type": "ineq",
                    "fun": lambda x: eval_miss_distance(
                        b_env, sc0_c, deb_t_c, deb_s_c,
                        np.asarray(x, dtype=float), 0.0, t_lead, t_end_c, step=dt_c
                    )[0] - R_KOZ,
                }],
                options={"ftol": 1e-8, "eps": 1e-5, "maxiter": 150},
            )
            cand_dv = np.asarray(res_c.x, dtype=float)
            cand_miss, _, _ = eval_miss_distance(
                b_env, sc0_c, deb_t_c, deb_s_c, cand_dv, 0.0, t_lead, t_end_c, step=dt_c
            )
            cand_norm = float(np.linalg.norm(cand_dv))
            if cand_miss >= R_KOZ - 0.5 and cand_norm < best_norm_c:
                best_norm_c = cand_norm
                best_dv_c = cand_dv
                best_branch_c = bname

        t_rf, s_rf, _ = propagate_body(b_env, "Spacecraft", sc0_c, 0.0, t_lead, step=dt_fine_c)
        res_c_diag = measure_lvlh_residual(
            b_env, sc0_c, t_rf, s_rf, best_dv_c, 0.0, t_lead, dt_fine_c, n_kep, n_eff
        )
        # Case-matched honest envelope box (at least 1100 m / 0.70 m/s, expanded if excursion or speed exceeds baseline box)
        r_box = max(R_MAX_ENVELOPE, math.ceil(res_c_diag["max_lvlh_excursion_m"] / 50.0) * 50.0)
        v_box = max(V_MAX_ENVELOPE, math.ceil(res_c_diag["max_lvlh_speed_mps"] * 10.0) / 10.0)
        b_case = compute_perturbation_budget(mu_earth, ref_j2, r_box, v_box, rho_use, use_neff=True)
        delta_case = math.ceil(b_case["delta_total_exact_mps2"] * 1e7) / 1e7

        # 3D spectral-norm LB (evaluated with case-matched honest delta_case)
        s_sup_3d, i_3d, lb_3d, lb_3d_unpert = compute_exact_spectral_dv_lb(
            n_eff_lean, delta_case, R_KOZ, miss0_m, t_lead
        )
        # 2D encounter B-plane spectral-norm LB (Point 8 + F3 tilt margin R_B = 999.5 m!)
        e1_c, e2_c, _ = encounter_bplane_basis(angle_deg)
        s_sup_b, i_b, lb_b, lb_b_unpert = compute_bplane_dv_lb(
            n_eff_lean, e1_c, e2_c, delta_case, R_B_CERT, miss0_m, t_lead
        )
        # Measure actual B-plane separation at fixed nominal TCA in Tudat to verify R_B_CERT <= ||r(T) - r_deb(T)||_B
        s_opt = sc0_c.copy()
        r0_c, t0_c, c0_c = lvlh_basis(sc0_c[:3], sc0_c[3:])
        s_opt[3:] += best_dv_c[0] * r0_c + best_dv_c[1] * t0_c + best_dv_c[2] * c0_c
        t_opt, s_opt_hist, _ = propagate_body(b_env, "Spacecraft", s_opt, 0.0, t_lead, step=dt_c)
        idx_d_tca = int(np.argmin(np.abs(deb_t_c - t_lead)))
        r_rf_tca = s_rf[-1, :3]
        v_rf_tca = s_rf[-1, 3:]
        rh_t, th_t, ch_t = lvlh_basis(r_rf_tca, v_rf_tca)
        dr_tca_eci = s_opt_hist[-1, :3] - deb_s_c[idx_d_tca, :3]
        dr_tca_lvlh = np.array([np.dot(dr_tca_eci, rh_t), np.dot(dr_tca_eci, th_t), np.dot(dr_tca_eci, ch_t)])
        bplane_dist_tca = float(math.hypot(float(np.dot(e1_c, dr_tca_lvlh)), float(np.dot(e2_c, dr_tca_lvlh))))
        return {
            "case_id": case_id,
            "solar_mode": solar_mode,
            "lead_orbits": lead_orbits,
            "lead_time_s": t_lead,
            "initial_miss_m": miss0_m,
            "crossing_angle_deg": angle_deg,
            "best_branch_t0": best_branch_c,
            "dv_num_t0_mps": round(best_norm_c, 6),
            "bplane_dist_at_tca_m": round(bplane_dist_tca, 3),
            "bplane_cert_cleared": bool(bplane_dist_tca >= R_B_CERT),
            "max_lvlh_excursion_m": round(res_c_diag["max_lvlh_excursion_m"], 1),
            "max_lvlh_speed_mps": round(res_c_diag["max_lvlh_speed_mps"], 3),
            "max_lvlh_residual_neff_mps2": float(f"{res_c_diag['max_lvlh_residual_neff_mps2']:.3e}"),
            "envelope_r_box_m": r_box,
            "envelope_v_box_mps": v_box,
            "delta_case_mps2": delta_case,
            "spec_sup_3d_s": round(s_sup_3d, 1),
            "i_pert_3d_m": round(i_3d, 1),
            "dv_lb_3d_mps": round(max(0.0, lb_3d), 6),
            "dv_lb_3d_raw_mps": round(lb_3d, 6),
            "sharpness_3d_pct": round(max(0.0, lb_3d) / best_norm_c * 100.0, 1),
            "dv_lb_3d_unpert_mps": round(lb_3d_unpert, 6),
            "spec_sup_bplane_s": round(s_sup_b, 1),
            "i_pert_bplane_m": round(i_b, 1),
            "dv_lb_bplane_mps": round(max(0.0, lb_b), 6),
            "dv_lb_bplane_raw_mps": round(lb_b, 6),
            "sharpness_bplane_pct": round(max(0.0, lb_b) / best_norm_c * 100.0, 1),
            "dv_lb_bplane_unpert_mps": round(lb_b_unpert, 6),
        }

    sweep_specs = [
        # Lead-time horizon sweep (7 cases)
        ("lead_0.25orb", 0.25, 45.0, 25.0, "quiet"),
        ("lead_0.40orb", 0.40, 45.0, 25.0, "quiet"),
        ("lead_0.50orb_baseline", 0.50, 45.0, 25.0, "quiet"),
        ("lead_0.75orb", 0.75, 45.0, 25.0, "quiet"),
        ("lead_0.90orb", 0.90, 45.0, 25.0, "quiet"),
        ("lead_1.00orb", 1.00, 45.0, 25.0, "quiet"),
        ("lead_1.25orb", 1.25, 45.0, 25.0, "quiet"),
        # Initial miss-distance sweep (3 cases)
        ("miss_0m_0.50orb", 0.50, 0.0, 25.0, "quiet"),
        ("miss_200m_0.50orb", 0.50, 200.0, 25.0, "quiet"),
        ("miss_500m_0.50orb", 0.50, 500.0, 25.0, "quiet"),
        # Crossing-angle sweep showcasing B-plane sharpening (5 cases)
        ("angle_45deg_0.50orb", 0.50, 45.0, 45.0, "quiet"),
        ("angle_60deg_0.50orb", 0.50, 45.0, 60.0, "quiet"),
        ("angle_90deg_0.50orb", 0.50, 45.0, 90.0, "quiet"),
        ("angle_120deg_0.50orb", 0.50, 45.0, 120.0, "quiet"),
        ("angle_150deg_0.50orb", 0.50, 45.0, 150.0, "quiet"),
        # Live active-solar propagation case (F10.7 = 200, 10x atmospheric drag in Tudat!)
        ("active_solar_0.50orb", 0.50, 45.0, 25.0, "active"),
    ]
    multicase_sweep = [run_sweep_case(*spec) for spec in sweep_specs]

    # Exact bisection zero-crossing lead time (where 3D & B-plane bounds hit 0 under quiet & active baseline boxes)
    def find_zero_crossing(delta_val: float, e1=None, e2=None) -> float:
        lo, hi = 0.50, 1.50
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            tl = float(mid * t_orb)
            if e1 is None:
                _, _, lb, _ = compute_exact_spectral_dv_lb(n_eff_lean, delta_val, R_KOZ, 45.0, tl, n_grid=2000)
            else:
                _, _, lb, _ = compute_bplane_dv_lb(n_eff_lean, e1, e2, delta_val, R_B_CERT, 45.0, tl, n_grid=2000)
            if lb > 0.0:
                lo = mid
            else:
                hi = mid
        return round(0.5 * (lo + hi), 4)

    lead_horizon_zero_crossings = {
        "quiet_3d_zero_crossing_orbits": find_zero_crossing(delta_cert_quiet),
        "active_3d_zero_crossing_orbits": find_zero_crossing(delta_cert_active),
        "quiet_bplane25_zero_crossing_orbits": find_zero_crossing(delta_cert_quiet, e1_25, e2_25),
        "active_bplane25_zero_crossing_orbits": find_zero_crossing(delta_cert_active, e1_25, e2_25),
    }

    # Exact TikZ plot curves on [0.05, 1.25] orbits for Figures 1 & 2
    e1_90, e2_90, _ = encounter_bplane_basis(90.0)
    e1_150, e2_150, _ = encounter_bplane_basis(150.0)
    fig_curves = []
    for orb in np.linspace(0.05, 1.25, 25):
        tl = float(orb * t_orb)
        s3 = hcw_spec_norm(n_eff_lean, tl)
        sb25 = hcw_bplane_spec_norm(n_eff_lean, e1_25, e2_25, tl)
        sb90 = hcw_bplane_spec_norm(n_eff_lean, e1_90, e2_90, tl)
        sb150 = hcw_bplane_spec_norm(n_eff_lean, e1_150, e2_150, tl)
        _, i_p_q, _, _ = compute_exact_spectral_dv_lb(n_eff_lean, delta_cert_quiet, R_KOZ, 45.0, tl, n_grid=1500)
        gron_q = delta_cert_quiet / (2.0 * n_eff_lean ** 2) * (math.exp(2.0 * n_eff_lean * tl) - 1.0)
        fig_curves.append({
            "orbits": round(float(orb), 3),
            "sigma_3d_s": round(s3, 1),
            "sigma_b25_s": round(sb25, 1),
            "sigma_b90_s": round(sb90, 1),
            "sigma_b150_s": round(sb150, 1),
            "i_pert_quiet_m": round(i_p_q, 1),
            "gronwall_quiet_m": round(gron_q, 1),
        })

    best_branch = min(
        results_branches.items(),
        key=lambda kv: float(kv[1]["dv_norm_mps"]) if kv[1]["koz_cleared"] else 1e9,
    )

    out = {
        "scenario": "LEO Starlink-Altitude (550 km, i=53 deg) Perturbed J2+SRP+ExponentialDrag Conjunction CAM (v3)",
        "software_stack": {
            "tudatpy_version": "1.1.0",
            "pygmo_version": pg.__version__,
            "propagator": (
                "RK4 fixed-step (9.565 s, exact 300 steps to TCA = 2869.5 s), "
                "Earth spherical harmonics (2,0) J2 + Earth ExponentialAtmosphere aerodynamic drag "
                "(H = 65 km, C_D = 2.2, quiet rho_550 = 1.5e-13 kg/m^3 / active 1.5e-12 kg/m^3) + "
                "Sun cannonball SRP with Earth occultation"
            ),
            "optimizer": "pygmo DE (35 gen, pop 18, seed 42) + SciPy SLSQP boundary polish (fixed t0 and free-epoch grid)",
        },
        "orbital_parameters": {
            "altitude_km": ALTITUDE / 1e3,
            "semi_major_axis_km": round(SMA / 1e3, 3),
            "inclination_deg": INC_DEG,
            "n_kep_rad_s": round(n_kep, 8),
            "n_eff_rad_s": n_eff_lean,
            "orbital_period_s": round(t_orb, 2),
            "lead_time_tca_s": t_tca,
            "window_duration_s": round(t_end, 2),
            "r_koz_m": R_KOZ,
            "r_max_envelope_m": R_MAX_ENVELOPE,
            "v_max_envelope_mps": V_MAX_ENVELOPE,
        },
        "j2_reference_orbit_analysis": {k: (round(v, 8) if isinstance(v, float) and abs(v) > 1e-3 else float(f"{v:.4e}")) for k, v in ref_j2.items()},
        "perturbation_certificate": {
            "quiet_1100m_neff": {k: (round(v, 2) if k.endswith("_m") or k.endswith("_mps") else float(f"{v:.4e}")) for k, v in budget_quiet_1100.items()},
            "active_1100m_neff": {k: (round(v, 2) if k.endswith("_m") or k.endswith("_mps") else float(f"{v:.4e}")) for k, v in budget_active_1100.items()},
            "quiet_1100m_nkep_comparison": {k: (round(v, 2) if k.endswith("_m") or k.endswith("_mps") else float(f"{v:.4e}")) for k, v in budget_nkep_quiet_1100.items()},
            "delta_pert_quiet_cert_mps2": delta_cert_quiet,
            "delta_pert_active_cert_mps2": delta_cert_active,
            "hcw_spec_sup_3d_at_tca_s": round(spec_sup_tca, 2),
            "hcw_i_pert_3d_quiet_at_tca_m": round(i_pert_quiet_tca, 2),
            "hcw_i_pert_3d_active_at_tca_m": round(i_pert_active_tca, 2),
            "dv_lb_3d_quiet_mps": round(dv_lb_quiet_tca, 6),
            "dv_lb_3d_active_mps": round(dv_lb_active_tca, 6),
            "dv_lb_3d_unperturbed_limit_mps": round(dv_lb_unpert_tca, 6),
            "hcw_spec_sup_bplane25_at_tca_s": round(b_sup_25, 2),
            "hcw_i_pert_bplane25_quiet_at_tca_m": round(i_b_quiet_25, 2),
            "hcw_i_pert_bplane25_active_at_tca_m": round(i_b_active_25, 2),
            "dv_lb_bplane25_quiet_mps": round(dv_lb_b_quiet_25, 6),
            "dv_lb_bplane25_active_mps": round(dv_lb_b_active_25, 6),
            "dv_lb_bplane25_unperturbed_limit_mps": round(dv_lb_b_unpert_25, 6),
            "lead_horizon_zero_crossings": lead_horizon_zero_crossings,
        },
        "unmaneuvered_baseline": {
            "min_miss_distance_m": round(unman_min_dist, 4),
            "time_of_min_miss_s": round(unman_t_min, 4),
            "dist_at_nominal_tca_m": round(unman_dist_tca, 4),
            "koz_violated": bool(unman_min_dist < R_KOZ),
        },
        "along_track_branches_fixed_t0": results_branches,
        "branch_comparison_fixed_t0": branch_comparison,
        "selected_fixed_t0_cam": {
            "branch": best_branch[0],
            **best_branch[1],
        },
        "post_commit_drift_safety_i_pert_examples": drift_safe_examples,
        "unpinned_tca_robustness_test": unpinned_tca_test,
        "free_vs_fixed_epoch_comparison": free_vs_fixed,
        "multicase_sweep": multicase_sweep,
        "figure_curves": fig_curves,
    }

    out_path = Path(__file__).resolve().parent.parent / "data" / "tudat_benchmark_baseline.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nSaved v3 baseline to: {out_path}")


if __name__ == "__main__":
    main()
