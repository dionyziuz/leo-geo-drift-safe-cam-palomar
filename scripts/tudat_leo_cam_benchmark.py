#!/usr/bin/env python3
"""Tudat + Pygmo + SLSQP LEO Starlink-Altitude (550 km) Conjunction & Drift-Safe CAM Benchmark.

Propagates a realistic 550 km LEO conjunction scenario under Earth spherical-harmonic J2
gravity + Solar Radiation Pressure (SRP) using `tudatpy 1.1.0`, discovers both along-track
branches with `pygmo 2.19.7` Differential Evolution, polishes each branch to the exact
1000.0 m KOZ boundary with `scipy.optimize.minimize` (SLSQP), measures exact osculating-LVLH
nonlinear perturbation residuals, and writes `data/tudat_benchmark_baseline.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pygmo as pg
from scipy.optimize import minimize
from tudatpy.astro import element_conversion
from tudatpy.dynamics import environment_setup, propagation_setup, simulator
from tudatpy.interface import spice


# --- Physical & Orbital Constants (LEO Starlink-class, 550 km circular, i = 53 deg) ---
R_EARTH = 6378.137e3        # m
ALTITUDE = 550.0e3          # m
SMA = R_EARTH + ALTITUDE    # 6928.137 km
ECC = 1.0e-4
INC_DEG = 53.0
RAAN_DEG = 20.0
AOP_DEG = 0.0
TA_DEG = 0.0

SC_MASS = 260.0             # kg (Starlink-class)
SC_AREA = 10.0              # m^2
SC_CR = 1.2
DEB_MASS = 50.0             # kg (debris fragment)
DEB_AREA = 1.0              # m^2
DEB_CR = 1.2

R_KOZ = 1000.0              # m (1.0 km Keep-Out Ellipsoid radius)
G0 = 9.80665                # m/s^2
ISP_HALL = 1640.0           # s (Hall-effect electric propulsion)
ISP_CHEM = 230.0            # s (hydrazine chemical thruster)


_BODIES = None


def lvlh_basis(r_vec: np.ndarray, v_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal LVLH (Radial, Along-Track, Cross-Track) basis from inertial (r, v)."""
    r_hat = r_vec / np.linalg.norm(r_vec)
    h_vec = np.cross(r_vec, v_vec)
    c_hat = h_vec / np.linalg.norm(h_vec)
    t_hat = np.cross(c_hat, r_hat)
    return r_hat, t_hat, c_hat


def create_environment():
    """Creates Tudat Earth + Sun environment with Starlink spacecraft & debris bodies."""
    bodies_to_create = ["Earth", "Sun"]
    body_settings = environment_setup.get_default_body_settings(
        bodies_to_create, "Earth", "J2000"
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

    return bodies


def propagate_body(
    bodies,
    body_name: str,
    initial_state: np.ndarray,
    t0: float,
    t1: float,
    step: float = 9.565,
) -> Tuple[np.ndarray, np.ndarray]:
    """Propagates a single body under Earth J2 spherical harmonics + Sun SRP in Tudat."""
    accel_settings = {
        body_name: {
            "Earth": [propagation_setup.acceleration.spherical_harmonic_gravity(2, 0)],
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
    prop_settings = propagation_setup.propagator.translational(
        ["Earth"],
        accel_models,
        [body_name],
        initial_state,
        t0,
        integrator,
        termination,
    )
    sim = simulator.create_dynamics_simulator(bodies, prop_settings)
    hist = sim.propagation_results.state_history
    times = np.array(sorted(hist.keys()), dtype=float)
    states = np.array([hist[t] for t in times], dtype=float)
    return times, states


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
    """Applies impulsive LVLH Δv at t0, coasts with u=0 under J2+SRP, returns continuous min miss."""
    r0 = sc_state0[:3]
    v0 = sc_state0[3:]
    r_hat, t_hat, c_hat = lvlh_basis(r0, v0)
    dv_inertial = dv_lvlh[0] * r_hat + dv_lvlh[1] * t_hat + dv_lvlh[2] * c_hat

    state_burn = sc_state0.copy()
    state_burn[3:] += dv_inertial

    sc_times, sc_states = propagate_body(bodies, "Spacecraft", state_burn, t0, t_end, step=step)
    min_dist, t_min = min_miss_hermite(sc_times, sc_states, deb_times, deb_states)
    idx_tca = int(np.argmin(np.abs(sc_times - t_tca)))
    idx_deb = int(np.argmin(np.abs(deb_times - t_tca)))
    dist_at_tca = float(np.linalg.norm(sc_states[idx_tca, :3] - deb_states[idx_deb, :3]))
    return min_dist, t_min - t0, dist_at_tca


def measure_lvlh_residual(
    bodies,
    sc_state0: np.ndarray,
    t_ref_fine: np.ndarray,
    s_ref_fine: np.ndarray,
    dv_lvlh: np.ndarray,
    t0: float,
    t_tca: float,
    step_fine: float,
    mean_motion: float,
) -> Tuple[float, float]:
    """Measures max osculating-LVLH excursion and nonlinear residual ||r̈_LVLH - a_HCW|| on [t0, t_tca]."""
    r_hat0, t_hat0, c_hat0 = lvlh_basis(sc_state0[:3], sc_state0[3:])
    state_burn = sc_state0.copy()
    state_burn[3:] += dv_lvlh[0] * r_hat0 + dv_lvlh[1] * t_hat0 + dv_lvlh[2] * c_hat0
    t_man, s_man = propagate_body(bodies, "Spacecraft", state_burn, t0, t_tca, step=step_fine)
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
    v_lvlh = (r_lvlh[2:] - r_lvlh[:-2]) / (2.0 * dt)
    a_lvlh = (r_lvlh[2:] - 2.0 * r_lvlh[1:-1] + r_lvlh[:-2]) / (dt**2)
    r_mid = r_lvlh[1:-1]
    n = mean_motion
    a_hcw = np.column_stack([
        3.0 * n**2 * r_mid[:, 0] + 2.0 * n * v_lvlh[:, 1],
        -2.0 * n * v_lvlh[:, 0],
        -(n**2) * r_mid[:, 2],
    ])
    d_pert = a_lvlh - a_hcw
    max_excursion = float(np.max(np.linalg.norm(r_lvlh, axis=1)))
    max_residual = float(np.max(np.linalg.norm(d_pert, axis=1)))
    return max_excursion, max_residual


class DriftSafeCAMProblem:
    """Pygmo UDP minimizing Δv subject to coasting miss distance ≥ R_KOZ under Tudat J2+SRP."""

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
    bodies = create_environment()
    _BODIES = bodies
    mu_earth = float(bodies.get("Earth").gravitational_parameter)

    mean_motion = math.sqrt(mu_earth / (SMA ** 3))
    t_orb = 2.0 * math.pi / mean_motion
    t0 = 0.0
    t_tca = 2869.5               # exact 5739 / 2 s (0.5 * T_orb = 2869.4964 s)
    step = 9.565                 # t_tca / 300 exact RK4 steps (hits t0 and t_tca cleanly)
    t_end = 390 * step           # 3730.35 s (0.65 * T_orb)
    step_fine = 0.9565           # t_tca / 3000 for osculating-LVLH residual measurement

    # 1. Construct spacecraft nominal state at t_tca (550 km circular, 53 deg inclination)
    sc_kep_tca = np.array([
        SMA, ECC, math.radians(INC_DEG), math.radians(AOP_DEG),
        math.radians(RAAN_DEG), math.radians(TA_DEG),
    ])
    sc_state_tca = np.array(
        element_conversion.keplerian_to_cartesian(sc_kep_tca, mu_earth), dtype=float
    )

    # 2. Construct crossing debris state at t_tca with 45 m radial miss (KOZ collision!)
    r_hat, t_hat, c_hat = lvlh_basis(sc_state_tca[:3], sc_state_tca[3:])
    deb_state_tca = sc_state_tca.copy()
    deb_state_tca[:3] = sc_state_tca[:3] + 45.0 * r_hat
    v_mag = np.linalg.norm(sc_state_tca[3:])
    cross_angle = math.radians(25.0)
    deb_state_tca[3:] = v_mag * (math.cos(cross_angle) * t_hat + math.sin(cross_angle) * c_hat)

    # 3. Back-propagate both spacecraft and debris from t_tca to exact maneuver epoch t0 = 0.0
    _, sc_back = propagate_body(bodies, "Spacecraft", sc_state_tca, t_tca, t0, step=step)
    _, deb_back = propagate_body(bodies, "Debris", deb_state_tca, t_tca, t0, step=step)
    sc_state0 = sc_back[0]
    deb_state0 = deb_back[0]

    # 4. Forward-propagate debris & unmaneuvered spacecraft over [t0, t_end]
    deb_times, deb_states = propagate_body(bodies, "Debris", deb_state0, t0, t_end, step=step)
    unman_min_dist, unman_t_min, unman_dist_tca = eval_miss_distance(
        bodies, sc_state0, deb_times, deb_states, np.zeros(3), t0, t_tca, t_end, step=step
    )

    # Pre-propagate fine unmaneuvered reference on [t0, t_tca] for LVLH residual checks
    t_ref_fine, s_ref_fine = propagate_body(
        bodies, "Spacecraft", sc_state0, t0, t_tca, step=step_fine
    )

    # 5. Analytical differential J2 + 2-body + SRP perturbation bounds
    p_sun = 4.56e-6
    delta_srp = abs((SC_CR * SC_AREA / SC_MASS) - (DEB_CR * DEB_AREA / DEB_MASS)) * p_sun
    j2 = 1.08263e-3
    delta_j2 = 3.0 * j2 * mu_earth * (R_EARTH ** 2) / (SMA ** 5) * R_KOZ
    delta_pert = delta_srp + delta_j2
    delta_j2_3d_jac = 9.4257e-6
    delta_2body_rad = 3.0 * mu_earth / (SMA ** 4) * (R_KOZ ** 2)
    delta_pert_3d_envelope = 1.005e-5
    hcw_tube_3d_tca = (delta_pert_3d_envelope / (2.0 * mean_motion ** 2)) * (
        math.exp(2.0 * mean_motion * t_tca) - 1.0
    )

    # 6. Pygmo DE global branch discovery + SciPy SLSQP local boundary polish for BOTH branches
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
            bodies, sc_state0, deb_times, deb_states, de_dv, t0, t_tca, t_end, step=step
        )

        # Local SLSQP polish driving coasting minimum miss distance onto exact R_KOZ = 1000.0 m
        slsqp_bounds = list(zip(bounds[0], bounds[1]))
        res = minimize(
            lambda x: float(np.linalg.norm(x)),
            de_dv,
            method="SLSQP",
            bounds=slsqp_bounds,
            constraints=[{
                "type": "ineq",
                "fun": lambda x: eval_miss_distance(
                    bodies, sc_state0, deb_times, deb_states,
                    np.asarray(x, dtype=float), t0, t_tca, t_end, step=step
                )[0] - R_KOZ,
            }],
            options={"ftol": 1e-9, "eps": 1e-5, "maxiter": 200},
        )
        best_dv = np.array(res.x, dtype=float)
        min_dist, t_min, dist_tca = eval_miss_distance(
            bodies, sc_state0, deb_times, deb_states, best_dv, t0, t_tca, t_end, step=step
        )
        max_exc, max_res = measure_lvlh_residual(
            bodies, sc_state0, t_ref_fine, s_ref_fine,
            best_dv, t0, t_tca, step_fine, mean_motion
        )
        dv_norm = float(np.linalg.norm(best_dv))
        dm_hall_g = SC_MASS * (1.0 - math.exp(-dv_norm / (ISP_HALL * G0))) * 1000.0
        dm_chem_g = SC_MASS * (1.0 - math.exp(-dv_norm / (ISP_CHEM * G0))) * 1000.0
        results_branches[branch_name] = {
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
            "max_lvlh_excursion_m": round(max_exc, 2),
            "max_lvlh_residual_mps2": float(f"{max_res:.4e}"),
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

    best_branch = min(
        results_branches.items(),
        key=lambda kv: float(kv[1]["dv_norm_mps"]) if kv[1]["koz_cleared"] else 1e9,
    )

    out = {
        "scenario": "LEO Starlink-Altitude (550 km, i=53 deg) Perturbed J2+SRP Conjunction CAM",
        "software_stack": {
            "tudatpy_version": "1.1.0",
            "pygmo_version": pg.__version__,
            "propagator": (
                "RK4 fixed-step (9.565 s, exact 300 steps to TCA = 2869.5 s), "
                "Earth spherical harmonics (2,0) J2 + Sun cannonball SRP with Earth occultation"
            ),
            "optimizer": "pygmo DE (35 gen, pop 18, seed 42) + SciPy SLSQP boundary polish",
        },
        "orbital_parameters": {
            "altitude_km": ALTITUDE / 1e3,
            "semi_major_axis_km": round(SMA / 1e3, 3),
            "inclination_deg": INC_DEG,
            "mean_motion_rad_s": round(mean_motion, 8),
            "orbital_period_s": round(t_orb, 2),
            "lead_time_tca_s": t_tca,
            "window_duration_s": round(t_end, 2),
            "r_koz_m": R_KOZ,
        },
        "perturbation_certificate": {
            "delta_srp_mps2": float(f"{delta_srp:.4e}"),
            "delta_j2_scalar_mps2": float(f"{delta_j2:.4e}"),
            "delta_pert_scalar_mps2": float(f"{delta_pert:.4e}"),
            "delta_j2_3d_jacobian_mps2": delta_j2_3d_jac,
            "delta_2body_radial_mps2": float(f"{delta_2body_rad:.4e}"),
            "delta_pert_3d_envelope_mps2": delta_pert_3d_envelope,
            "hcw_gronwall_tube_3d_envelope_at_tca_m": round(hcw_tube_3d_tca, 2),
            "hcw_gronwall_full_barrier_3d_envelope_at_tca_m": round(R_KOZ + hcw_tube_3d_tca, 2),
        },
        "unmaneuvered_baseline": {
            "min_miss_distance_m": round(unman_min_dist, 4),
            "time_of_min_miss_s": round(unman_t_min, 4),
            "dist_at_nominal_tca_m": round(unman_dist_tca, 4),
            "koz_violated": bool(unman_min_dist < R_KOZ),
        },
        "along_track_branches": results_branches,
        "branch_comparison": branch_comparison,
        "selected_optimal_drift_safe_cam": {
            "branch": best_branch[0],
            **best_branch[1],
        },
    }

    out_path = Path(__file__).resolve().parent.parent / "data" / "tudat_benchmark_baseline.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nSaved baseline to: {out_path}")


if __name__ == "__main__":
    main()
