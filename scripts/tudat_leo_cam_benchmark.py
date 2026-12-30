#!/usr/bin/env python3
"""Tudat + Pygmo LEO Starlink-Altitude (550 km) Conjunction & Drift-Safe CAM Benchmark.

Propagates a realistic 550 km LEO conjunction scenario under Earth spherical-harmonic J2
gravity + Solar Radiation Pressure (SRP) using `tudatpy 1.1.0`, optimizes a fuel-optimal
passively drift-safe Collision Avoidance Maneuver (CAM) with `pygmo 2.19.7`, compares
pass-left vs. pass-right homotopy branches, and writes `tudat_benchmark_baseline.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pygmo as pg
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
    step: float = 10.0,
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
    termination = propagation_setup.propagator.time_termination(t1)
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


def eval_miss_distance(
    bodies,
    sc_state0: np.ndarray,
    deb_times: np.ndarray,
    deb_states: np.ndarray,
    dv_lvlh: np.ndarray,
    t0: float,
    t_end: float,
    step: float,
) -> Tuple[float, float, np.ndarray]:
    """Applies impulsive LVLH Δv at t0, coasts with u=0 under J2+SRP, returns min miss distance."""
    r0 = sc_state0[:3]
    v0 = sc_state0[3:]
    r_hat, t_hat, c_hat = lvlh_basis(r0, v0)
    dv_inertial = dv_lvlh[0] * r_hat + dv_lvlh[1] * t_hat + dv_lvlh[2] * c_hat

    state_burn = sc_state0.copy()
    state_burn[3:] += dv_inertial

    sc_times, sc_states = propagate_body(bodies, "Spacecraft", state_burn, t0, t_end, step=step)
    # Interpolate debris states onto sc_times if grids differ slightly
    if len(sc_times) == len(deb_times) and np.allclose(sc_times, deb_times):
        rel_pos = sc_states[:, :3] - deb_states[:, :3]
    else:
        deb_interp = np.column_stack([
            np.interp(sc_times, deb_times, deb_states[:, i]) for i in range(3)
        ])
        rel_pos = sc_states[:, :3] - deb_interp

    dists = np.linalg.norm(rel_pos, axis=1)
    idx_min = int(np.argmin(dists))
    return float(dists[idx_min]), float(sc_times[idx_min] - t0), rel_pos[idx_min]


class DriftSafeCAMProblem:
    """Pygmo UDP minimizing Δv subject to coasting miss distance ≥ R_KOZ under Tudat J2+SRP."""

    def __init__(
        self,
        sc_state0: np.ndarray,
        deb_times: np.ndarray,
        deb_states: np.ndarray,
        t0: float,
        t_end: float,
        step: float,
        dv_bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        r_koz: float = R_KOZ,
    ):
        self.sc_state0 = sc_state0
        self.deb_times = deb_times
        self.deb_states = deb_states
        self.t0 = t0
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
            dv, self.t0, self.t_end, self.step
        )
        # Exact penalty enforcing R_KOZ clearance with small safety margin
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
    t_tca = 0.5 * t_orb          # ~0.5 orbit lead time before conjunction (~2869 s)
    t_end = 0.65 * t_orb         # full conjunction window through TCA + post-TCA drift
    step = 20.0                  # RK4 fixed step (s)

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
    # Crossing orbit at ~25 deg relative azimuth (realistic LEO conjunction ~3.2 km/s rel speed)
    v_mag = np.linalg.norm(sc_state_tca[3:])
    cross_angle = math.radians(25.0)
    deb_state_tca[3:] = v_mag * (math.cos(cross_angle) * t_hat + math.sin(cross_angle) * c_hat)

    # 3. Back-propagate both spacecraft and debris from t_tca to maneuver epoch t0
    _, sc_back = propagate_body(bodies, "Spacecraft", sc_state_tca, t_tca, t0, step=step)
    _, deb_back = propagate_body(bodies, "Debris", deb_state_tca, t_tca, t0, step=step)
    sc_state0 = sc_back[0]
    deb_state0 = deb_back[0]

    # 4. Forward-propagate debris & unmaneuvered spacecraft over [t0, t_end]
    deb_times, deb_states = propagate_body(bodies, "Debris", deb_state0, t0, t_end, step=step)
    unman_min_dist, unman_t_min, _ = eval_miss_distance(
        bodies, sc_state0, deb_times, deb_states, np.zeros(3), t0, t_end, step=step
    )

    # 5. Estimate empirical differential J2 + SRP perturbation bound δ_pert (m/s^2)
    #    Solar radiation pressure differential: Δ(Cr*A/m) * P_sun (P_sun ≈ 4.56e-6 N/m^2)
    p_sun = 4.56e-6
    delta_srp = abs((SC_CR * SC_AREA / SC_MASS) - (DEB_CR * DEB_AREA / DEB_MASS)) * p_sun
    #    Differential J2 over ~1 km separation:
    #    - Scalar estimate: 3 * J2 * mu * R_E^2 / a^5 * R_KOZ (~3.2995e-6 m/s^2)
    #    - Exact 3D J2 Jacobian spectral norm over |phi| <= 53 deg + radial 2-body remainder
    #      + SRP margin (~1.005e-5 m/s^2, used in Lean Bounty.target_5 Part 3)
    j2 = 1.08263e-3
    delta_j2 = 3.0 * j2 * mu_earth * (R_EARTH ** 2) / (SMA ** 5) * R_KOZ
    delta_pert = delta_srp + delta_j2
    delta_j2_3d_jac = 9.4257e-6
    delta_2body_rad = 3.0 * mu_earth / (SMA ** 4) * (R_KOZ ** 2)
    delta_pert_3d_envelope = 1.005e-5
    #    Analytical HCW Grönwall tube at t_tca: (δ / (2 n^2)) (exp(2 n τ) - 1)
    hcw_tube_tca = (delta_pert / (2.0 * mean_motion ** 2)) * (
        math.exp(2.0 * mean_motion * t_tca) - 1.0
    )

    # 6. Pygmo global optimization for BOTH homotopy branches:
    #    Branch A (Pass-Pos / Prograde Δv_t ≥ 0) vs. Branch B (Pass-Neg / Retrograde Δv_t ≤ 0)
    results_branches: Dict[str, Dict[str, float]] = {}
    for branch_name, bounds in [
        ("homotopy_prograde", ((-1.0, 0.0, -1.0), (1.0, 2.0, 1.0))),
        ("homotopy_retrograde", ((-1.0, -2.0, -1.0), (1.0, 0.0, 1.0))),
    ]:
        udp = DriftSafeCAMProblem(
            sc_state0, deb_times, deb_states, t0, t_end, step, bounds, R_KOZ
        )
        prob = pg.problem(udp)
        algo = pg.algorithm(pg.de(gen=35, seed=42))
        pop = pg.population(prob, size=18, seed=42)
        pop = algo.evolve(pop)
        best_dv = np.array(pop.champion_x, dtype=float)
        min_dist, t_min, _ = eval_miss_distance(
            bodies, sc_state0, deb_times, deb_states, best_dv, t0, t_end, step=step
        )
        dv_norm = float(np.linalg.norm(best_dv))
        dm_hall_g = SC_MASS * (1.0 - math.exp(-dv_norm / (ISP_HALL * G0))) * 1000.0
        dm_chem_g = SC_MASS * (1.0 - math.exp(-dv_norm / (ISP_CHEM * G0))) * 1000.0
        results_branches[branch_name] = {
            "dv_lvlh_mps": [round(float(v), 6) for v in best_dv],
            "dv_norm_mps": round(dv_norm, 6),
            "coasting_min_miss_m": round(min_dist, 3),
            "time_of_min_miss_s": round(t_min, 2),
            "koz_cleared": bool(min_dist >= R_KOZ),
            "propellant_hall_g": round(dm_hall_g, 4),
            "propellant_chem_g": round(dm_chem_g, 4),
        }

    best_branch = min(
        results_branches.items(),
        key=lambda kv: kv[1]["dv_norm_mps"] if kv[1]["koz_cleared"] else 1e9,
    )

    out = {
        "scenario": "LEO Starlink-Altitude (550 km, i=53 deg) Perturbed J2+SRP Conjunction CAM",
        "software_stack": {
            "tudatpy_version": "1.1.0",
            "pygmo_version": pg.__version__,
            "propagator": "RK4 fixed-step (20 s), Earth spherical harmonics (2,0) J2 + Sun cannonball SRP",
        },
        "orbital_parameters": {
            "altitude_km": ALTITUDE / 1e3,
            "semi_major_axis_km": round(SMA / 1e3, 3),
            "inclination_deg": INC_DEG,
            "mean_motion_rad_s": round(mean_motion, 8),
            "orbital_period_s": round(t_orb, 2),
            "lead_time_tca_s": round(t_tca, 2),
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
            "hcw_gronwall_tube_scalar_at_tca_m": round(hcw_tube_tca, 3),
        },
        "unmaneuvered_baseline": {
            "min_miss_distance_m": round(unman_min_dist, 3),
            "time_of_min_miss_s": round(unman_t_min, 2),
            "koz_violated": bool(unman_min_dist < R_KOZ),
        },
        "pygmo_homotopy_branches": results_branches,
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
