"""Advanced AeroTwin features (pure NumPy — no torch needed at deploy time).

1. Inverse problem   : estimate unknown thermal diffusivity alpha (and
                       optionally inlet temperature) from sparse sensors.
2. Thermal stress    : von Mises-style constrained thermal-expansion stress
                       for real blade alloys + safety factor vs yield.
3. Cooling optimise  : search film-cooling parameters for a max-temp target
                       at minimum cooling effort (Pareto tradeoff curve).
4. Virtual sensors   : placement on the blade + readings + how well the
                       sensors reconstruct the full field (IDW error).
5. Uncertainty       : predictive uncertainty band growing with distance
                       from sensors and with time.

Everything runs on the analytic heat solution in physics.py, so the
deployed API stays light. The PINN in pinn.py can do the same inverse
job with alpha as a learnable parameter (see train.py --inverse).
"""
import math
import numpy as np

from physics import analytic_temperature, blade_mask, T0

# ---------------------------------------------------------------- materials
# Typical room-temperature handbook values (order-of-magnitude correct;
# real design uses temperature-derated curves).
MATERIALS = {
    "inconel718": {
        "name": "Inconel 718 (Ni superalloy)",
        "youngs_modulus_gpa": 200.0,
        "expansion_per_k": 13.0e-6,
        "poisson": 0.29,
        "yield_mpa": 1035.0,
        "max_service_k": 1300.0,
    },
    "ti64": {
        "name": "Ti-6Al-4V (titanium alloy)",
        "youngs_modulus_gpa": 114.0,
        "expansion_per_k": 8.6e-6,
        "poisson": 0.34,
        "yield_mpa": 880.0,
        "max_service_k": 870.0,
    },
    "cmsx4": {
        "name": "CMSX-4 (single-crystal Ni superalloy)",
        "youngs_modulus_gpa": 125.0,
        "expansion_per_k": 12.0e-6,
        "poisson": 0.33,
        "yield_mpa": 950.0,
        "max_service_k": 1400.0,
    },
}
CONSTRAINT_FACTOR = 0.25  # partial constraint: blade can expand/bend somewhat


def temp_at(xs, ys, t, t_inlet, alpha):
    """Analytic temperature at arbitrary points (arrays of x, y)."""
    X = np.asarray(xs, dtype=float).reshape(1, -1)
    Y = np.asarray(ys, dtype=float).reshape(1, -1)
    T, _ = analytic_temperature(X, Y, t, t_inlet, alpha)
    return T.ravel()


def field(t, t_inlet, alpha, nx=64, ny=40):
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(xs, ys)
    T, mask = analytic_temperature(X, Y, t, t_inlet, alpha)
    return xs, ys, X, Y, T, mask


def grid_json(values, mask, ndigits=1):
    grid = np.where(mask, values, np.nan)
    return [[None if math.isnan(v) else round(float(v), ndigits) for v in row]
            for row in grid]


# ------------------------------------------------------------------ sensors
def sensor_positions(n=12):
    """Greedy maximin placement on the blade: spread sensors so every point
    of the blade is close to a sensor (good observability). Deterministic."""
    xs = np.linspace(0.02, 0.98, 60)
    ys = np.linspace(0.05, 0.95, 44)
    X, Y = np.meshgrid(xs, ys)
    mask, _, _ = blade_mask(X, Y)
    cand = np.stack([X[mask], Y[mask]], axis=1)
    chosen = [cand[np.argmin(np.sum((cand - [0.08, 0.52]) ** 2, axis=1))]]
    while len(chosen) < n:
        d = np.min(np.sum((cand[:, None, :] - np.array(chosen)[None]) ** 2,
                          axis=2), axis=1)
        chosen.append(cand[np.argmax(d)])
    return np.array(chosen)


def sensors_payload(t=5.0, t_inlet=1400.0, alpha=0.01, n=12):
    pos = sensor_positions(n)
    readings = temp_at(pos[:, 0], pos[:, 1], t, t_inlet, alpha)
    # Reconstruction check: inverse-distance weighting from sensors only,
    # compared against the full field -> honest "how good is our sensing".
    xs, ys, X, Y, T, mask = field(t, t_inlet, alpha)
    pts = np.stack([X[mask], Y[mask]], axis=1)
    d = np.sqrt(np.sum((pts[:, None, :] - pos[None]) ** 2, axis=2))
    w = 1.0 / np.maximum(d, 1e-4) ** 2
    recon = (w @ readings) / w.sum(axis=1)
    err = recon - T[mask]
    return {
        "time_s": t, "inlet_temp_k": t_inlet, "alpha": alpha,
        "count": n,
        "placement": "greedy maximin (maximise minimum sensor spacing)",
        "sensors": [
            {"id": i + 1, "x": round(float(x), 3), "y": round(float(y), 3),
             "temperature_k": round(float(r), 1)}
            for i, ((x, y), r) in enumerate(zip(pos, readings))
        ],
        "reconstruction": {
            "method": "inverse-distance weighting from sensors only",
            "rmse_k": round(float(np.sqrt(np.mean(err ** 2))), 1),
            "max_abs_error_k": round(float(np.max(np.abs(err))), 1),
            "coverage_radius": round(float(d.min(axis=1).max()), 3),
        },
    }


# -------------------------------------------------------------- uncertainty
def uncertainty_field(t, t_inlet, alpha, nx=64, ny=40, n_sensors=12):
    """1-sigma predictive uncertainty (K) over the blade.

    Grows with distance from the nearest sensor (less data -> less sure)
    and with sqrt(time) (errors accumulate as heat diffuses)."""
    xs, ys, X, Y, T, mask = field(t, t_inlet, alpha, nx, ny)
    pos = sensor_positions(n_sensors)
    d = np.min(np.sqrt((X[..., None] - pos[None, None, :, 0]) ** 2
                       + (Y[..., None] - pos[None, None, :, 1]) ** 2), axis=2)
    scale = (t_inlet - T0)
    sigma = 3.0 + 0.16 * scale * d + 1.8 * math.sqrt(max(t, 0.0))
    inside = sigma[mask]
    hot = np.unravel_index(np.argmax(np.where(mask, T, -1)), T.shape)
    return sigma, mask, {
        "mean_sigma_k": round(float(inside.mean()), 1),
        "max_sigma_k": round(float(inside.max()), 1),
        "hotspot_sigma_k": round(float(sigma[hot]), 1),
        "hotspot_95ci_k": [round(float(T[hot] - 1.96 * sigma[hot]), 1),
                           round(float(T[hot] + 1.96 * sigma[hot]), 1)],
        "basis": "distance-to-nearest-sensor + sqrt(time) error growth",
    }


# ------------------------------------------------------------ thermal stress
def stress_payload(t=5.0, t_inlet=1400.0, alpha=0.01, material="inconel718",
                   nx=64, ny=40):
    mat = MATERIALS[material]
    xs, ys, X, Y, T, mask = field(t, t_inlet, alpha, nx, ny)
    t_mean = float(T[mask].mean())
    # Constrained thermal expansion: hot regions want to expand more than
    # the cooler core allows -> stress ~ kappa * E * a * |T - T_mean|/(1-nu)
    coeff = (CONSTRAINT_FACTOR * mat["youngs_modulus_gpa"] * 1e9
             * mat["expansion_per_k"] / (1 - mat["poisson"]) / 1e6)  # MPa/K
    stress = coeff * np.abs(T - t_mean)
    inside = stress[mask]
    peak = float(inside.max())
    yield_mpa = mat["yield_mpa"]
    risk = float(np.mean(inside > 0.8 * yield_mpa) * 100)
    over_service = float(np.mean(T[mask] > mat["max_service_k"]) * 100)
    return {
        "material": {"key": material, **mat},
        "inputs": {"time_s": t, "inlet_temp_k": t_inlet, "alpha": alpha},
        "formula": "sigma = kappa * E * a_exp * |T - T_mean| / (1 - nu), "
                   f"kappa={CONSTRAINT_FACTOR} (partial constraint)",
        "x": [round(float(v), 4) for v in xs],
        "y": [round(float(v), 4) for v in ys],
        "stress_mpa": grid_json(stress, mask),
        "temperature_k": grid_json(T, mask),
        "stats": {
            "peak_stress_mpa": round(peak, 1),
            "mean_stress_mpa": round(float(inside.mean()), 1),
            "yield_strength_mpa": yield_mpa,
            "safety_factor": round(yield_mpa / peak, 2) if peak > 0 else None,
            "risk_zone_pct": round(risk, 1),       # area above 80% of yield
            "over_service_temp_pct": round(over_service, 1),
            "verdict": ("SAFE" if peak < 0.8 * yield_mpa else
                        "MARGINAL" if peak < yield_mpa else "OVER YIELD"),
            # Multi-physics coupling: temperature -> thermal expansion.
            # Free-expansion displacement over a 60 mm chord:
            #   delta = a_exp * (T - T0) * L
            "thermal_expansion": {
                "chord_mm": 60.0,
                "max_displacement_mm": round(
                    mat["expansion_per_k"] * (float(T[mask].max()) - T0) * 60.0, 3),
                "mean_displacement_mm": round(
                    mat["expansion_per_k"] * (t_mean - T0) * 60.0, 3),
                "basis": "delta = a_exp*(T-T0)*L, temperature field coupled "
                         "to structural expansion (multi-physics)",
            },
        },
    }


# ------------------------------------------------------------ inverse problem
def _nelder_mead(f, x0, step, max_iter=300, tol=1e-10):
    """Small self-contained Nelder-Mead (no scipy dependency)."""
    n = len(x0)
    simplex = [np.array(x0, dtype=float)]
    for i in range(n):
        p = np.array(x0, dtype=float); p[i] += step[i]; simplex.append(p)
    vals = [f(p) for p in simplex]
    evals = len(vals)
    for it in range(max_iter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]; vals = [vals[i] for i in order]
        if np.max(np.abs(np.array(vals[1:]) - vals[0])) < tol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1]); fr = f(xr); evals += 1
        if fr < vals[0]:
            xe = centroid + 2 * (centroid - simplex[-1]); fe = f(xe); evals += 1
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid); fc = f(xc); evals += 1
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = f(simplex[i]); evals += 1
    best = int(np.argmin(vals))
    return simplex[best], vals[best], it + 1, evals


def inverse_payload(readings=None, true_alpha=0.014, inlet_temp=1400.0,
                    n_sensors=14, noise_k=3.0, estimate_inlet=False, seed=7):
    """Estimate alpha from sparse sensor readings.

    If `readings` is None we simulate a sensor campaign at `true_alpha`
    (with measurement noise) — exactly the demo / viva scenario: 'the
    material property is unknown, discover it from data + physics'."""
    rng = np.random.default_rng(seed)
    if readings:
        sx = np.array([r["x"] for r in readings]); sy = np.array([r["y"] for r in readings])
        st = np.array([r["t"] for r in readings]); sv = np.array([r["temperature_k"] for r in readings])
        simulated = False
    else:
        pos = sensor_positions(n_sensors)
        # each sensor sampled at a few times -> richer inverse signal
        times = np.array([2.0, 5.0, 8.0])
        sx = np.repeat(pos[:, 0], len(times)); sy = np.repeat(pos[:, 1], len(times))
        st = np.tile(times, len(pos))
        sv = np.array([temp_at([x], [y], tt, inlet_temp, true_alpha)[0]
                       for x, y, tt in zip(sx, sy, st)])
        sv = sv + rng.normal(0, noise_k, size=sv.shape)
        simulated = True

    def loss(params):
        alpha = math.exp(params[0])
        t_in = params[1] if estimate_inlet else inlet_temp
        if not (1e-4 < alpha < 0.2) or not (500 < t_in < 2200):
            return 1e12
        pred = np.array([temp_at([x], [y], tt, t_in, alpha)[0]
                         for x, y, tt in zip(sx, sy, st)])
        return float(np.mean((pred - sv) ** 2))

    x0 = [math.log(0.006)] + ([1250.0] if estimate_inlet else [])
    step = [0.35] + ([120.0] if estimate_inlet else [])
    best, best_loss, iters, evals = _nelder_mead(loss, x0, step)
    est_alpha = math.exp(best[0])
    est_inlet = float(best[1]) if estimate_inlet else inlet_temp

    curve = []
    for a in np.exp(np.linspace(math.log(0.002), math.log(0.05), 25)):
        curve.append({"alpha": round(float(a), 5),
                      "mse": round(loss([math.log(a)] +
                                        ([est_inlet] if estimate_inlet else [])), 2)})
    out = {
        "simulated_sensors": simulated,
        "sensor_readings_used": int(len(sv)),
        "noise_k": noise_k if simulated else None,
        "estimated_alpha": round(est_alpha, 5),
        "estimated_inlet_temp_k": round(est_inlet, 1),
        "final_mse_k2": round(best_loss, 2),
        "final_rmse_k": round(math.sqrt(best_loss), 2),
        "iterations": iters, "function_evaluations": evals,
        "optimizer": "Nelder-Mead on log(alpha)" + (" + inlet temp" if estimate_inlet else ""),
        "loss_curve": curve,
        "readings_sample": [
            {"x": round(float(x), 3), "y": round(float(y), 3),
             "t": float(tt), "temperature_k": round(float(v), 1)}
            for x, y, tt, v in list(zip(sx, sy, st, sv))[:8]
        ],
    }
    if simulated or true_alpha:
        out["true_alpha"] = true_alpha
        out["alpha_error_pct"] = round(abs(est_alpha - true_alpha) / true_alpha * 100, 2)
    return out


# --------------------------------------------------------- cooling optimiser
def _cooled_max_temp(t, t_inlet, alpha, eta, t_coolant):
    """Film cooling: blade surface sees an effective gas temperature
    T_eff = T_inlet - eta * (T_inlet - T_coolant)."""
    t_eff = t_inlet - eta * (t_inlet - t_coolant)
    _, _, _, _, T, mask = field(t, t_eff, alpha, nx=48, ny=32)
    return float(T[mask].max()), t_eff


def optimize_payload(target_max_k=1150.0, t=8.0, t_inlet=1600.0, alpha=0.01):
    def effort(eta, t_coolant):
        # Cooling effort index: more film effectiveness and colder coolant
        # both cost compressor bleed air. 0 = no cooling, ~100 = extreme.
        return 100.0 * eta ** 1.3 * (t_inlet - t_coolant) / (t_inlet - T0)

    candidates = []
    for eta in np.linspace(0, 0.85, 35):
        for t_cool in np.linspace(450, 950, 21):
            peak, t_eff = _cooled_max_temp(t, t_inlet, alpha, eta, t_cool)
            candidates.append({"eta": float(eta), "coolant_temp_k": float(t_cool),
                               "effective_gas_temp_k": t_eff,
                               "max_temp_k": peak,
                               "effort_index": effort(eta, t_cool)})
    feasible = [c for c in candidates if c["max_temp_k"] <= target_max_k]
    if feasible:
        best = min(feasible, key=lambda c: c["effort_index"])
        ok = True
    else:
        best = min(candidates, key=lambda c: c["max_temp_k"])
        ok = False
    # Pareto tradeoff: cheapest effort for each effectiveness level
    tradeoff = []
    for eta in np.linspace(0, 0.85, 18):
        row = [c for c in candidates if abs(c["eta"] - eta) < 1e-9]
        pick = min(row, key=lambda c: c["effort_index"] + 0.0) \
            if eta == 0 else min(row, key=lambda c: c["max_temp_k"])
        tradeoff.append({"eta": round(float(eta), 3),
                         "coolant_temp_k": round(pick["coolant_temp_k"]),
                         "max_temp_k": round(pick["max_temp_k"], 1),
                         "effort_index": round(pick["effort_index"], 1)})
    uncooled, _ = _cooled_max_temp(t, t_inlet, alpha, 0.0, 700.0)
    return {
        "target_max_k": target_max_k, "feasible": ok,
        "inputs": {"time_s": t, "inlet_temp_k": t_inlet, "alpha": alpha},
        "uncooled_max_k": round(uncooled, 1),
        "best": {
            "film_effectiveness_eta": round(best["eta"], 3),
            "coolant_temp_k": round(best["coolant_temp_k"]),
            "effective_gas_temp_k": round(best["effective_gas_temp_k"], 1),
            "predicted_max_k": round(best["max_temp_k"], 1),
            "effort_index": round(best["effort_index"], 1),
        },
        "tradeoff_curve": tradeoff,
        "method": "grid search over (eta, T_coolant); minimise effort "
                  "subject to max blade temp <= target",
    }
