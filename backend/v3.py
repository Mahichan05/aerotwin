"""AeroTwin v3 — maximum-advanced layer (pure NumPy, light deployment).

1. Live twin stream   : telemetry frames (WebSocket + REST snapshot) with
                        sensor noise, slow drift and anomaly injection.
2. Fatigue / RUL      : Basquin S-N + Coffin-Manson strain-life estimate,
                        Miner's-rule damage over a load spectrum,
                        remaining useful life in cycles / hours / years.
3. Anomaly detection  : physics-residual + z-score flagging on a sensor
                        time series, with likely-cause classification
                        (sensor drift vs hot spot vs cooling failure).
4. Sensitivity        : one-at-a-time global sensitivity (tornado data)
                        for max temperature and safety factor.
5. Bayesian inverse   : grid posterior over alpha -> MAP, posterior mean
                        and 95% credible interval (not just a point fit).
6. Engineering report : downloadable Markdown report assembled from the
                        twin's own predictions at the operating point.
7. Multi-physics      : thermal-expansion displacement estimate coupled
                        to the temperature field (also in /stress).

Everything runs on the analytic heat solution in physics.py, so the
deployed API stays light; torch remains optional for PINN training.
"""
import math
import time

import numpy as np

from physics import analytic_temperature, blade_mask, T0
from advanced import (MATERIALS, field, optimize_payload, sensor_positions,
                      stress_payload, temp_at)

# ------------------------------------------------------------ fatigue data
# Basquin: sigma_a = sigma_f' * (2Nf)^b   (elastic S-N)
# Coffin-Manson plastic term: eps_pa = eps_f' * (2Nf)^c
FATIGUE = {
    "inconel718": {"sigma_f_mpa": 1600.0, "b": -0.08, "eps_f": 0.35, "c": -0.60},
    "ti64":       {"sigma_f_mpa": 1400.0, "b": -0.09, "eps_f": 0.30, "c": -0.65},
    "cmsx4":      {"sigma_f_mpa": 1500.0, "b": -0.07, "eps_f": 0.25, "c": -0.55},
}
CHORD_MM = 60.0  # representative blade chord for displacement estimate


def cycles_to_failure(sigma_a_mpa, material="inconel718"):
    """Basquin inversion: Nf from stress amplitude (cycles)."""
    f = FATIGUE[material]
    sigma_a = max(float(sigma_a_mpa), 1.0)
    two_nf = (sigma_a / f["sigma_f_mpa"]) ** (1.0 / f["b"])
    return float(min(max(two_nf / 2.0, 1.0), 1e8))  # cap: endurance-limit extrapolation


def fatigue_payload(material="inconel718", stress_amplitude_mpa=None,
                    time_s=8.0, inlet_temp=1600.0, alpha=0.01,
                    cycles_per_hour=2.0, spectrum=None, flown_hours=0.0):
    mat = MATERIALS[material]
    if stress_amplitude_mpa is None:
        peak = stress_payload(time_s, inlet_temp, alpha, material)["stats"]["peak_stress_mpa"]
        # thermal cycle amplitude ~ 60% of peak (heat-up / cool-down swing)
        stress_amplitude_mpa = round(0.85 * peak, 1)
        derived = f"0.85 x peak thermal stress ({peak} MPa) — heat-up/cool-down swing"
    else:
        derived = "user-supplied stress amplitude"
    nf = cycles_to_failure(stress_amplitude_mpa, material)
    # Coffin-Manson strain amplitude at Nf (elastic + plastic parts)
    f = FATIGUE[material]
    eps_e = (f["sigma_f_mpa"] / (mat["youngs_modulus_gpa"] * 1000.0)) * (2 * nf) ** f["b"]
    eps_p = f["eps_f"] * (2 * nf) ** f["c"]
    if not spectrum:
        # default mission spectrum: mostly cruise, some take-off peaks
        s = stress_amplitude_mpa
        spectrum = [
            {"label": "take-off peak", "stress_amplitude_mpa": round(s * 1.15, 1), "cycles": 200},
            {"label": "cruise cycle", "stress_amplitude_mpa": round(s, 1), "cycles": 2000},
            {"label": "idle / ground", "stress_amplitude_mpa": round(s * 0.45, 1), "cycles": 5000},
        ]
    blocks, damage = [], 0.0
    for blk in spectrum:
        blk_nf = cycles_to_failure(blk["stress_amplitude_mpa"], material)
        d = blk["cycles"] / blk_nf
        damage += d
        blocks.append({**blk, "cycles_to_failure": round(blk_nf),
                       "damage_fraction": round(d, 6),
                       "damage_pct": round(d * 100, 3)})
    total_cycles = sum(b["cycles"] for b in blocks)
    # damage rate per operating hour, assuming spectrum repeats proportionally
    spectrum_hours = total_cycles / max(cycles_per_hour, 1e-9)
    damage_per_hour = damage / spectrum_hours if spectrum_hours else 0.0
    damage_so_far = min(damage_per_hour * flown_hours, 0.999)
    rul_hours = (1.0 - damage_so_far) / damage_per_hour if damage_per_hour > 0 else float("inf")
    rul_cycles = rul_hours * cycles_per_hour
    verdict = ("HEALTHY" if damage < 0.1 else "MONITOR" if damage < 0.5
               else "PLAN REPLACEMENT" if damage < 1.0 else "LIFE EXPIRED")
    return {
        "material": {"key": material, "name": mat["name"], **FATIGUE[material]},
        "stress_amplitude_mpa": stress_amplitude_mpa,
        "stress_amplitude_basis": derived,
        "model": "Basquin sigma_a = sigma_f'*(2Nf)^b + Coffin-Manson plastic term; "
                 "Miner's rule D = sum(n_i/Nf_i), failure at D = 1",
        "cycles_to_failure_at_amplitude": round(nf),
        "strain_amplitude": {"elastic": round(float(eps_e), 6),
                             "plastic": round(float(eps_p), 6),
                             "total": round(float(eps_e + eps_p), 6)},
        "spectrum": blocks,
        "spectrum_damage": round(damage, 6),
        "spectrum_damage_pct": round(damage * 100, 2),
        "cycles_per_hour": cycles_per_hour,
        "flown_hours": flown_hours,
        "damage_so_far_pct": round(damage_so_far * 100, 2),
        "remaining_useful_life": {
            "cycles": round(rul_cycles),
            "hours": round(rul_hours, 1),
            "years_at_3000h_per_year": round(rul_hours / 3000.0, 2),
        },
        "verdict": verdict,
    }


# --------------------------------------------------------- anomaly detection
FAULTS = ("none", "drift", "hot_spot", "cooling_failure")


def simulate_series(fault="hot_spot", inlet_temp=1400.0, alpha=0.01,
                    n=60, noise_k=2.5, magnitude_k=90.0, seed=11):
    """Sensor at x=0.15 (leading-edge region) over a 0-10 s heat-up,
    sampled n times, with an optional injected fault from step 35."""
    rng = np.random.default_rng(seed)
    ts = np.linspace(0.2, 10.0, n)
    expected = np.array([temp_at([0.15], [0.52], t, inlet_temp, alpha)[0] for t in ts])
    observed = expected + rng.normal(0, noise_k, n)
    onset = 35
    if fault == "drift":
        observed[onset:] += np.linspace(0, magnitude_k, n - onset)  # slow ramp
    elif fault == "hot_spot":
        observed[onset:] += magnitude_k                              # sudden step
    elif fault == "cooling_failure":
        observed[onset:] += magnitude_k * (1 - np.exp(-np.arange(n - onset) / 6.0))
    return ts, expected, observed, onset


def anomaly_payload(observed=None, expected=None, fault="hot_spot",
                    inlet_temp=1400.0, alpha=0.01, magnitude_k=90.0,
                    z_threshold=3.0):
    if observed is None:
        ts, exp, obs, onset = simulate_series(fault, inlet_temp, alpha,
                                              magnitude_k=magnitude_k)
        simulated = True
    else:
        obs = np.asarray(observed, dtype=float)
        n = len(obs)
        ts = np.linspace(0.2, 10.0, n)
        exp = (np.asarray(expected, dtype=float) if expected is not None
               else np.array([temp_at([0.15], [0.52], t, inlet_temp, alpha)[0]
                              for t in ts]))
        onset, simulated = None, False
    residual = obs - exp
    # robust scale from the first half (assumed healthy baseline)
    base = residual[:max(len(residual) // 2, 5)]
    mu, sd = float(np.mean(base)), float(np.std(base) + 1e-9)
    z = (residual - mu) / sd
    flagged = np.abs(z) > z_threshold
    # classification from residual pattern after first flag
    cause, confidence = "none", 0.0
    if flagged.any():
        first = int(np.argmax(flagged))
        tail = residual[first:]
        slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) > 2 else 0.0
        prev = residual[max(first - 5, 0):first]
        step = float(residual[first] - (np.mean(prev) if len(prev) else 0.0))
        level = float(np.mean(tail))
        if step > 0.55 * max(level, 1) and abs(slope) < 0.08 * max(level, 1):
            cause, confidence = "hot_spot", 0.86
        elif slope > 0.25 and step < 0.35 * max(level, 1):
            # exponential approach (cooling loss) vs linear ramp (drift):
            # cooling failure curvature is negative, drift is ~linear
            if len(tail) > 6:
                early = np.mean(np.diff(tail[:len(tail) // 2]))
                late = np.mean(np.diff(tail[len(tail) // 2:]))
                if late < 0.45 * early:
                    cause, confidence = "cooling_failure", 0.82
                else:
                    cause, confidence = "sensor_drift", 0.8
            else:
                cause, confidence = "sensor_drift", 0.7
        else:
            cause, confidence = "cooling_failure", 0.65
    max_z = float(np.max(np.abs(z))) if len(z) else 0.0
    severity = ("none" if not flagged.any() else
                "critical" if max_z > 12 else "major" if max_z > 6 else "minor")
    return {
        "simulated": simulated,
        "injected_fault": fault if simulated else None,
        "fault_onset_step": onset,
        "method": "physics-residual (observed - twin prediction) + robust z-score "
                  f"vs healthy baseline, flag |z| > {z_threshold}",
        "points": [
            {"step": i, "time_s": round(float(ts[i]), 2),
             "observed_k": round(float(obs[i]), 1),
             "expected_k": round(float(exp[i]), 1),
             "residual_k": round(float(residual[i]), 1),
             "z_score": round(float(z[i]), 2),
             "anomaly": bool(flagged[i])}
            for i in range(len(obs))
        ],
        "anomalies_flagged": int(flagged.sum()),
        "first_flag_step": int(np.argmax(flagged)) if flagged.any() else None,
        "max_abs_z": round(max_z, 2),
        "severity": severity,
        "likely_cause": cause,
        "cause_confidence": confidence,
        "recommended_action": {
            "none": "No action — twin and sensors agree.",
            "hot_spot": "Inspect leading edge / coating; reduce inlet temperature.",
            "sensor_drift": "Recalibrate or replace the sensor; blade likely healthy.",
            "cooling_failure": "Check film-cooling holes / coolant supply immediately.",
        }[cause],
    }


# ------------------------------------------------------------- sensitivity
def _outputs(time_s, inlet_temp, alpha, eta, coolant_k, material):
    t_eff = inlet_temp - eta * (inlet_temp - coolant_k)
    _, _, _, _, T, mask = field(time_s, t_eff, alpha, nx=48, ny=32)
    peak_t = float(T[mask].max())
    sf = stress_payload(time_s, t_eff, alpha, material, nx=48, ny=32)["stats"]["safety_factor"]
    return peak_t, sf


def sensitivity_payload(time_s=8.0, inlet_temp=1500.0, alpha=0.01,
                        eta=0.3, coolant_k=650.0, material="inconel718"):
    base_t, base_sf = _outputs(time_s, inlet_temp, alpha, eta, coolant_k, material)
    # (name, label, low kwargs, high kwargs, low label, high label)
    tests = [
        ("inlet_temp", "Inlet gas temperature",
         dict(inlet_temp=inlet_temp * 0.9), dict(inlet_temp=inlet_temp * 1.1),
         f"{inlet_temp*0.9:.0f} K", f"{inlet_temp*1.1:.0f} K"),
        ("alpha", "Thermal diffusivity α",
         dict(alpha=alpha * 0.5), dict(alpha=alpha * 2.0),
         f"{alpha*0.5:.3f}", f"{alpha*2:.3f}"),
        ("eta", "Film-cooling effectiveness η",
         dict(eta=max(eta - 0.25, 0.0)), dict(eta=min(eta + 0.25, 0.85)),
         f"{max(eta-0.25,0):.2f}", f"{min(eta+0.25,0.85):.2f}"),
        ("coolant_k", "Coolant temperature",
         dict(coolant_k=coolant_k - 200), dict(coolant_k=coolant_k + 200),
         f"{coolant_k-200:.0f} K", f"{coolant_k+200:.0f} K"),
        ("time_s", "Exposure time",
         dict(time_s=max(time_s - 3, 0.5)), dict(time_s=min(time_s + 2, 10)),
         f"{max(time_s-3,0.5):.0f} s", f"{min(time_s+2,10):.0f} s"),
    ]
    rows = []
    for key, label, lo_kw, hi_kw, lo_lab, hi_lab in tests:
        base_kw = dict(time_s=time_s, inlet_temp=inlet_temp, alpha=alpha,
                       eta=eta, coolant_k=coolant_k, material=material)
        lo_t, lo_sf = _outputs(**{**base_kw, **lo_kw})
        hi_t, hi_sf = _outputs(**{**base_kw, **hi_kw})
        rows.append({
            "parameter": key, "label": label,
            "low_setting": lo_lab, "high_setting": hi_lab,
            "max_temp_at_low_k": round(lo_t, 1), "max_temp_at_high_k": round(hi_t, 1),
            "max_temp_swing_k": round(abs(hi_t - lo_t), 1),
            "safety_factor_at_low": lo_sf, "safety_factor_at_high": hi_sf,
            "safety_factor_swing": round(abs((hi_sf or 0) - (lo_sf or 0)), 2),
        })
    rows.sort(key=lambda r: r["max_temp_swing_k"], reverse=True)
    total = sum(r["max_temp_swing_k"] for r in rows) or 1.0
    for r in rows:
        r["share_of_influence_pct"] = round(r["max_temp_swing_k"] / total * 100, 1)
    return {
        "method": "one-at-a-time (OAT) global sensitivity around the operating point",
        "operating_point": {"time_s": time_s, "inlet_temp_k": inlet_temp,
                            "alpha": alpha, "eta": eta, "coolant_k": coolant_k,
                            "material": material},
        "baseline": {"max_temp_k": round(base_t, 1), "safety_factor": base_sf},
        "tornado": rows,
        "most_influential": rows[0]["label"] if rows else None,
    }


# -------------------------------------------------------- Bayesian inverse
def bayesian_payload(true_alpha=0.014, inlet_temp=1400.0, n_sensors=14,
                     noise_k=3.0, seed=7):
    """Grid posterior p(alpha | sensor data) ∝ likelihood x prior.

    Prior: log-uniform on alpha in [0.002, 0.05] (scale parameter).
    Likelihood: Gaussian sensor noise with sigma = noise_k."""
    rng = np.random.default_rng(seed)
    pos = sensor_positions(n_sensors)
    times = np.array([2.0, 5.0, 8.0])
    sx = np.repeat(pos[:, 0], len(times)); sy = np.repeat(pos[:, 1], len(times))
    st = np.tile(times, len(pos))
    sv = np.array([temp_at([x], [y], t, inlet_temp, true_alpha)[0]
                   for x, y, t in zip(sx, sy, st)])
    sv = sv + rng.normal(0, noise_k, size=sv.shape)
    grid = np.exp(np.linspace(math.log(0.002), math.log(0.05), 240))
    log_post = []
    for a in grid:
        pred = np.array([temp_at([x], [y], t, inlet_temp, a)[0]
                         for x, y, t in zip(sx, sy, st)])
        sse = float(np.sum((pred - sv) ** 2))
        log_post.append(-sse / (2 * noise_k ** 2))  # + log prior (const in log a)
    log_post = np.array(log_post)
    post = np.exp(log_post - log_post.max())
    # density in log-alpha space -> normalise with trapezoid on log grid
    log_grid = np.log(grid)
    post /= np.trapezoid(post, log_grid)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (post[1:] + post[:-1]) * np.diff(log_grid))])
    cdf /= cdf[-1]
    def quantile(q):
        return float(np.exp(np.interp(q, cdf, log_grid)))
    mean = float(np.trapezoid(grid * post, log_grid))
    map_alpha = float(grid[int(np.argmax(post))])
    ci = [quantile(0.025), quantile(0.975)]
    curve = [{"alpha": round(float(a), 5), "posterior": round(float(p), 2)}
             for a, p in zip(grid[::4], post[::4])]
    return {
        "true_alpha": true_alpha,
        "sensor_readings_used": int(len(sv)),
        "noise_sigma_k": noise_k,
        "prior": "log-uniform on alpha in [0.002, 0.05]",
        "likelihood": "Gaussian sensor noise, sigma = noise_k",
        "map_alpha": round(map_alpha, 5),
        "posterior_mean_alpha": round(mean, 5),
        "posterior_median_alpha": round(quantile(0.5), 5),
        "credible_interval_95": [round(ci[0], 5), round(ci[1], 5)],
        "true_alpha_in_ci": bool(ci[0] <= true_alpha <= ci[1]),
        "posterior_curve": curve,
        "interpretation": "95% probability the true alpha lies in the credible "
                          "interval, given the sensor data and physics model.",
    }


# ------------------------------------------------------------- live stream
class TwinStream:
    """Stateful live-twin simulator: advancing time, sensor noise + drift,
    occasional anomaly injection. One instance per WebSocket client."""

    def __init__(self, inlet_temp=1400.0, alpha=0.01, n_sensors=12, seed=None):
        self.inlet_temp = inlet_temp
        self.alpha = alpha
        self.pos = sensor_positions(n_sensors)
        self.rng = np.random.default_rng(seed)
        self.seq = 0
        self.t = 0.0
        self.drift = np.zeros(n_sensors)
        self.anomaly_until = -1
        self.anomaly_sensor = None
        self.anomaly_kind = None
        self.started = time.time()

    def inject_anomaly(self, kind="hot_spot"):
        self.anomaly_sensor = int(self.rng.integers(0, len(self.pos)))
        self.anomaly_kind = kind
        self.anomaly_until = self.seq + 24  # ~12 s at 2 Hz

    def frame(self):
        self.seq += 1
        self.t = min(self.t + 0.25, 10.0)
        if self.t >= 10.0:
            self.t = 0.0  # loop the heat-up cycle for the demo
            self.drift[:] = 0
        base = temp_at(self.pos[:, 0], self.pos[:, 1], self.t,
                       self.inlet_temp, self.alpha)
        self.drift += self.rng.normal(0, 0.15, len(self.pos))  # slow random walk
        readings = base + self.drift + self.rng.normal(0, 2.5, len(self.pos))
        alert = None
        if self.seq <= self.anomaly_until and self.anomaly_sensor is not None:
            ramp = min(1.0, (24 - (self.anomaly_until - self.seq)) / 6.0)
            readings[self.anomaly_sensor] += 95.0 * ramp
            alert = {
                "sensor_id": self.anomaly_sensor + 1,
                "kind": self.anomaly_kind,
                "severity": "critical" if ramp > 0.7 else "major",
                "message": f"Sensor {self.anomaly_sensor + 1} residual "
                           f"+{95.0 * ramp:.0f} K vs twin prediction — "
                           f"likely {self.anomaly_kind.replace('_', ' ')}",
            }
        elif self.seq % 40 == 0:
            self.inject_anomaly("hot_spot")  # periodic surprise for the demo
        residual = readings - base
        return {
            "type": "telemetry",
            "seq": self.seq,
            "timestamp": round(time.time(), 3),
            "elapsed_s": round(time.time() - self.started, 1),
            "time_s": round(self.t, 2),
            "inlet_temp_k": self.inlet_temp,
            "alpha": self.alpha,
            "sensors": [
                {"id": i + 1, "x": round(float(x), 3), "y": round(float(y), 3),
                 "temperature_k": round(float(readings[i]), 1),
                 "predicted_k": round(float(base[i]), 1),
                 "residual_k": round(float(residual[i]), 1)}
                for i, (x, y) in enumerate(self.pos)
            ],
            "stats": {
                "max_sensor_k": round(float(readings.max()), 1),
                "mean_sensor_k": round(float(readings.mean()), 1),
                "max_abs_residual_k": round(float(np.abs(residual).max()), 1),
            },
            "alert": alert,
        }


def snapshot_payload(inlet_temp=1400.0, alpha=0.01):
    stream = TwinStream(inlet_temp, alpha, seed=3)
    stream.t = 5.0
    frame = stream.frame()
    frame["type"] = "snapshot"
    frame["note"] = "REST fallback — connect to /ws/stream for live 2 Hz telemetry"
    return frame


# -------------------------------------------------------- engineering report
def report_payload(time_s=8.0, inlet_temp=1600.0, alpha=0.01,
                   material="inconel718", target_max_k=1150.0,
                   cycles_per_hour=2.0):
    stress = stress_payload(time_s, inlet_temp, alpha, material)
    st = stress["stats"]
    fat = fatigue_payload(material, None, time_s, inlet_temp, alpha, cycles_per_hour)
    opt = optimize_payload(target_max_k, time_s, inlet_temp, alpha)
    sens = sensitivity_payload(time_s, inlet_temp, alpha, material=material)
    temps = [v for row in stress["temperature_k"] for v in row if v is not None]
    disp = st.get("thermal_expansion", {})
    lines = [
        "# AeroTwin Engineering Report",
        "",
        f"Generated by AeroTwin v3 digital twin · operating point: "
        f"t = {time_s} s, inlet gas {inlet_temp:.0f} K, α = {alpha}, "
        f"material {stress['material']['name']}",
        "",
        "## 1. Thermal prediction (PINN / analytic engine)",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Max blade temperature | {max(temps):.1f} K |",
        f"| Mean blade temperature | {sum(temps)/len(temps):.1f} K |",
        f"| Min blade temperature | {min(temps):.1f} K |",
        f"| Max thermal-expansion displacement | {disp.get('max_displacement_mm', '—')} mm |",
        "",
        "## 2. Thermal stress & safety",
        "",
        f"- Peak stress **{st['peak_stress_mpa']} MPa** vs yield "
        f"{st['yield_strength_mpa']} MPa → safety factor **{st['safety_factor']}×** "
        f"({st['verdict']})",
        f"- Risk zone (>80% yield): {st['risk_zone_pct']}% of blade area",
        f"- Area above service temperature: {st['over_service_temp_pct']}%",
        "",
        "## 3. Fatigue & remaining useful life",
        "",
        f"- Stress amplitude basis: {fat['stress_amplitude_basis']} "
        f"→ {fat['stress_amplitude_mpa']} MPa",
        f"- Cycles to failure at amplitude: {fat['cycles_to_failure_at_amplitude']:,}",
        f"- Mission-spectrum damage (Miner): {fat['spectrum_damage_pct']}%",
        f"- **RUL: {fat['remaining_useful_life']['hours']:,} h "
        f"({fat['remaining_useful_life']['cycles']:,} cycles, "
        f"~{fat['remaining_useful_life']['years_at_3000h_per_year']} years)** "
        f"— verdict {fat['verdict']}",
        "",
        "## 4. Cooling optimisation recommendation",
        "",
        f"- Uncooled max: {opt['uncooled_max_k']} K → target {target_max_k:.0f} K "
        f"{'met' if opt['feasible'] else 'NOT reachable'}",
        f"- Recommended film effectiveness η = {opt['best']['film_effectiveness_eta']}, "
        f"coolant {opt['best']['coolant_temp_k']} K, predicted max "
        f"{opt['best']['predicted_max_k']} K, effort index {opt['best']['effort_index']}",
        "",
        "## 5. Sensitivity (what matters most)",
        "",
        f"Most influential parameter: **{sens['most_influential']}** "
        f"({sens['tornado'][0]['share_of_influence_pct']}% of total swing).",
        "",
        "| Parameter | Max-temp swing (K) | Share |",
        "|---|---|---|",
    ]
    for r in sens["tornado"]:
        lines.append(f"| {r['label']} | {r['max_temp_swing_k']} | {r['share_of_influence_pct']}% |")
    lines += [
        "",
        "## 6. Conclusion",
        "",
        f"At this operating point the blade is **{st['verdict']}** with safety "
        f"factor {st['safety_factor']}× and an estimated remaining life of "
        f"{fat['remaining_useful_life']['hours']:,} operating hours. "
        f"{'Adopt the recommended cooling setting to hold the target temperature.' if opt['feasible'] else 'Cooling alone cannot meet the target — reduce inlet temperature or change alloy.'}",
        "",
        "*Scope note: 2D heat-equation PINN/analytic twin with engineering "
        "approximations for stress, fatigue and cooling — a stepping stone to "
        "full 3D conjugate CFD/FEA, not a certified life assessment.*",
    ]
    md = "\n".join(lines)
    return {"filename": "aerotwin-engineering-report.md", "format": "markdown",
            "markdown": md,
            "summary": {"verdict": st["verdict"], "safety_factor": st["safety_factor"],
                        "rul_hours": fat["remaining_useful_life"]["hours"],
                        "max_temp_k": round(max(temps), 1)}}
