// In-browser physics-consistent fallback simulation.
// Same model as backend/physics.py: semi-infinite-solid erfc solution of
// the 2D heat equation on an airfoil-shaped blade domain. Used only when
// the backend API is unreachable, and labelled as such in the UI.

const T0 = 300

// Abramowitz-Stegun approximation of erfc
function erfc(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x))
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t *
      Math.exp(-x * x)
  return x >= 0 ? 1 - y : 1 + y
}

export function bladeHalf(x) {
  const yc = 0.5 + 0.07 * Math.sin(Math.PI * x)
  const half = 0.21 * Math.pow(Math.sin(Math.PI * Math.min(Math.max(x, 0), 1)), 0.7) * (1 - 0.25 * x)
  return { yc, half }
}

export function simulate({ time, inletTemp, alpha, nx = 64, ny = 40 }) {
  const xs = Array.from({ length: nx }, (_, i) => i / (nx - 1))
  const ys = Array.from({ length: ny }, (_, j) => j / (ny - 1))
  const temperature = []
  let max = -Infinity, min = Infinity, sum = 0, count = 0
  for (let j = 0; j < ny; j++) {
    const row = []
    for (let i = 0; i < nx; i++) {
      const x = xs[i], y = ys[j]
      const { yc, half } = bladeHalf(x)
      if (Math.abs(y - yc) > half) { row.push(null); continue }
      let theta =
        time <= 1e-6
          ? Math.exp(-x / 0.01)
          : erfc(x / (2 * Math.sqrt(alpha * time)))
      const edge = half > 1e-9 ? Math.abs(y - yc) / half : 0
      theta *= (0.9 + 0.1 * edge * edge) * (1 - 0.04 * y)
      const T = T0 + (inletTemp - T0) * Math.min(Math.max(theta, 0), 1)
      row.push(Math.round(T * 10) / 10)
      max = Math.max(max, T); min = Math.min(min, T); sum += T; count++
    }
    temperature.push(row)
  }
  return {
    x: xs, y: ys, temperature,
    stats: {
      max_k: Math.round(max * 10) / 10,
      min_k: Math.round(min * 10) / 10,
      mean_k: Math.round((sum / count) * 10) / 10,
    },
    physics_residual: null,
    engine: 'browser-fallback',
  }
}

// Turbo-like colour scale: deep blue -> cyan -> green -> yellow -> red
const STOPS = [
  [0.0, [48, 18, 110]], [0.25, [70, 110, 220]], [0.45, [30, 200, 200]],
  [0.65, [90, 220, 90]], [0.82, [250, 220, 60]], [1.0, [230, 40, 20]],
]
export function tempColor(t) {
  t = Math.min(Math.max(t, 0), 1)
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t0, c0] = STOPS[i - 1], [t1, c1] = STOPS[i]
      const f = (t - t0) / (t1 - t0)
      return c0.map((c, k) => Math.round(c + (c1[k] - c) * f))
    }
  }
  return STOPS[STOPS.length - 1][1]
}

// ---------------- advanced features: browser fallbacks ----------------
// Mirror backend/advanced.py so every tab still works (labelled) when
// the API is unreachable. Same physics, same formulas.
export const MATERIALS = {
  inconel718: { name: 'Inconel 718 (Ni superalloy)', E: 200, aexp: 13.0e-6, nu: 0.29, yield_mpa: 1035, max_service_k: 1300 },
  ti64: { name: 'Ti-6Al-4V (titanium alloy)', E: 114, aexp: 8.6e-6, nu: 0.34, yield_mpa: 880, max_service_k: 870 },
  cmsx4: { name: 'CMSX-4 (single-crystal Ni superalloy)', E: 125, aexp: 12.0e-6, nu: 0.33, yield_mpa: 950, max_service_k: 1400 },
}

export function tempAt(x, y, time, inletTemp, alpha) {
  const { yc, half } = bladeHalf(x)
  let theta = time <= 1e-6 ? Math.exp(-x / 0.01) : erfc(x / (2 * Math.sqrt(alpha * time)))
  const edge = half > 1e-9 ? Math.abs(y - yc) / half : 0
  theta *= (0.9 + 0.1 * edge * edge) * (1 - 0.04 * y)
  return T0 + (inletTemp - T0) * Math.min(Math.max(theta, 0), 1)
}

export function sensorPositions(n = 12) {
  const cand = []
  for (let j = 0; j < 44; j++) for (let i = 0; i < 60; i++) {
    const x = 0.02 + (0.96 * i) / 59, y = 0.05 + (0.9 * j) / 43
    const { yc, half } = bladeHalf(x)
    if (Math.abs(y - yc) <= half) cand.push([x, y])
  }
  const chosen = [cand.reduce((a, b) =>
    (a[0] - 0.08) ** 2 + (a[1] - 0.52) ** 2 < (b[0] - 0.08) ** 2 + (b[1] - 0.52) ** 2 ? a : b)]
  while (chosen.length < n) {
    let best = null, bestD = -1
    for (const c of cand) {
      const d = Math.min(...chosen.map((s) => (c[0] - s[0]) ** 2 + (c[1] - s[1]) ** 2))
      if (d > bestD) { bestD = d; best = c }
    }
    chosen.push(best)
  }
  return chosen
}

export function simulateSensors({ time, inletTemp, alpha, n = 12 }) {
  const pos = sensorPositions(n)
  const sensors = pos.map(([x, y], i) => ({
    id: i + 1, x: +x.toFixed(3), y: +y.toFixed(3),
    temperature_k: Math.round(tempAt(x, y, time, inletTemp, alpha) * 10) / 10,
  }))
  // IDW reconstruction error vs full field
  const full = simulate({ time, inletTemp, alpha })
  let se = 0, cnt = 0, maxErr = 0
  full.temperature.forEach((row, j) => row.forEach((T, i) => {
    if (T === null) return
    const x = full.x[i], y = full.y[j]
    let num = 0, den = 0
    for (const s of sensors) {
      const d = Math.max(Math.hypot(x - s.x, y - s.y), 1e-4)
      const w = 1 / d ** 2; num += w * s.temperature_k; den += w
    }
    const e = num / den - T; se += e * e; cnt++; maxErr = Math.max(maxErr, Math.abs(e))
  }))
  return { sensors, count: n, reconstruction: {
    rmse_k: Math.round(Math.sqrt(se / cnt) * 10) / 10,
    max_abs_error_k: Math.round(maxErr * 10) / 10 } }
}

export function stressFromGrid(data, materialKey) {
  const m = MATERIALS[materialKey]
  const vals = data.temperature.flat().filter((v) => v !== null)
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length
  const coeff = (0.25 * m.E * 1e9 * m.aexp) / (1 - m.nu) / 1e6 // MPa/K
  const stress = data.temperature.map((row) =>
    row.map((T) => (T === null ? null : Math.round(coeff * Math.abs(T - mean) * 10) / 10)))
  const svals = stress.flat().filter((v) => v !== null)
  const peak = Math.max(...svals)
  return {
    x: data.x, y: data.y, stress_mpa: stress, temperature_k: data.temperature,
    material: { key: materialKey, name: m.name, yield_mpa: m.yield_mpa, max_service_k: m.max_service_k },
    stats: {
      peak_stress_mpa: Math.round(peak * 10) / 10,
      mean_stress_mpa: Math.round((svals.reduce((a, b) => a + b, 0) / svals.length) * 10) / 10,
      yield_strength_mpa: m.yield_mpa,
      safety_factor: Math.round((m.yield_mpa / peak) * 100) / 100,
      risk_zone_pct: Math.round((svals.filter((v) => v > 0.8 * m.yield_mpa).length / svals.length) * 1000) / 10,
      over_service_temp_pct: Math.round((vals.filter((v) => v > m.max_service_k).length / vals.length) * 1000) / 10,
      verdict: peak < 0.8 * m.yield_mpa ? 'SAFE' : peak < m.yield_mpa ? 'MARGINAL' : 'OVER YIELD',
    },
  }
}

export function inverseFallback({ trueAlpha = 0.014, inletTemp = 1400, noiseK = 3 }) {
  // deterministic pseudo-noise so the demo is reproducible
  let seed = 7
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5 }
  const pos = sensorPositions(14)
  const readings = []
  for (const [x, y] of pos) for (const t of [2, 5, 8])
    readings.push({ x, y, t, v: tempAt(x, y, t, inletTemp, trueAlpha) + rand() * 2 * noiseK })
  const loss = (alpha) => readings.reduce((s, r) =>
    s + (tempAt(r.x, r.y, r.t, inletTemp, alpha) - r.v) ** 2, 0) / readings.length
  // golden-section search on log(alpha)
  let a = Math.log(0.002), b = Math.log(0.05)
  const gr = (Math.sqrt(5) - 1) / 2
  let c = b - gr * (b - a), d = a + gr * (b - a), iters = 0
  while (b - a > 1e-6 && iters < 200) {
    if (loss(Math.exp(c)) < loss(Math.exp(d))) { b = d } else { a = c }
    c = b - gr * (b - a); d = a + gr * (b - a); iters++
  }
  const est = Math.exp((a + b) / 2)
  const curve = Array.from({ length: 25 }, (_, i) => {
    const alpha = Math.exp(Math.log(0.002) + (i / 24) * (Math.log(0.05) - Math.log(0.002)))
    return { alpha: +alpha.toFixed(5), mse: Math.round(loss(alpha) * 100) / 100 }
  })
  return {
    estimated_alpha: +est.toFixed(5), true_alpha: trueAlpha,
    alpha_error_pct: Math.round(Math.abs(est - trueAlpha) / trueAlpha * 10000) / 100,
    final_rmse_k: Math.round(Math.sqrt(loss(est)) * 100) / 100,
    iterations: iters, sensor_readings_used: readings.length, loss_curve: curve,
  }
}

export function optimizeFallback({ target = 1150, time = 8, inletTemp = 1600, alpha = 0.01 }) {
  const maxTemp = (eta, tCool) =>
    simulate({ time, inletTemp: inletTemp - eta * (inletTemp - tCool), alpha, nx: 48, ny: 32 }).stats.max_k
  const effort = (eta, tCool) => 100 * eta ** 1.3 * (inletTemp - tCool) / (inletTemp - T0)
  let best = null
  const tradeoff = []
  for (let i = 0; i <= 17; i++) {
    const eta = (0.85 * i) / 17
    let rowBest = null
    for (let tCool = 450; tCool <= 950; tCool += 25) {
      const peak = maxTemp(eta, tCool)
      const cand = { eta, coolant_temp_k: tCool, max_temp_k: peak, effort_index: effort(eta, tCool) }
      if (!rowBest || peak < rowBest.max_temp_k) rowBest = cand
      if (peak <= target && (!best || cand.effort_index < best.effort_index)) best = cand
    }
    tradeoff.push({ eta: +eta.toFixed(3), coolant_temp_k: rowBest.coolant_temp_k,
      max_temp_k: rowBest.max_temp_k, effort_index: Math.round(rowBest.effort_index * 10) / 10 })
  }
  const feasible = !!best
  if (!best) best = tradeoff.reduce((a, b) => (a.max_temp_k < b.max_temp_k ? a : b))
  return {
    feasible, target_max_k: target, uncooled_max_k: maxTemp(0, 700),
    best: { film_effectiveness_eta: +best.eta.toFixed(3), coolant_temp_k: best.coolant_temp_k,
      effective_gas_temp_k: Math.round((inletTemp - best.eta * (inletTemp - best.coolant_temp_k)) * 10) / 10,
      predicted_max_k: best.max_temp_k, effort_index: Math.round(best.effort_index * 10) / 10 },
    tradeoff_curve: tradeoff,
  }
}

// ---------------- v3 fallbacks: fatigue, sensitivity, bayesian, report --
const FATIGUE = {
  inconel718: { sigma_f: 1600, b: -0.08 }, ti64: { sigma_f: 1400, b: -0.09 },
  cmsx4: { sigma_f: 1500, b: -0.07 },
}
const cyclesToFailure = (sigmaA, material) => {
  const f = FATIGUE[material]
  return Math.min(Math.max(((sigmaA / f.sigma_f) ** (1 / f.b)) / 2, 1), 1e8)
}

export function fatigueFallback({ material = 'inconel718', inletTemp = 1600, alpha = 0.01, cyclesPerHour = 2 }) {
  const grid = simulate({ time: 8, inletTemp, alpha })
  const stress = stressFromGrid(grid, material)
  const amp = Math.round(0.85 * stress.stats.peak_stress_mpa * 10) / 10
  const spectrum = [
    { label: 'take-off peak', stress_amplitude_mpa: Math.round(amp * 1.15 * 10) / 10, cycles: 200 },
    { label: 'cruise cycle', stress_amplitude_mpa: amp, cycles: 2000 },
    { label: 'idle / ground', stress_amplitude_mpa: Math.round(amp * 0.45 * 10) / 10, cycles: 5000 },
  ].map((b) => {
    const nf = cyclesToFailure(b.stress_amplitude_mpa, material)
    return { ...b, cycles_to_failure: Math.round(nf),
             damage_pct: Math.round((b.cycles / nf) * 100000) / 1000 }
  })
  const damage = spectrum.reduce((s, b) => s + b.cycles / b.cycles_to_failure, 0)
  const totalCycles = spectrum.reduce((s, b) => s + b.cycles, 0)
  const rulHours = (totalCycles / cyclesPerHour) / damage
  return {
    stress_amplitude_mpa: amp,
    cycles_to_failure_at_amplitude: Math.round(cyclesToFailure(amp, material)),
    spectrum, spectrum_damage_pct: Math.round(damage * 10000) / 100,
    remaining_useful_life: { cycles: Math.round(rulHours * cyclesPerHour),
      hours: Math.round(rulHours * 10) / 10,
      years_at_3000h_per_year: Math.round((rulHours / 3000) * 100) / 100 },
    verdict: damage < 0.1 ? 'HEALTHY' : damage < 0.5 ? 'MONITOR' : 'PLAN REPLACEMENT',
  }
}

export function sensitivityFallback({ inletTemp = 1500, alpha = 0.01, material = 'inconel718' }) {
  const out = (tIn, a, eta, coolant, t) => {
    const tEff = tIn - eta * (tIn - coolant)
    const g = simulate({ time: t, inletTemp: tEff, alpha: a, nx: 48, ny: 32 })
    return { maxT: g.stats.max_k, sf: stressFromGrid(g, material).stats.safety_factor }
  }
  const base = { inletTemp, alpha, eta: 0.3, coolant: 650, t: 8 }
  const tests = [
    ['Inlet gas temperature', { inletTemp: inletTemp * 0.9 }, { inletTemp: inletTemp * 1.1 },
     `${Math.round(inletTemp * 0.9)} K`, `${Math.round(inletTemp * 1.1)} K`],
    ['Thermal diffusivity α', { alpha: alpha * 0.5 }, { alpha: alpha * 2 },
     (alpha * 0.5).toFixed(3), (alpha * 2).toFixed(3)],
    ['Film-cooling effectiveness η', { eta: 0.05 }, { eta: 0.55 }, '0.05', '0.55'],
    ['Coolant temperature', { coolant: 450 }, { coolant: 850 }, '450 K', '850 K'],
    ['Exposure time', { t: 5 }, { t: 10 }, '5 s', '10 s'],
  ]
  const rows = tests.map(([label, lo, hi, loLab, hiLab]) => {
    const loKw = { ...base, ...lo }, hiKw = { ...base, ...hi }
    const L = out(loKw.inletTemp, loKw.alpha, loKw.eta, loKw.coolant, loKw.t)
    const H = out(hiKw.inletTemp, hiKw.alpha, hiKw.eta, hiKw.coolant, hiKw.t)
    return { label, low_setting: loLab, high_setting: hiLab,
      max_temp_at_low_k: L.maxT, max_temp_at_high_k: H.maxT,
      max_temp_swing_k: Math.round(Math.abs(H.maxT - L.maxT) * 10) / 10,
      safety_factor_at_low: L.sf, safety_factor_at_high: H.sf }
  }).sort((a, b) => b.max_temp_swing_k - a.max_temp_swing_k)
  const total = rows.reduce((s, r) => s + r.max_temp_swing_k, 0) || 1
  rows.forEach((r) => { r.share_of_influence_pct = Math.round((r.max_temp_swing_k / total) * 1000) / 10 })
  const b = out(base.inletTemp, base.alpha, base.eta, base.coolant, base.t)
  return { baseline: { max_temp_k: b.maxT, safety_factor: b.sf },
           tornado: rows, most_influential: rows[0].label }
}

export function bayesianFallback({ trueAlpha = 0.014, inletTemp = 1400, noiseK = 3 }) {
  let seed = 7
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 }
  const gauss = () => (rand() + rand() + rand() - 1.5) * 2 * noiseK / 1.5
  const pos = sensorPositions(14)
  const readings = []
  for (const [x, y] of pos) for (const t of [2, 5, 8])
    readings.push({ x, y, t, v: tempAt(x, y, t, inletTemp, trueAlpha) + gauss() })
  const grid = Array.from({ length: 160 }, (_, i) =>
    Math.exp(Math.log(0.002) + (i / 159) * (Math.log(0.05) - Math.log(0.002))))
  const logPost = grid.map((a) => -readings.reduce((s, r) =>
    s + (tempAt(r.x, r.y, r.t, inletTemp, a) - r.v) ** 2, 0) / (2 * noiseK ** 2))
  const mx = Math.max(...logPost)
  let post = logPost.map((v) => Math.exp(v - mx))
  const dlog = Math.log(grid[1]) - Math.log(grid[0])
  const norm = post.reduce((s, v) => s + v, 0) * dlog
  post = post.map((v) => v / norm)
  const cdf = []
  post.reduce((s, v, i) => { cdf[i] = s + v * dlog; return cdf[i] }, 0)
  const q = (p) => grid[cdf.findIndex((c) => c >= p)] ?? grid[grid.length - 1]
  const map = grid[post.indexOf(Math.max(...post))]
  const ci = [q(0.025), q(0.975)]
  return { true_alpha: trueAlpha, map_alpha: +map.toFixed(5),
    posterior_mean_alpha: +(grid.reduce((s, a, i) => s + a * post[i] * dlog, 0)).toFixed(5),
    credible_interval_95: [+ci[0].toFixed(5), +ci[1].toFixed(5)],
    true_alpha_in_ci: ci[0] <= trueAlpha && trueAlpha <= ci[1],
    posterior_curve: grid.filter((_, i) => i % 3 === 0)
      .map((a, i) => ({ alpha: +a.toFixed(5), posterior: Math.round(post[i * 3] * 100) / 100 })) }
}

export function reportFallback({ inletTemp = 1600, alpha = 0.01, material = 'inconel718' }) {
  const grid = simulate({ time: 8, inletTemp, alpha })
  const stress = stressFromGrid(grid, material)
  const fat = fatigueFallback({ material, inletTemp, alpha })
  const md = [
    '# AeroTwin Engineering Report', '',
    `Operating point: t = 8 s, inlet gas ${inletTemp} K, α = ${alpha}, material ${MATERIALS[material].name}`,
    '(browser-generated fallback report — backend unreachable)', '',
    '## Thermal prediction', '',
    `- Max blade temperature: **${grid.stats.max_k} K**`,
    `- Mean blade temperature: ${grid.stats.mean_k} K`, '',
    '## Thermal stress & safety', '',
    `- Peak stress ${stress.stats.peak_stress_mpa} MPa, safety factor **${stress.stats.safety_factor}×** (${stress.stats.verdict})`, '',
    '## Fatigue & remaining useful life', '',
    `- Cycles to failure: ${fat.cycles_to_failure_at_amplitude.toLocaleString()}`,
    `- **RUL: ${fat.remaining_useful_life.hours.toLocaleString()} h** — verdict ${fat.verdict}`, '',
    '*Scope note: 2D heat-equation twin with engineering approximations — not a certified life assessment.*',
  ].join('\n')
  return { filename: 'aerotwin-engineering-report.md', markdown: md,
           summary: { verdict: stress.stats.verdict, safety_factor: stress.stats.safety_factor,
                      rul_hours: fat.remaining_useful_life.hours, max_temp_k: grid.stats.max_k } }
}
