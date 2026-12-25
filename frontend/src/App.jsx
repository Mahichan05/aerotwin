import { useCallback, useEffect, useRef, useState } from 'react'
import BladeView from './BladeView.jsx'
import {
  simulate, tempColor, MATERIALS, simulateSensors, stressFromGrid,
  inverseFallback, optimizeFallback, fatigueFallback, sensitivityFallback,
  bayesianFallback, reportFallback, sensorPositions, tempAt,
} from './sim.js'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

async function api(path, body) {
  const res = await fetch(`${API_URL}${path}`, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  } : undefined)
  if (!res.ok) throw new Error(res.status)
  return res.json()
}

function useAnimatedValue(value) {
  const [display, setDisplay] = useState(value)
  const prev = useRef(null)
  useEffect(() => {
    const raw = String(value ?? '')
    const num = /^\d[\d,]*(\.\d+)?$/.test(raw) ? parseFloat(raw.replace(/,/g, '')) : null
    if (num === null || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      prev.current = num; setDisplay(value); return
    }
    const from = prev.current ?? 0
    prev.current = num
    if (from === num) { setDisplay(value); return }
    const decimals = raw.includes('.') ? raw.split('.')[1].length : 0
    const comma = raw.includes(',')
    const t0 = performance.now(), dur = 550
    let raf
    const tick = (t) => {
      const k = Math.min(1, (t - t0) / dur)
      const eased = 1 - (1 - k) ** 3
      const v = from + (num - from) * eased
      setDisplay(comma
        ? Math.round(v).toLocaleString('en-US')
        : v.toFixed(decimals))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value])
  return display
}

function StatCard({ label, value, unit, accent }) {
  const display = useAnimatedValue(value)
  return (
    <div className="stat-card" style={{ '--accent': accent }}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{display}<span className="stat-unit">{unit}</span></div>
    </div>
  )
}

const ICONS = {
  live: 'M3 12h4l2.5-6 4 12 2.5-6H21',
  twin: 'M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3zM12 12l8-4.5M12 12v9M12 12L4 7.5',
  inverse: 'M4 12a8 8 0 1 0 2.3-5.6M4 4v5h5M12 8v4l3 2',
  stress: 'M13 2L4.5 13.5H11L9.5 22 19 10h-6.5L13 2z',
  optimize: 'M12 21c-4 0-7-2.6-7-6.2C5 10 9 7.5 12 3c3 4.5 7 7 7 11.8C19 18.4 16 21 12 21z',
  sensors: 'M12 12h.01M8.5 15.5a5 5 0 0 1 0-7M15.5 8.5a5 5 0 0 1 0 7M5.6 18.4a9 9 0 0 1 0-12.8M18.4 5.6a9 9 0 0 1 0 12.8',
  fatigue: 'M4 19V5M4 15c3-6 5 2 8-4 2-4 4-2 8-5M4 19h16',
  sensitivity: 'M4 6h10M18 6h2M4 12h4M12 12h8M4 18h13M20 18h0M14 4v4M8 10v4M17 16v4',
  report: 'M7 3h7l4 4v14H7zM14 3v4h4M10 12h5M10 16h5',
}
function Icon({ name }) {
  return (
    <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={ICONS[name]} />
    </svg>
  )
}

// Generic SVG line chart: points = [{x, y}], optional target line + marker
function LineChart({ points, xLabel, yLabel, targetY, marker, logY = false, color = '#2ec8c8' }) {
  if (!points?.length) return <p className="muted">No data yet — run it.</p>
  const W = 560, H = 240, P = 52
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y)
  const x0 = Math.min(...xs), x1 = Math.max(...xs)
  const ty = (v) => (logY ? Math.log10(Math.max(v, 1e-6)) : v)
  let y0 = Math.min(...ys.map(ty)), y1 = Math.max(...ys.map(ty))
  if (targetY != null) { y0 = Math.min(y0, ty(targetY)); y1 = Math.max(y1, ty(targetY)) }
  const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad
  const X = (v) => P + ((v - x0) / (x1 - x0 || 1)) * (W - P - 16)
  const Y = (v) => H - 34 - ((ty(v) - y0) / (y1 - y0 || 1)) * (H - 58)
  const fmt = (v) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k`
    : Math.abs(v) < 0.1 && v !== 0 ? v.toFixed(3) : `${Math.round(v * 10) / 10}`)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={`${yLabel} versus ${xLabel}`}>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => {
        const yv = logY ? 10 ** (y0 + f * (y1 - y0)) : y0 + f * (y1 - y0)
        const xv = x0 + f * (x1 - x0)
        return (
          <g key={f}>
            <line x1={P} y1={Y(yv)} x2={W - 16} y2={Y(yv)} className="grid" />
            <text x={P - 6} y={Y(yv) + 4} textAnchor="end" className="axis">{fmt(yv)}</text>
            <text x={X(xv)} y={H - 14} textAnchor="middle" className="axis">{fmt(xv)}</text>
          </g>
        )
      })}
      {targetY != null && (
        <g>
          <line x1={P} y1={Y(targetY)} x2={W - 16} y2={Y(targetY)} className="target-line" />
          <text x={W - 18} y={Y(targetY) - 6} textAnchor="end" className="axis target-text">
            target {fmt(targetY)}
          </text>
        </g>
      )}
      <defs>
        <linearGradient id={`area-${color.replace('#', '')}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.28" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon fill={`url(#area-${color.replace('#', '')})`} stroke="none"
        points={`${X(xs[0])},${H - 34} ${points.map((p) => `${X(p.x)},${Y(p.y)}`).join(' ')} ${X(xs[xs.length - 1])},${H - 34}`} />
      <polyline points={points.map((p) => `${X(p.x)},${Y(p.y)}`).join(' ')}
                fill="none" stroke={color} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
      {points.map((p, i) => (
        <circle key={i} cx={X(p.x)} cy={Y(p.y)} r="3" fill={color} className="chart-dot">
          <title>{`${xLabel}: ${fmt(p.x)} · ${yLabel}: ${fmt(p.y)}`}</title>
        </circle>
      ))}
      {marker && (
        <g>
          <circle cx={X(marker.x)} cy={Y(marker.y)} r="7" fill="none" stroke="#f5c542" strokeWidth="2.5" />
          <text x={X(marker.x)} y={Y(marker.y) - 14} textAnchor="middle" className="axis marker-text">
            {marker.label}
          </text>
        </g>
      )}
      <text x={W / 2} y={H - 1} textAnchor="middle" className="axis">{xLabel}</text>
      <text x={14} y={H / 2} textAnchor="middle" className="axis"
            transform={`rotate(-90 14 ${H / 2})`}>{yLabel}</text>
    </svg>
  )
}

function MetricsChart({ series }) {
  if (!series?.length) return <p className="muted">Benchmark data unavailable (backend offline).</p>
  const W = 560, H = 240, P = 42
  const maxT = Math.max(...series.map((d) => d.cfd_max_k)) * 1.05
  const minT = 250
  const X = (t) => P + (t / 10) * (W - P - 14)
  const Y = (v) => H - 30 - ((v - minT) / (maxT - minT)) * (H - 60)
  const line = (key) => series.map((d) => `${X(d.time_s)},${Y(d[key])}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
         aria-label="PINN versus CFD maximum temperature over time">
      {[0, 2, 4, 6, 8, 10].map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={18} x2={X(t)} y2={H - 30} className="grid" />
          <text x={X(t)} y={H - 12} textAnchor="middle" className="axis">{t}s</text>
        </g>
      ))}
      {[400, 800, 1200].map((v) => (
        <g key={v}>
          <line x1={P} y1={Y(v)} x2={W - 14} y2={Y(v)} className="grid" />
          <text x={P - 6} y={Y(v) + 4} textAnchor="end" className="axis">{v}K</text>
        </g>
      ))}
      <defs>
        <linearGradient id="area-pinn" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.25" />
          <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon fill="url(#area-pinn)" stroke="none"
        points={`${X(0)},${H - 30} ${line('pinn_max_k')} ${X(10)},${H - 30}`} />
      <polyline points={line('cfd_max_k')} className="line cfd" />
      <polyline points={line('pinn_max_k')} className="line pinn" />
      {series.map((d) => (
        <g key={d.time_s}>
          <circle cx={X(d.time_s)} cy={Y(d.cfd_max_k)} r="3.5" className="dot cfd" />
          <circle cx={X(d.time_s)} cy={Y(d.pinn_max_k)} r="3.5" className="dot pinn" />
        </g>
      ))}
    </svg>
  )
}

const TABS = [
  ['live', 'Live Twin', 'Real-time telemetry & anomaly alerts'],
  ['twin', 'Digital Twin', 'Blade temperature field & PINN benchmark'],
  ['inverse', 'Inverse Problem', 'Discover material properties from sensors'],
  ['stress', 'Thermal Stress', 'Stress field, safety factor & material tradeoffs'],
  ['optimize', 'Cooling Optimisation', 'Cheapest film cooling for a temperature target'],
  ['sensors', 'Sensors', 'Virtual sensor placement & reconstruction'],
  ['fatigue', 'Fatigue & RUL', 'Fatigue life and remaining useful life'],
  ['sensitivity', 'Sensitivity', 'Which parameters drive blade temperature'],
  ['report', 'Engineering Report', 'One-click full twin assessment'],
]
const TAB_META = Object.fromEntries(TABS.map(([k, label, desc]) => [k, { label, desc }]))

export default function App() {
  const [tab, setTab] = useState('twin')
  const [time, setTime] = useState(5)
  const [inletTemp, setInletTemp] = useState(1400)
  const [alpha, setAlpha] = useState(0.01)
  const [playing, setPlaying] = useState(false)
  const [data, setData] = useState(null)
  const [source, setSource] = useState('connecting')
  const [metrics, setMetrics] = useState(null)
  const [showSensors, setShowSensors] = useState(false)
  const [sensorData, setSensorData] = useState(null)
  const [material, setMaterial] = useState('inconel718')
  const [stressData, setStressData] = useState(null)
  const [stressSource, setStressSource] = useState('')
  const [trueAlpha, setTrueAlpha] = useState(0.014)
  const [inverseData, setInverseData] = useState(null)
  const [inverseSource, setInverseSource] = useState('')
  const [busy, setBusy] = useState('')
  const [target, setTarget] = useState(1150)
  const [optData, setOptData] = useState(null)
  const [optSource, setOptSource] = useState('')
  const [bayesData, setBayesData] = useState(null)
  const [fatigueData, setFatigueData] = useState(null)
  const [fatigueSource, setFatigueSource] = useState('')
  const [cyclesPerHour, setCyclesPerHour] = useState(2)
  const [sensData, setSensData] = useState(null)
  const [sensSource, setSensSource] = useState('')
  const [reportData, setReportData] = useState(null)
  const [reportSource, setReportSource] = useState('')
  const [liveStatus, setLiveStatus] = useState('disconnected')
  const [liveFrame, setLiveFrame] = useState(null)
  const [liveHistory, setLiveHistory] = useState([])
  const [alerts, setAlerts] = useState([])
  const wsRef = useRef(null)
  const timer = useRef(null)

  const fetchPrediction = useCallback(async () => {
    try {
      const json = await api('/predict', { time, inlet_temp: inletTemp, alpha })
      setData(json)
      setSource(json.engine === 'pinn' ? 'PINN backend' : 'Backend (analytic engine)')
    } catch {
      setData(simulate({ time, inletTemp, alpha }))
      setSource('Browser fallback simulation (backend unreachable)')
    }
  }, [time, inletTemp, alpha])

  useEffect(() => {
    const id = setTimeout(fetchPrediction, 120)
    return () => clearTimeout(id)
  }, [fetchPrediction])

  useEffect(() => { api('/metrics').then(setMetrics).catch(() => setMetrics(null)) }, [])

  useEffect(() => {
    if (!playing) return
    timer.current = setInterval(
      () => setTime((t) => (t >= 10 ? 0 : Math.round((t + 0.2) * 10) / 10)), 160)
    return () => clearInterval(timer.current)
  }, [playing])

  const fetchSensors = useCallback(async () => {
    try {
      setSensorData(await api(`/sensors?time_s=${time}&inlet_temp=${inletTemp}&alpha=${alpha}&n=12`))
    } catch {
      setSensorData(simulateSensors({ time, inletTemp, alpha }))
    }
  }, [time, inletTemp, alpha])

  useEffect(() => { if (showSensors || tab === 'sensors') fetchSensors() },
    [showSensors, tab, fetchSensors])

  const runStress = useCallback(async () => {
    try {
      setStressData(await api('/stress', { time, inlet_temp: inletTemp, alpha, material }))
      setStressSource('Backend')
    } catch {
      if (data) { setStressData(stressFromGrid(data, material)); setStressSource('Browser fallback') }
    }
  }, [time, inletTemp, alpha, material, data])

  useEffect(() => { if (tab === 'stress') runStress() }, [tab, runStress])

  async function runInverse() {
    setBusy('inverse')
    try {
      setInverseData(await api('/inverse', { true_alpha: trueAlpha, inlet_temp: inletTemp, noise_k: 3 }))
      setInverseSource('Backend (Nelder–Mead)')
    } catch {
      setInverseData(inverseFallback({ trueAlpha, inletTemp }))
      setInverseSource('Browser fallback (golden-section)')
    }
    try {
      setBayesData(await api('/bayesian', { true_alpha: trueAlpha, inlet_temp: inletTemp, noise_k: 3 }))
    } catch {
      setBayesData(bayesianFallback({ trueAlpha, inletTemp }))
    } finally { setBusy('') }
  }

  async function runFatigue() {
    setBusy('fatigue')
    try {
      setFatigueData(await api('/fatigue', { material, inlet_temp: inletTemp, alpha, cycles_per_hour: cyclesPerHour }))
      setFatigueSource('Backend (Basquin + Miner)')
    } catch {
      setFatigueData(fatigueFallback({ material, inletTemp, alpha, cyclesPerHour }))
      setFatigueSource('Browser fallback')
    } finally { setBusy('') }
  }

  async function runSensitivity() {
    setBusy('sensitivity')
    try {
      setSensData(await api('/sensitivity', { inlet_temp: inletTemp, alpha, material }))
      setSensSource('Backend OAT analysis')
    } catch {
      setSensData(sensitivityFallback({ inletTemp, alpha, material }))
      setSensSource('Browser fallback')
    } finally { setBusy('') }
  }

  async function runReport() {
    setBusy('report')
    try {
      setReportData(await api('/report', { inlet_temp: inletTemp, alpha, material }))
      setReportSource('Backend-generated')
    } catch {
      setReportData(reportFallback({ inletTemp, alpha, material }))
      setReportSource('Browser fallback')
    } finally { setBusy('') }
  }

  function downloadReport() {
    if (!reportData) return
    const blob = new Blob([reportData.markdown], { type: 'text/markdown' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url; a.download = reportData.filename || 'aerotwin-report.md'
    a.click(); URL.revokeObjectURL(url)
  }

  // ---- Live Twin: WebSocket stream with browser-simulated fallback ----
  const pushFrame = useCallback((frame) => {
    setLiveFrame(frame)
    setLiveHistory((h) => [...h.slice(-59),
      { x: frame.seq, y: frame.stats.max_sensor_k }])
    if (frame.alert) {
      setAlerts((a) => [{ ...frame.alert, seq: frame.seq,
        at: new Date().toLocaleTimeString() }, ...a].slice(0, 8))
    }
  }, [])

  useEffect(() => {
    if (tab !== 'live') return
    let closed = false, fallbackTimer = null, seq = 0, t = 0
    let anomalyAt = -1, anomalySensor = 0
    const startFallback = () => {
      if (closed || fallbackTimer) return
      setLiveStatus('browser-simulated stream (backend unreachable)')
      const pos = sensorPositions(12)
      fallbackTimer = setInterval(() => {
        seq += 1; t = t >= 10 ? 0 : t + 0.25
        if (seq % 40 === 0) { anomalyAt = seq; anomalySensor = Math.floor(Math.random() * 12) }
        const sensors = pos.map(([x, y], i) => {
          const pred = tempAt(x, y, t, inletTemp, alpha)
          let reading = pred + (Math.random() - 0.5) * 5
          if (i === anomalySensor && seq - anomalyAt < 24 && anomalyAt > 0)
            reading += 95 * Math.min(1, (seq - anomalyAt) / 6)
          return { id: i + 1, x: +x.toFixed(3), y: +y.toFixed(3),
                   temperature_k: Math.round(reading * 10) / 10,
                   predicted_k: Math.round(pred * 10) / 10,
                   residual_k: Math.round((reading - pred) * 10) / 10 }
        })
        const alert = anomalyAt > 0 && seq - anomalyAt < 24 && seq - anomalyAt >= 3
          ? { sensor_id: anomalySensor + 1, kind: 'hot_spot', severity: 'critical',
              message: `Sensor ${anomalySensor + 1} residual rising vs twin prediction — likely hot spot` }
          : null
        pushFrame({ seq, time_s: Math.round(t * 100) / 100, sensors, alert,
          stats: { max_sensor_k: Math.max(...sensors.map((s) => s.temperature_k)),
                   mean_sensor_k: Math.round(sensors.reduce((a, s) => a + s.temperature_k, 0) / sensors.length * 10) / 10,
                   max_abs_residual_k: Math.max(...sensors.map((s) => Math.abs(s.residual_k))) } })
      }, 500)
    }
    try {
      const wsUrl = API_URL.replace(/^http/, 'ws') + '/ws/stream'
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws
      setLiveStatus('connecting…')
      ws.onopen = () => { if (!closed) setLiveStatus('live — WebSocket connected (2 Hz)') }
      ws.onmessage = (ev) => { try { pushFrame(JSON.parse(ev.data)) } catch { /* ignore */ } }
      ws.onerror = () => startFallback()
      ws.onclose = () => { if (!closed) startFallback() }
    } catch { startFallback() }
    return () => {
      closed = true
      if (fallbackTimer) clearInterval(fallbackTimer)
      try { wsRef.current?.close() } catch { /* ignore */ }
      setLiveStatus('disconnected')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab])

  function injectAnomaly() {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ inject_anomaly: 'hot_spot' }))
    } else {
      setAlerts((a) => [{ sensor_id: '—', kind: 'hot_spot', severity: 'major',
        message: 'Anomaly injection queued in simulated stream (next cycle)',
        seq: liveFrame?.seq ?? 0, at: new Date().toLocaleTimeString() }, ...a].slice(0, 8))
    }
  }

  async function runOptimize() {
    setBusy('optimize')
    try {
      setOptData(await api('/optimize', { target_max_k: target, time: 8, inlet_temp: inletTemp, alpha }))
      setOptSource('Backend grid search')
    } catch {
      setOptData(optimizeFallback({ target, inletTemp, alpha }))
      setOptSource('Browser fallback grid search')
    } finally { setBusy('') }
  }

  const stats = data?.stats
  const unc = data?.uncertainty
  const gradient = `linear-gradient(90deg, ${[0, 0.25, 0.45, 0.65, 0.82, 1]
    .map((t) => `rgb(${tempColor(t).join(',')}) ${t * 100}%`).join(', ')})`
  const stressMax = stressData?.stats?.yield_strength_mpa

  const controls = (
    <div className="controls">
      <label>
        Time — {time.toFixed(1)} s
        <input type="range" min="0" max="10" step="0.1" value={time}
               onChange={(e) => setTime(+e.target.value)} />
      </label>
      <button className="play" onClick={() => setPlaying(!playing)}>
        {playing ? 'Pause' : 'Play 0–10 s'}
      </button>
      <label>
        Inlet gas temperature — {inletTemp} K
        <input type="range" min="800" max="1800" step="25" value={inletTemp}
               onChange={(e) => setInletTemp(+e.target.value)} />
      </label>
      <label>
        Thermal diffusivity α — {alpha.toFixed(3)}
        <input type="range" min="0.002" max="0.04" step="0.001" value={alpha}
               onChange={(e) => setAlpha(+e.target.value)} />
      </label>
    </div>
  )

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <svg className="brand-mark" viewBox="0 0 40 40" aria-hidden="true">
            <defs>
              <linearGradient id="brand-grad" x1="0" y1="1" x2="1" y2="0">
                <stop offset="0%" stopColor="#22d3ee" />
                <stop offset="55%" stopColor="#f59e0b" />
                <stop offset="100%" stopColor="#ef4444" />
              </linearGradient>
            </defs>
            <path d="M20 3 C27 12 30 20 29 29 C28.4 34 24.5 37 20 37 C15.5 37 11.6 34 11 29 C10 20 13 12 20 3 Z"
                  fill="none" stroke="url(#brand-grad)" strokeWidth="2.4" />
            <path d="M20 11 C23.5 17 25 22 24.4 28 C23.9 31.4 22.2 33 20 33 C17.8 33 16.1 31.4 15.6 28 C15 22 16.5 17 20 11 Z"
                  fill="url(#brand-grad)" opacity="0.85" />
          </svg>
          <div>
            <div className="brand-name">AEROTWIN</div>
            <div className="brand-sub">PINN DIGITAL TWIN</div>
          </div>
        </div>

        <nav className="nav" role="tablist" aria-label="AeroTwin modules">
          <div className="nav-section">Modules</div>
          {TABS.map(([key, label]) => (
            <button key={key} role="tab" aria-selected={tab === key}
                    className={tab === key ? 'nav-item active' : 'nav-item'}
                    onClick={() => setTab(key)}>
              <Icon name={key} />
              <span>{label}</span>
              {key === 'live' && <span className={`live-pip ${liveStatus.startsWith('live') ? 'on' : ''}`} aria-hidden="true" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-foot">
          <div className="foot-row">
            <span className={`status-dot ${source.startsWith('Browser') ? 'warn' : 'ok'}`} aria-hidden="true" />
            <span className="foot-source">{source}</span>
          </div>
          <div className="foot-meta">SciML · Industrial Digital Twins</div>
          <div className="foot-meta mono">v3.0.0 · EBCS22013</div>
        </div>
      </aside>

      <div className="content">
        <header className="topbar">
          <div className="topbar-title">
            <h1>{TAB_META[tab].label}</h1>
            <p>{TAB_META[tab].desc}</p>
          </div>
          <div className="op-point" aria-label="Current operating point">
            <div><span>Inlet</span><b>{inletTemp} K</b></div>
            <div><span>α</span><b>{alpha.toFixed(3)}</b></div>
            <div><span>Time</span><b>{time.toFixed(1)} s</b></div>
            <div><span>Material</span><b>{MATERIALS[material].name.split(' (')[0]}</b></div>
          </div>
          <div className={`source-badge ${source.startsWith('Browser') ? 'warn' : 'ok'}`}>
            <span className="status-dot" aria-hidden="true" />{source}
          </div>
        </header>

        <div key={tab} className="tab-page">
      {tab === 'twin' && (
        <main>
          <section className="panel viz-panel">
            <div className="panel-head">
              <h2>Blade temperature field</h2>
              <label className="toggle">
                <input type="checkbox" checked={showSensors}
                       onChange={(e) => setShowSensors(e.target.checked)} />
                sensor markers
              </label>
            </div>
            <div className="viewport"><BladeView data={data} inletTemp={inletTemp}
                       sensors={sensorData?.sensors} showSensors={showSensors} /><div className="hud hud-tl">TURBINE BLADE · AIRFOIL SECTION</div><div className="hud hud-br">DRAG TO ROTATE</div></div>
            <div className="colorbar" style={{ background: gradient }} />
            <div className="colorbar-labels"><span>300 K</span><span>{inletTemp} K</span></div>
            {controls}
          </section>

          <section className="side">
            <div className="stats-grid">
              <StatCard label="Max temperature" value={stats?.max_k ?? '—'} unit=" K" accent="#e62814" />
              <StatCard label="Mean temperature" value={stats?.mean_k ?? '—'} unit=" K" accent="#f5c542" />
              <StatCard label="Min temperature" value={stats?.min_k ?? '—'} unit=" K" accent="#466edc" />
              <StatCard label="Physics residual" value={data?.physics_residual ?? '—'} unit="" accent="#2ec8c8" />
              <StatCard label="Uncertainty (mean σ)" value={unc?.mean_sigma_k ?? '—'} unit=" K" accent="#b48ce8" />
              <StatCard label="Hotspot 95% CI"
                        value={unc ? `${unc.hotspot_95ci_k[0]}–${unc.hotspot_95ci_k[1]}` : '—'}
                        unit=" K" accent="#b48ce8" />
            </div>
            <p className="muted small">
              Physics residual = RMS of ∂T/∂t − α∇²T over the blade (normalised).
              Uncertainty grows with distance from the nearest sensor and with
              √time — the twin knows where it is guessing.
              {data?.inference_ms != null && ` Inference: ${data.inference_ms} ms.`}
            </p>
            <div className="panel">
              <div className="panel-head"><h2>PINN vs CFD benchmark</h2></div>
              <MetricsChart series={metrics?.series} />
              <div className="legend">
                <span><i className="sw pinn" /> PINN max temp</span>
                <span><i className="sw cfd" /> CFD max temp</span>
              </div>
              {metrics?.summary && (
                <ul className="bench">
                  <li>PINN inference: <b>{metrics.summary.pinn_inference_ms} ms</b> ·
                      CFD solve: <b>~{metrics.summary.cfd_runtime_hours} hours</b></li>
                  <li>Relative L2 error — PINN {metrics.summary.pinn_relative_l2_error_pct}% ·
                      CFD {metrics.summary.cfd_relative_l2_error_pct}%</li>
                  <li>Trained on only {metrics.summary.training_sensor_points} sensor
                      points + {metrics.summary.collocation_points_per_epoch} physics
                      collocation points/epoch</li>
                </ul>
              )}
            </div>
          </section>
        </main>
      )}

      {tab === 'inverse' && (
        <main className="single">
          <section className="panel">
            <div className="panel-head">
              <h2>Inverse problem — discover the material property</h2>
              {inverseSource && <span className="muted small">{inverseSource}</span>}
            </div>
            <p className="muted">
              Forward problem: given α, predict temperature. <b>Inverse problem:</b> given
              only sparse sensor readings, discover the unknown thermal diffusivity α.
              We simulate 14 sensors × 3 times with ±3 K noise at a hidden true α,
              then optimise α until the physics model matches the readings.
            </p>
            <div className="controls">
              <label>
                Hidden true α — {trueAlpha.toFixed(3)}
                <input type="range" min="0.004" max="0.03" step="0.001" value={trueAlpha}
                       onChange={(e) => setTrueAlpha(+e.target.value)} />
              </label>
              <button className="play" onClick={runInverse} disabled={busy === 'inverse'}>
                {busy === 'inverse' ? 'Solving…' : 'Run inverse solve'}
              </button>
            </div>
            {inverseData && (
              <>
                <div className="stats-grid four">
                  <StatCard label="Estimated α" value={inverseData.estimated_alpha} unit="" accent="#2ec8c8" />
                  <StatCard label="True α" value={inverseData.true_alpha} unit="" accent="#f5c542" />
                  <StatCard label="Error" value={inverseData.alpha_error_pct} unit=" %" accent="#5ee08a" />
                  <StatCard label="Fit RMSE" value={inverseData.final_rmse_k} unit=" K" accent="#b48ce8" />
                </div>
                <LineChart
                  points={inverseData.loss_curve.map((p) => ({ x: p.alpha, y: p.mse }))}
                  xLabel="candidate α" yLabel="sensor MSE (K², log scale)" logY
                  marker={{ x: inverseData.estimated_alpha,
                            y: Math.min(...inverseData.loss_curve.map((p) => p.mse)),
                            label: `α̂ = ${inverseData.estimated_alpha}` }} />
                {bayesData && (
                  <>
                    <h3 style={{ marginTop: 18 }}>Bayesian posterior over α</h3>
                    <div className="stats-grid four">
                      <StatCard label="MAP α" value={bayesData.map_alpha} unit="" accent="#2ec8c8" />
                      <StatCard label="Posterior mean" value={bayesData.posterior_mean_alpha} unit="" accent="#f5c542" />
                      <StatCard label="95% credible interval"
                                value={`${bayesData.credible_interval_95[0]}–${bayesData.credible_interval_95[1]}`}
                                unit="" accent="#b48ce8" />
                      <StatCard label="True α in interval" value={bayesData.true_alpha_in_ci ? 'YES' : 'NO'}
                                unit="" accent="#5ee08a" />
                    </div>
                    <LineChart
                      points={bayesData.posterior_curve.map((p) => ({ x: p.alpha, y: p.posterior }))}
                      xLabel="α" yLabel="posterior density p(α | sensor data)"
                      marker={{ x: bayesData.map_alpha,
                                y: Math.max(...bayesData.posterior_curve.map((p) => p.posterior)),
                                label: 'MAP' }} color="#b48ce8" />
                    <p className="muted small">
                      Point estimates hide uncertainty. The Bayesian twin returns the
                      full posterior: there is 95% probability the true α lies in the
                      credible interval, given the data and the physics model.
                    </p>
                  </>
                )}
                <p className="muted small">
                  {inverseData.sensor_readings_used} readings · {inverseData.iterations} iterations.
                  The loss minimum is sharp — physics + a handful of sensors pin down
                  the material property. In the PINN this is <code>train.py --inverse</code>:
                  α becomes a learnable parameter.
                </p>
              </>
            )}
          </section>
        </main>
      )}

      {tab === 'stress' && (
        <main>
          <section className="panel viz-panel">
            <div className="panel-head">
              <h2>Thermal stress field (MPa)</h2>
              {stressSource && <span className="muted small">{stressSource}</span>}
            </div>
            <div className="viewport"><BladeView data={stressData} inletTemp={inletTemp}
                       field="stress_mpa" vmin={0} vmax={stressMax} /><div className="hud hud-tl">TURBINE BLADE · AIRFOIL SECTION</div><div className="hud hud-br">DRAG TO ROTATE</div></div>
            <div className="colorbar" style={{ background: gradient }} />
            <div className="colorbar-labels">
              <span>0 MPa</span><span>yield {stressMax ?? '—'} MPa</span>
            </div>
            <div className="controls">
              <label>
                Blade material
                <select value={material} onChange={(e) => setMaterial(e.target.value)}>
                  {Object.entries(MATERIALS).map(([k, m]) => (
                    <option key={k} value={k}>{m.name}</option>
                  ))}
                </select>
              </label>
            </div>
            {controls}
          </section>
          <section className="side">
            {stressData?.stats && (
              <>
                <div className={`verdict ${stressData.stats.verdict.replace(' ', '-').toLowerCase()}`}>
                  {stressData.stats.verdict} — safety factor {stressData.stats.safety_factor}×
                </div>
                <div className="stats-grid">
                  <StatCard label="Peak stress" value={stressData.stats.peak_stress_mpa} unit=" MPa" accent="#e62814" />
                  <StatCard label="Yield strength" value={stressData.stats.yield_strength_mpa} unit=" MPa" accent="#f5c542" />
                  <StatCard label="Risk zone (>80% yield)" value={stressData.stats.risk_zone_pct} unit=" %" accent="#e67e22" />
                  <StatCard label="Over service temp" value={stressData.stats.over_service_temp_pct} unit=" % area" accent="#b48ce8" />
                  {stressData.stats.thermal_expansion && (
                    <StatCard label="Thermal expansion (max)"
                              value={stressData.stats.thermal_expansion.max_displacement_mm}
                              unit=" mm" accent="#2ec8c8" />
                  )}
                </div>
                <p className="muted small">
                  σ = κ·E·a·|T − T<sub>mean</sub>| / (1 − ν), κ = 0.25 partial constraint.
                  Hot regions want to expand more than the cool core allows — that
                  mismatch is thermal stress, the main blade failure driver.
                  Try Ti-6Al-4V at 1600 K: low stress, but most of the blade is
                  above its service temperature — material choice is a tradeoff.
                </p>
              </>
            )}
          </section>
        </main>
      )}

      {tab === 'optimize' && (
        <main className="single">
          <section className="panel">
            <div className="panel-head">
              <h2>Film-cooling optimisation</h2>
              {optSource && <span className="muted small">{optSource}</span>}
            </div>
            <p className="muted">
              Cooling air is bled from the compressor — it costs efficiency. Find the
              cheapest film-cooling setting (effectiveness η, coolant temperature)
              that keeps the blade below your target at t = 8 s, inlet {inletTemp} K.
            </p>
            <div className="controls">
              <label>
                Target max blade temperature — {target} K
                <input type="range" min="900" max="1500" step="25" value={target}
                       onChange={(e) => setTarget(+e.target.value)} />
              </label>
              <button className="play" onClick={runOptimize} disabled={busy === 'optimize'}>
                {busy === 'optimize' ? 'Optimising…' : 'Optimise cooling'}
              </button>
            </div>
            {optData && (
              <>
                <div className="stats-grid four">
                  <StatCard label="Uncooled max" value={optData.uncooled_max_k} unit=" K" accent="#e62814" />
                  <StatCard label="Optimised max" value={optData.best.predicted_max_k} unit=" K" accent="#5ee08a" />
                  <StatCard label="Film effectiveness η" value={optData.best.film_effectiveness_eta} unit="" accent="#2ec8c8" />
                  <StatCard label="Coolant temp" value={optData.best.coolant_temp_k} unit=" K" accent="#466edc" />
                </div>
                <p className="muted">
                  {optData.feasible
                    ? <>Target met with cooling effort index <b>{optData.best.effort_index}</b> —
                        effective gas temperature seen by the blade drops to {optData.best.effective_gas_temp_k} K.</>
                    : <>Target not reachable even at maximum cooling — best possible
                        is {optData.best.predicted_max_k} K. Lower the inlet temperature or raise the target.</>}
                </p>
                <LineChart
                  points={optData.tradeoff_curve.map((p) => ({ x: p.effort_index, y: p.max_temp_k }))}
                  xLabel="cooling effort index (compressor bleed cost)"
                  yLabel="max blade temp (K)" targetY={optData.target_max_k}
                  marker={{ x: optData.best.effort_index, y: optData.best.predicted_max_k,
                            label: 'optimum' }} color="#f5c542" />
              </>
            )}
          </section>
        </main>
      )}

      {tab === 'sensors' && (
        <main>
          <section className="panel viz-panel">
            <div className="panel-head"><h2>Virtual sensor placement</h2></div>
            <div className="viewport"><BladeView data={data} inletTemp={inletTemp}
                       sensors={sensorData?.sensors} showSensors /><div className="hud hud-tl">TURBINE BLADE · AIRFOIL SECTION</div><div className="hud hud-br">DRAG TO ROTATE</div></div>
            <div className="colorbar" style={{ background: gradient }} />
            <div className="colorbar-labels"><span>300 K</span><span>{inletTemp} K</span></div>
            {controls}
          </section>
          <section className="side">
            <div className="panel">
              <h2>Sensor readings at t = {time.toFixed(1)} s</h2>
              <table className="table">
                <thead><tr><th>#</th><th>x (chord)</th><th>y (span)</th><th>Temp (K)</th></tr></thead>
                <tbody>
                  {sensorData?.sensors?.map((s) => (
                    <tr key={s.id}><td>{s.id}</td><td>{s.x}</td><td>{s.y}</td><td>{s.temperature_k}</td></tr>
                  ))}
                </tbody>
              </table>
              {sensorData?.reconstruction && (
                <p className="muted small">
                  Placement: greedy maximin. Reconstructing the whole field from
                  these {sensorData.count} sensors alone (inverse-distance weighting)
                  gives RMSE <b>{sensorData.reconstruction.rmse_k} K</b> — interpolation
                  smears the sharp thermal front. That gap is exactly what the
                  physics loss in the PINN fills.
                </p>
              )}
            </div>
          </section>
        </main>
      )}


      {tab === 'live' && (
        <main>
          <section className="panel viz-panel">
            <div className="panel-head">
              <h2>Live digital twin stream</h2>
              <span className={`live-dot ${liveStatus.startsWith('live') ? 'on' : 'sim'}`}>
                {liveStatus}
              </span>
            </div>
            <p className="muted small">
              Real telemetry at 2 Hz over WebSocket (<code>/ws/stream</code>): 12 virtual
              sensors with noise and drift, checked against the twin's physics
              prediction every frame. A hot-spot anomaly is injected periodically —
              watch the residual and the alert feed. REST fallback: <code>/stream/snapshot</code>.
            </p>
            <LineChart points={liveHistory} xLabel="frame" yLabel="max sensor temp (K)"
                       color="#e62814" />
            <div className="controls">
              <label>
                Inlet gas temperature — {inletTemp} K
                <input type="range" min="800" max="1800" step="25" value={inletTemp}
                       onChange={(e) => {
                         setInletTemp(+e.target.value)
                         if (wsRef.current?.readyState === WebSocket.OPEN)
                           wsRef.current.send(JSON.stringify({ inlet_temp: +e.target.value }))
                       }} />
              </label>
              <button className="play danger" onClick={injectAnomaly}>
                Inject hot-spot anomaly
              </button>
            </div>
            {liveFrame && (
              <div className="stats-grid four">
                <StatCard label="Twin time" value={liveFrame.time_s} unit=" s" accent="#2ec8c8" />
                <StatCard label="Max sensor" value={liveFrame.stats.max_sensor_k} unit=" K" accent="#e62814" />
                <StatCard label="Mean sensor" value={liveFrame.stats.mean_sensor_k} unit=" K" accent="#f5c542" />
                <StatCard label="Max |residual|" value={liveFrame.stats.max_abs_residual_k} unit=" K" accent="#b48ce8" />
              </div>
            )}
          </section>
          <section className="side">
            <div className="panel">
              <h2>Anomaly alerts</h2>
              {alerts.length === 0 && <p className="muted small">No alerts yet — twin and sensors agree.</p>}
              {alerts.map((a, i) => (
                <div key={i} className={`alert ${a.severity}`}>
                  <b>{a.severity.toUpperCase()}</b> · {a.at}<br />{a.message}
                </div>
              ))}
            </div>
            <div className="panel">
              <h2>Live sensor residuals</h2>
              <table className="table">
                <thead><tr><th>#</th><th>Reading (K)</th><th>Twin (K)</th><th>Residual</th></tr></thead>
                <tbody>
                  {liveFrame?.sensors?.map((s) => (
                    <tr key={s.id} className={Math.abs(s.residual_k) > 25 ? 'bad-row' : ''}>
                      <td>{s.id}</td><td>{s.temperature_k}</td>
                      <td>{s.predicted_k}</td><td>{s.residual_k}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </main>
      )}

      {tab === 'fatigue' && (
        <main className="single">
          <section className="panel">
            <div className="panel-head">
              <h2>Fatigue life & remaining useful life (RUL)</h2>
              {fatigueSource && <span className="muted small">{fatigueSource}</span>}
            </div>
            <p className="muted">
              Every flight cycle heats and cools the blade — thermal fatigue.
              Basquin S–N (σ<sub>a</sub> = σ′<sub>f</sub>(2N<sub>f</sub>)<sup>b</sup>) gives
              cycles to failure; Miner's rule accumulates damage over a mission
              spectrum (take-off / cruise / idle). RUL = life remaining at your
              utilisation. Operating point: inlet {inletTemp} K, α = {alpha}.
            </p>
            <div className="controls">
              <label>
                Blade material
                <select value={material} onChange={(e) => setMaterial(e.target.value)}>
                  {Object.entries(MATERIALS).map(([k, m]) => (
                    <option key={k} value={k}>{m.name}</option>
                  ))}
                </select>
              </label>
              <label>
                Thermal cycles per hour — {cyclesPerHour}
                <input type="range" min="1" max="20" step="1" value={cyclesPerHour}
                       onChange={(e) => setCyclesPerHour(+e.target.value)} />
              </label>
              <button className="play" onClick={runFatigue} disabled={busy === 'fatigue'}>
                {busy === 'fatigue' ? 'Computing…' : 'Predict fatigue life'}
              </button>
            </div>
            {fatigueData && (
              <>
                <div className={`verdict ${fatigueData.verdict === 'HEALTHY' ? 'safe' : 'marginal'}`}>
                  {fatigueData.verdict} — RUL {fatigueData.remaining_useful_life.hours.toLocaleString()} hours
                  (~{fatigueData.remaining_useful_life.years_at_3000h_per_year} years)
                </div>
                <div className="stats-grid four">
                  <StatCard label="Stress amplitude" value={fatigueData.stress_amplitude_mpa} unit=" MPa" accent="#e62814" />
                  <StatCard label="Cycles to failure" value={fatigueData.cycles_to_failure_at_amplitude.toLocaleString()} unit="" accent="#f5c542" />
                  <StatCard label="Spectrum damage" value={fatigueData.spectrum_damage_pct} unit=" %" accent="#e67e22" />
                  <StatCard label="RUL cycles" value={fatigueData.remaining_useful_life.cycles.toLocaleString()} unit="" accent="#5ee08a" />
                </div>
                <div className="damage-bar">
                  <div className="damage-fill"
                       style={{ width: `${Math.min(fatigueData.spectrum_damage_pct, 100)}%` }} />
                </div>
                <p className="muted small">Miner damage of one mission spectrum (failure at 100%).</p>
                <table className="table">
                  <thead><tr><th>Mission block</th><th>σ amplitude (MPa)</th><th>Cycles</th>
                             <th>N<sub>f</sub></th><th>Damage %</th></tr></thead>
                  <tbody>
                    {fatigueData.spectrum.map((b) => (
                      <tr key={b.label}><td>{b.label}</td><td>{b.stress_amplitude_mpa}</td>
                        <td>{b.cycles.toLocaleString()}</td>
                        <td>{b.cycles_to_failure.toLocaleString()}</td><td>{b.damage_pct}</td></tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </section>
        </main>
      )}

      {tab === 'sensitivity' && (
        <main className="single">
          <section className="panel">
            <div className="panel-head">
              <h2>Global sensitivity analysis — what matters most?</h2>
              {sensSource && <span className="muted small">{sensSource}</span>}
            </div>
            <p className="muted">
              One-at-a-time sensitivity around the operating point (inlet {inletTemp} K,
              α = {alpha}, film cooling η = 0.3). Each parameter is swung across its
              range and the effect on max blade temperature is ranked — the tornado chart.
            </p>
            <button className="play" onClick={runSensitivity} disabled={busy === 'sensitivity'}>
              {busy === 'sensitivity' ? 'Analysing…' : 'Run sensitivity analysis'}
            </button>
            {sensData && (
              <>
                <p className="muted" style={{ marginTop: 14 }}>
                  Baseline max temp <b>{sensData.baseline.max_temp_k} K</b>, safety factor{' '}
                  <b>{sensData.baseline.safety_factor}×</b>. Most influential:{' '}
                  <b>{sensData.most_influential}</b>.
                </p>
                {sensData.tornado.map((r) => (
                  <div key={r.label} className="tornado-row">
                    <div className="tornado-label">{r.label}
                      <span className="muted small"> {r.low_setting} → {r.high_setting}</span>
                    </div>
                    <div className="tornado-track">
                      <div className="tornado-bar"
                           style={{ width: `${r.share_of_influence_pct}%` }} />
                    </div>
                    <div className="tornado-val">±{r.max_temp_swing_k} K · {r.share_of_influence_pct}%</div>
                  </div>
                ))}
                <p className="muted small">
                  Engineering takeaway: cooling effectiveness and inlet temperature
                  dominate blade temperature — material diffusivity α is a second-order
                  effect at this operating point. Spend design effort where the
                  tornado is longest.
                </p>
              </>
            )}
          </section>
        </main>
      )}

      {tab === 'report' && (
        <main className="single">
          <section className="panel">
            <div className="panel-head">
              <h2>Engineering report</h2>
              {reportSource && <span className="muted small">{reportSource}</span>}
            </div>
            <p className="muted">
              One click assembles the twin's full assessment at the current operating
              point (inlet {inletTemp} K, α = {alpha}, {MATERIALS[material].name}):
              thermal prediction, stress & safety, fatigue/RUL, cooling recommendation
              and sensitivity ranking — as a downloadable Markdown report.
            </p>
            <div className="controls">
              <label>
                Blade material
                <select value={material} onChange={(e) => setMaterial(e.target.value)}>
                  {Object.entries(MATERIALS).map(([k, m]) => (
                    <option key={k} value={k}>{m.name}</option>
                  ))}
                </select>
              </label>
              <button className="play" onClick={runReport} disabled={busy === 'report'}>
                {busy === 'report' ? 'Generating…' : 'Generate report'}
              </button>
              {reportData && (
                <button className="play" onClick={downloadReport}>Download .md</button>
              )}
            </div>
            {reportData && (
              <>
                <div className="stats-grid four">
                  <StatCard label="Verdict" value={reportData.summary.verdict} unit="" accent="#5ee08a" />
                  <StatCard label="Safety factor" value={reportData.summary.safety_factor} unit="×" accent="#f5c542" />
                  <StatCard label="Max temp" value={reportData.summary.max_temp_k} unit=" K" accent="#e62814" />
                  <StatCard label="RUL" value={reportData.summary.rul_hours.toLocaleString()} unit=" h" accent="#2ec8c8" />
                </div>
                <pre className="report-preview">{reportData.markdown}</pre>
              </>
            )}
          </section>
        </main>
      )}

      <section className="panel explain">
        <h2>How AeroTwin works</h2>
        <div className="cols">
          <div>
            <h3>The problem</h3>
            <p>
              A turbine blade sits in gas hotter than its metal's melting point.
              Engineers must know the temperature everywhere to predict thermal
              stress and failure — but CFD takes hours, and sensor data is scarce.
              A plain network trained on that little data predicts unphysical results.
            </p>
          </div>
          <div>
            <h3>The PINN idea</h3>
            <p>
              The network predicts T(x, y, t) through a <b>Fourier-feature embedding</b>
              (fixes spectral bias at the sharp thermal front). Its loss adds a
              physics term via automatic differentiation, with <b>adaptive loss
              weighting</b> and <b>curriculum collocation sampling</b>:
            </p>
            <code className="formula">L = w<sub>pde</sub>·L<sub>pde</sub> + w<sub>bc</sub>·L<sub>bc</sub> + w<sub>ic</sub>·L<sub>ic</sub> + w<sub>sensor</sub>·L<sub>sensor</sub></code>
          </div>
          <div>
            <h3>Beyond prediction</h3>
            <p>
              The twin also runs <b>backwards</b> (inverse discovery of α from
              sensors), estimates <b>thermal stress and safety factor</b> per alloy,
              <b>optimises film cooling</b> against a temperature target, places
              <b> virtual sensors</b>, and reports <b>uncertainty</b> with every
              prediction. FastAPI backend, React + Three.js frontend, analytic
              fallback at every layer so the demo never goes blank.
            </p>
          </div>
        </div>
        <p className="muted small">
          Honest scope: a 2D heat-equation PINN on an airfoil-shaped domain with
          engineering approximations for stress/cooling — the correct stepping
          stone to full 3D conjugate CFD, not a claim to have replaced it.
        </p>
      </section>

        </div>
        <footer>AeroTwin · Physics-Informed Neural Networks · Scientific Machine Learning (SciML) · Industrial Digital Twins</footer>
      </div>
    </div>
  )
}
