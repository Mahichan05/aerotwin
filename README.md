# AeroTwin — PINN Digital Twin for Turbine Blade Thermal Prediction

**Domain:** Industrial Digital Twins & Scientific Machine Learning (SciML)

AeroTwin predicts the temperature distribution across a turbine blade using a
**Physics-Informed Neural Network (PINN)**. Instead of learning only from
scarce sensor data, the network is penalised for violating the heat equation
itself — so its predictions stay physical even where no data exists, and
inference takes milliseconds instead of the hours a CFD solve needs.

![stack](https://img.shields.io/badge/React-Three.js-blue)
![stack](https://img.shields.io/badge/FastAPI-PyTorch-green)

---

## Architecture

```
┌────────────────────────────┐        ┌──────────────────────────────┐
│  FRONTEND (Vercel)         │  HTTPS │  BACKEND (Render)            │
│  React + Vite + Three.js   │ ─────► │  FastAPI                     │
│                            │  JSON  │                              │
│  • 3D blade heatmap        │        │  POST /predict               │
│  • time slider 0–10 s      │        │  GET  /metrics (PINN vs CFD) │
│  • inlet temp / α controls │        │  GET  /health, /train-info   │
│  • PINN vs CFD chart       │        │                              │
│  • browser fallback sim    │        │  Engine: PyTorch PINN if     │
└────────────────────────────┘        │  weights present, else       │
                                      │  analytic heat solution      │
                                      └──────────────┬───────────────┘
                                                     │
                                      ┌──────────────▼───────────────┐
                                      │  pinn.py  T(x,y,t) MLP       │
                                      │  loss = PDE + BC + IC + data │
                                      │  derivatives via autograd    │
                                      └──────────────────────────────┘
```

**Physics:** 2D heat equation on an airfoil-shaped blade domain

```
∂T/∂t = α (∂²T/∂x² + ∂²T/∂y²)
T(x, y, 0) = 300 K            (initial condition)
T(0, y, t) = T_inlet          (leading edge in hot gas)
```

**PINN loss:**

```
L = L_pde + 10·L_bc + 10·L_ic + 5·L_sensor
L_pde = mean( ∂T/∂t − α∇²T )²   at 4,000 collocation points / epoch
```

Derivatives are exact (PyTorch autograd with `create_graph=True`), which is
what makes second derivatives — and therefore the physics loss — possible.

---

## Project structure

```
aerotwin/
├── render.yaml                  # Render deployment (backend)
├── backend/
│   ├── main.py                  # FastAPI app (all endpoints below)
│   ├── advanced.py              # inverse / stress / cooling / sensors / uncertainty
│   ├── physics.py               # blade geometry + analytic heat solution + residual
│   ├── pinn.py                  # PyTorch PINN model + physics loss
│   ├── train.py                 # training script -> pinn_weights.pt
│   ├── requirements.txt         # light runtime deps (no torch)
│   ├── requirements-train.txt    # + torch, for training
│   └── Dockerfile
└── frontend/
    ├── vercel.json              # Vercel deployment (frontend)
    ├── .env.example             # VITE_API_URL
    └── src/
        ├── App.jsx              # dashboard: controls, stats, chart, explanation
        ├── BladeView.jsx        # Three.js 3D blade heatmap
        └── sim.js               # in-browser fallback simulation
```

---

## Run locally

**Backend** (terminal 1):

```bash
cd backend
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
# check: http://localhost:8000/health  -> {"status":"ok", ...}
# docs:  http://localhost:8000/docs
```

**Frontend** (terminal 2):

```bash
cd frontend
npm install
cp .env.example .env        # VITE_API_URL=http://localhost:8000
npm run dev                 # http://localhost:5173
```

**Train the PINN** (optional, needs PyTorch; ~minutes on CPU):

```bash
cd backend
pip install -r requirements-train.txt
python train.py --epochs 4000     # saves pinn_weights.pt
python train.py --inverse         # discover alpha from sensors (learnable parameter)
uvicorn main:app --port 8000      # /health now reports "engine":"pinn"
```

Without training, the backend uses the analytic heat-equation solution and
`/health` honestly reports `"engine":"analytic-fallback"`. The dashboard
also has an in-browser fallback, clearly labelled, so a demo never breaks
because a free-tier server is asleep.

### API example

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"time":5,"inlet_temp":1400,"alpha":0.01}'
# -> { "temperature": [[...64x40 grid, null outside blade...]],
#      "stats": {"max_k":1273.8,"min_k":301.8,"mean_k":521.0},
#      "physics_residual":0.24121, "engine":"analytic-fallback",
#      "inference_ms": ~5 }
```

---

## Advanced features (v2)

| Feature | Endpoint | What it does |
|---|---|---|
| **Inverse problem** | `POST /inverse` | Discovers unknown thermal diffusivity α from sparse, noisy sensor readings (Nelder–Mead on log α; optionally also inlet temp). Returns estimate, error vs true, loss curve. Demo: true α=0.014 → estimated **0.01392 (0.6% error)** from 42 readings at ±3 K noise. |
| **Thermal stress** | `POST /stress` | σ = κ·E·a·\|T−T_mean\|/(1−ν) for Inconel 718 / Ti-6Al-4V / CMSX-4. Stress grid, peak, **safety factor vs yield**, risk-zone % and over-service-temperature %. At 1600 K, t=8 s: Inconel SF **1.40×**, CMSX-4 **2.10×**, Ti-6Al-4V 2.93× but 22.8% of blade over its service temp. |
| **Cooling optimisation** | `POST /optimize` | Grid search over film effectiveness η and coolant temperature: minimum cooling effort subject to max blade temp ≤ target, plus the full Pareto tradeoff curve. Demo: 1600 K inlet, target 1150 K → η=0.30, coolant 450 K, max **1146 K** (uncooled 1452 K). |
| **Virtual sensors** | `GET /sensors` | Greedy-maximin sensor placement, live readings, and an honest reconstruction check: IDW from 12 sensors alone gives RMSE ≈ 62 K — interpolation smears the thermal front; that gap is what the PINN physics loss fills. |
| **Uncertainty** | in `POST /predict` | 1-σ band growing with distance-to-nearest-sensor and √time; hotspot 95% CI, e.g. max 1273.8 K, 95% CI **[1234.8, 1312.7] K**. |
| **Materials** | `GET /materials` | Alloy property presets used by /stress. |

**PINN upgrades (`pinn.py` / `train.py`):** Fourier-feature embedding
(fixes spectral bias at the sharp thermal front), adaptive loss weighting
(gradient-norm rebalancing so no loss term dominates), curriculum
collocation sampling (hard region first), and `--inverse` mode where α is
a learnable parameter discovered from sensor data.

Every advanced feature also has a labelled in-browser fallback, and the
backend versions are pure NumPy — deployment stays light, no torch needed.

```bash
curl -X POST localhost:8000/inverse  -H 'Content-Type: application/json' -d '{"true_alpha":0.014}'
curl -X POST localhost:8000/stress   -H 'Content-Type: application/json' -d '{"time":8,"inlet_temp":1600,"material":"cmsx4"}'
curl -X POST localhost:8000/optimize -H 'Content-Type: application/json' -d '{"target_max_k":1150,"inlet_temp":1600}'
curl "localhost:8000/sensors?time_s=5&n=12"
```


---

## Maximum-advanced features (v3)

| Feature | Endpoint | What it does |
|---|---|---|
| **Live twin stream** | `WS /ws/stream` + `GET /stream/snapshot` | Real-time telemetry at ~2 Hz: 12 virtual sensors with noise + slow drift, each frame checked against the twin's physics prediction (residual per sensor). Client control messages set inlet temp / α and **inject anomalies**; alerts fire when a sensor deviates. REST snapshot is the fallback. |
| **Anomaly detection** | `POST /anomaly` | Physics-residual + robust z-score flagging on a sensor series, with **likely-cause classification** (sensor drift vs hot spot vs cooling failure) from the residual pattern. Verified: all three injected faults classified correctly, first flag at onset step, clean series → 0 flags. |
| **Fatigue & RUL** | `POST /fatigue` | Basquin S–N + Coffin–Manson strain-life; **Miner's-rule damage** over a take-off/cruise/idle mission spectrum; **remaining useful life** in cycles/hours/years. Demo (Inconel, 1600 K): σ_a = 629 MPa, N_f ≈ 58,900 cycles, spectrum damage 5.4%, **RUL ≈ 67,300 h**. |
| **Sensitivity analysis** | `POST /sensitivity` | One-at-a-time global sensitivity (tornado ranking) for inlet temp, α, film-cooling η, coolant temp, exposure time. Demo: **η dominates (53% of swing)**, then inlet temp (26%); α is second-order (4%). |
| **Bayesian inverse** | `POST /bayesian` | Full posterior p(α \| sensor data) via grid Bayes (log-uniform prior, Gaussian noise): MAP, posterior mean, **95% credible interval**. Demo: true α=0.014 → MAP 0.01391, 95% CI **[0.01373, 0.01409]** — truth inside. |
| **Engineering report** | `POST /report` | One-click downloadable Markdown report: thermal prediction, stress/safety, fatigue/RUL, cooling recommendation, sensitivity ranking, conclusion. |
| **Multi-physics coupling** | in `POST /stress` | Temperature → thermal-expansion displacement (δ = a·ΔT·L over 60 mm chord). Demo: max **0.91 mm** at 1600 K. |
| **Extruded 3D blade** | frontend | Front (suction) + back (pressure) surfaces — a solid blade with thickness, drag-rotate + auto-rotate. |

Frontend: a professional aerospace-console UI (sidebar navigation, live operating-point header, design system in `frontend/src/styles.css`, Inter + JetBrains Mono, HUD-framed 3D viewport, animated telemetry counters). Tabs: **Live Twin**, Digital Twin, Inverse Problem (+ Bayesian
posterior), Thermal Stress, Cooling Optimisation, Sensors, **Fatigue & RUL**,
**Sensitivity** (tornado chart), **Engineering Report** (generate + download).
Every tab has a labelled in-browser fallback — including a simulated live
stream — so the demo never breaks if the backend sleeps.

```bash
curl -X POST localhost:8000/fatigue     -H 'Content-Type: application/json' -d '{"material":"inconel718","inlet_temp":1600}'
curl -X POST localhost:8000/anomaly     -H 'Content-Type: application/json' -d '{"fault":"cooling_failure"}'
curl -X POST localhost:8000/sensitivity -H 'Content-Type: application/json' -d '{}'
curl -X POST localhost:8000/bayesian    -H 'Content-Type: application/json' -d '{"true_alpha":0.014}'
curl -X POST localhost:8000/report      -H 'Content-Type: application/json' -d '{}'
curl localhost:8000/stream/snapshot
# WebSocket: ws://localhost:8000/ws/stream  (send {"inject_anomaly":"hot_spot"})
```

---





