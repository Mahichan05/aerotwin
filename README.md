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

## Deployment (free tiers, ~15 minutes)

Deploy the **backend first** (you need its URL for the frontend).

### 1. Backend → Render

1. Push this project to a GitHub repo.
2. [render.com](https://render.com) → **New + → Blueprint** → connect the repo.
   Render reads `render.yaml` automatically (root dir `backend/`,
   health check `/health`). Or **New Web Service** manually:
   Root Directory `backend`, Build `pip install -r requirements.txt`,
   Start `uvicorn main:app --host 0.0.0.0 --port $PORT`.
3. Deploy. Copy the URL, e.g. `https://aerotwin-backend.onrender.com`.
4. Verify: open `https://aerotwin-backend.onrender.com/health`.
   (Free tier sleeps after inactivity; first request may take ~50 s.
   Open it once before your demo.)

### 2. Frontend → Vercel

1. [vercel.com](https://vercel.com) → **Add New → Project** → import the repo.
2. **Root Directory:** `frontend` (framework preset: Vite — `vercel.json`
   already sets build/output).
3. **Environment Variable:** `VITE_API_URL` = your Render URL
   (no trailing slash), e.g. `https://aerotwin-backend.onrender.com`.
4. Deploy → you get `https://aerotwin-....vercel.app`. That is your demo link.

> If you change `VITE_API_URL` later, redeploy the frontend — Vite bakes
> env vars in at build time.

---

## 3-day plan (Fri 25 → Sun 27 Dec)

| Day | Focus | Done when |
|-----|-------|-----------|
| **Fri 25** | Backend + physics + PINN code, frontend dashboard | `/predict` returns a grid; dashboard renders the 3D blade locally |
| **Sat 26** | Train PINN (`python train.py`), deploy Render + Vercel, polish | Public Vercel link works end-to-end; `/health` shows engine |
| **Sun 27** | Demo rehearsal, screenshots, viva prep, buffer | You can explain the loss function and demo the time slider without notes |

## What to demo (5 minutes)

1. **🔴 Live Twin tab first:** telemetry streaming at 2 Hz, residuals near
   zero. Click **⚠ Inject hot-spot anomaly** — alert fires, residual spikes,
   cause classified. "The twin watches the real blade and catches faults."
2. Open the Vercel link. Point at the badge: predictions come from the live backend.
2. Drag the **time slider** 0 → 10 s: heat front diffuses from leading edge to trailing edge. Press **Play**.
3. Raise **inlet temperature** to 1800 K: max temp and hot zone grow — thermal stress risk story.
4. Change **α**: higher diffusivity = heat spreads faster/deeper.
5. Show **physics residual** staying small — "the model obeys the heat equation, not just the data."
6. Show **PINN vs CFD chart**: same max-temperature curve, milliseconds vs hours.
7. Rotate the 3D blade. Mention the fallback design if asked about reliability.
8. **Inverse tab (the wow moment):** set hidden α, run the solve — the twin
   discovers the material property from 42 noisy readings to <1% error.
9. **Stress tab:** switch Inconel → Ti-6Al-4V at 1600 K; safety factor rises
   but the blade exceeds titanium's service temperature — material tradeoff.
10. **Optimisation tab:** target 1150 K, run — cheapest cooling that keeps
    the blade safe, with the effort-vs-temperature tradeoff curve.
11. **Sensors tab:** show placement + reconstruction RMSE; explain why pure
    interpolation fails and physics-informed learning wins.
12. **Fatigue & RUL tab:** "not just will it survive today — how long will it
    live?" Miner damage bar + RUL in hours/years.
13. **Sensitivity tab:** tornado chart — cooling effectiveness dominates;
    design effort goes where the tornado is longest.
14. **Report tab:** generate + download the engineering report live.

---

## Viva Q&A (likely questions)

1. **What is a PINN?** A neural network whose loss function includes the
   governing PDE. It is penalised for violating physics, so it needs far
   less data than a normal network and cannot predict unphysical results.
2. **How do you compute ∂T/∂t and ∇²T?** Automatic differentiation.
   PyTorch autograd differentiates the network output w.r.t. its inputs
   (x, y, t); calling it twice (`create_graph=True`) gives second derivatives.
3. **What are collocation points?** Random points inside the domain where
   the PDE residual is enforced. No labels needed — physics is the label.
4. **Why tanh and not ReLU?** ReLU's second derivative is zero almost
   everywhere, which would kill the Laplacian term. Tanh is smooth.
5. **What data did you train on?** Only 200 sparse sensor points, plus
   boundary/initial conditions and 4,000 collocation points per epoch.
   That scarcity is the point of the project.
6. **How is this better than CFD?** CFD meshes the geometry and iterates
   for hours per operating point. A trained PINN answers a new query in
   one forward pass (~ms). Trade-off: CFD is more general/accurate;
   PINN wins on speed for repeated queries (digital-twin use).
7. **What PDE did you solve?** The 2D heat equation ∂T/∂t = α∇²T on an
   airfoil-shaped domain, T₀=300 K, leading edge at inlet gas temperature.
8. **What is the physics residual in your dashboard?** RMS of
   ∂T/∂t − α∇²T over the blade, normalised. It audits that predictions
   obey the heat equation even away from sensors.
9. **Forward vs inverse problem?** Forward: given α and BCs, predict T.
   Inverse: given sensor readings, discover unknown α. AeroTwin does both —
   see the Inverse tab and `train.py --inverse` (α as learnable parameter).
10. **How does the inverse problem work?** α is unknown; we simulate/measure
    sparse sensor temperatures, then optimise α (Nelder–Mead; in the PINN,
    α is a learnable parameter trained jointly) until the physics model's
    predictions match the readings. Sharp loss minimum ⇒ identifiable.
11. **How is thermal stress estimated?** Constrained expansion:
    σ = κ·E·a·|T−T_mean|/(1−ν) with κ=0.25 partial constraint, using real
    alloy E, expansion coefficient, Poisson ratio and yield strength.
    Safety factor = yield / peak stress.
12. **What is film cooling / η?** Coolant air is ejected through holes to
    form a protective film; effectiveness η = (T_gas−T_surface)/(T_gas−T_coolant).
    We search η and coolant temperature for minimum compressor-bleed cost
    subject to a max-temperature constraint — a Pareto tradeoff.
13. **Why Fourier features / adaptive weights / curriculum?** MLPs learn low
    frequencies first (spectral bias) — Fourier features expose high
    frequencies for the sharp front. Adaptive weights stop one loss term
    dominating. Curriculum sampling trains the hard region first.
14. **What does the uncertainty band mean?** A 1-σ estimate growing with
    distance from sensors and √time. It tells the engineer where the twin
    is confident and where more sensing/training is needed.
16. **WebSocket vs REST for the live twin?** REST is request-response — the
    client must poll, wasting bandwidth and adding latency. WebSocket is a
    persistent full-duplex channel: the server pushes telemetry at 2 Hz and
    the client sends control messages (inlet temp, anomaly injection) on the
    same connection. We keep a REST snapshot as fallback.
17. **How does anomaly detection work?** Residual = sensor reading − twin
    prediction. A robust z-score against the healthy baseline flags |z|>3.
    The residual *pattern* classifies the cause: sudden step = hot spot,
    slow linear ramp = sensor drift, exponential approach = cooling failure.
18. **Fatigue / Miner's rule?** Basquin σ_a = σ′_f(2N_f)^b gives cycles to
    failure at a stress amplitude; Coffin–Manson adds the plastic strain
    term. Miner's rule sums damage fractions n_i/N_fi over mission blocks;
    failure is predicted at total damage = 1. RUL extrapolates the damage rate.
19. **What does sensitivity analysis tell you?** Which inputs actually drive
    the output. One-at-a-time swings ranked by max-temp change: film-cooling
    η (53%) and inlet temperature (26%) dominate; α barely matters here.
    It tells engineers where to spend design and sensing effort.
20. **Bayesian posterior vs point estimate?** The inverse solve gives one
    best α; Bayes gives the full distribution p(α|data) ∝ likelihood × prior,
    so we can quote a 95% credible interval — how *sure* the twin is, not
    just its best guess. Essential before trusting a discovered property.
21. **Limitations / future work?** 2D, heat equation only (no fluid flow /
    Navier–Stokes, no radiation, no cooling holes). Next: 3D geometry,
    conjugate heat transfer, temperature-derated material curves, DeepXDE, GPU training.

---

## Honest scope note

This is a **2D heat-equation PINN on an airfoil-shaped domain** with a real
training pipeline, a real API and a real 3D dashboard. It is **not** a full
3D Navier–Stokes CFD replacement — that is the stated future work, and
saying so clearly is a strength in review, not a weakness. Benchmark
numbers compare against a fine-grid reference solution; CFD runtime/error
figures are typical order-of-magnitude values, labelled as such in the API.
