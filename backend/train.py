"""Train the AeroTwin PINN and save weights to pinn_weights.pt.

Usage:
    pip install -r requirements-train.txt
    python train.py [--epochs 4000] [--inverse]

--inverse: alpha is NOT given to the network; it is a learnable parameter
           discovered from the 200 sensor readings (true alpha=0.01).
           Training uses Fourier features, adaptive loss weighting and
           curriculum collocation sampling (see pinn.py).

Training data is deliberately tiny: 200 sparse "sensor" readings sampled
from the analytic reference solution, mimicking scarce real sensor data.
The physics loss does the heavy lifting everywhere else.
"""
import argparse
import numpy as np
import torch

from physics import analytic_temperature, blade_mask, T0
from pinn import (AdaptiveWeights, PINN, compute_loss, curriculum_collocation,
                  loss_terms, TRAIN_ALPHA, TRAIN_T_INLET, T_MAX, WEIGHTS_PATH)

rng = np.random.default_rng(42)


def sample_in_blade(n):
    pts = []
    while len(pts) < n:
        cand = rng.random((n * 2, 2))
        mask, _, _ = blade_mask(cand[:, 0], cand[:, 1])
        pts.extend(cand[mask].tolist())
    return np.array(pts[:n], dtype="float32")


def make_batch(n_col=4000, n_bc=400, n_ic=400, n_sensors=200, progress=1.0):
    # curriculum: early epochs concentrate collocation points near the
    # leading edge / early times where the thermal front is sharpest
    collocation = curriculum_collocation(n_col, progress, rng, blade_mask)

    bc_xy = np.zeros((n_bc, 2), dtype="float32")            # x = 0 leading edge
    bc_xy[:, 1] = 0.5 + rng.normal(0, 0.01, n_bc)           # near camber line
    bc = np.hstack([bc_xy, rng.random((n_bc, 1)).astype("float32")])

    ic = np.hstack([sample_in_blade(n_ic),
                    np.zeros((n_ic, 1), dtype="float32")])  # t = 0

    s_xy = sample_in_blade(n_sensors)
    s_t = rng.random(n_sensors).astype("float32") * T_MAX
    sensor_vals = []
    for (x, y), tt in zip(s_xy, s_t):
        T, _ = analytic_temperature(np.array([[x]]), np.array([[y]]),
                                    float(tt), TRAIN_T_INLET, TRAIN_ALPHA)
        sensor_vals.append((T[0, 0] - T0) / (TRAIN_T_INLET - T0))
    sensors = np.hstack([s_xy, (s_t / T_MAX).reshape(-1, 1)])

    to_t = lambda a: torch.from_numpy(np.asarray(a, dtype="float32"))
    return {
        "collocation": to_t(collocation),
        "bc": to_t(bc),
        "ic": to_t(ic),
        "sensors": to_t(sensors),
        "sensor_values": to_t(np.array(sensor_vals).reshape(-1, 1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--inverse", action="store_true",
                    help="discover alpha from sensor data instead of fixing it")
    args = ap.parse_args()

    torch.manual_seed(42)
    model = PINN(hidden=64, layers=4, inverse=args.inverse)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    weighter = AdaptiveWeights()
    for epoch in range(1, args.epochs + 1):
        progress = epoch / args.epochs
        batch = make_batch(progress=progress)   # curriculum sampling
        terms = loss_terms(model, batch)
        weights = weighter.maybe_update(model, terms)  # adaptive weights
        loss = sum(weights[k] * terms[k] for k in terms)
        parts = {k: float(v.detach()) for k, v in terms.items()}
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 250 == 0 or epoch == 1:
            print(f"epoch {epoch:5d}  loss {float(loss):.6f}  "
                  f"pde {parts['pde']:.6f}  bc {parts['bc']:.6f}  "
                  f"ic {parts['ic']:.6f}  data {parts['data']:.6f}"
                  + (f"  alpha {float(model.alpha.detach()):.5f}"
                     f" (true {TRAIN_ALPHA})" if args.inverse else ""))

    # Optional L-BFGS polish (standard PINN practice).
    batch = make_batch(n_col=8000)
    lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=300,
                              history_size=50, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss, _ = compute_loss(model, batch)
        loss.backward()
        return loss

    lbfgs.step(closure)
    loss, parts = compute_loss(model, batch)
    print(f"final loss {float(loss):.6f}  parts {parts}")
    if args.inverse:
        est = float(model.alpha.detach())
        print(f"INVERSE RESULT: discovered alpha = {est:.5f} "
              f"(true {TRAIN_ALPHA}, error {abs(est-TRAIN_ALPHA)/TRAIN_ALPHA*100:.1f}%)")

    torch.save(model.state_dict(), WEIGHTS_PATH)
    print(f"saved weights -> {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
