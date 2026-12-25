"""Physics-Informed Neural Network for the 2D heat equation (advanced v2).

Network:  T_theta(x, y, t)  -> normalised temperature theta in [0, 1]
          T = T0 + (T_inlet - T0) * theta

Advanced features
-----------------
* Fourier feature embedding: inputs are lifted to sin/cos features at 16
  frequencies before the MLP. Plain MLPs are biased to low frequencies
  ("spectral bias") and struggle with the sharp thermal front near the
  leading edge; Fourier features fix that.
* Adaptive loss weighting: the PDE / BC / IC / data weights are rebalanced
  during training from gradient-norm statistics, so no single term
  dominates and stalls the others (a known PINN failure mode).
* Curriculum collocation sampling: early epochs sample collocation points
  biased towards the leading edge / early times (where the solution is
  hardest); sampling widens to uniform as training progresses.
* Inverse mode: alpha becomes a learnable parameter (log-parameterised),
  so the same network *discovers* the material's thermal diffusivity
  from sparse sensor readings instead of being told it.

Loss = w_pde  * || dT/dt - alpha * laplacian(T) ||^2   (physics)
     + w_bc   * || T(0, y, t) - T_inlet ||^2           (leading edge)
     + w_ic   * || T(x, y, 0) - T0 ||^2                (initial condition)
     + w_data * || T(sensor pts) - T_sensor ||^2       (sparse sensor data)

Derivatives are exact, via PyTorch autograd (create_graph=True).
PyTorch is OPTIONAL (requirements-train.txt); the API falls back to the
analytic solution in physics.py when torch / weights are missing.
"""
import math
import os

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

TRAIN_T_INLET = 1400.0
TRAIN_ALPHA = 0.01
T0 = 300.0
T_MAX = 10.0
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "pinn_weights.pt")

if torch is not None:

    class FourierFeatures(nn.Module):
        """gamma(v) = [sin(2*pi*B v), cos(2*pi*B v)], B ~ N(0, sigma^2)."""

        def __init__(self, in_dim=3, n_freq=16, sigma=3.0, seed=0):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            B = torch.randn(in_dim, n_freq, generator=g) * sigma
            self.register_buffer("B", B)

        def forward(self, x):
            proj = 2 * math.pi * (x @ self.B)
            return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)

    class PINN(nn.Module):
        """Fourier-feature MLP, tanh (smooth -> 2nd derivatives exist).

        inverse=True adds log_alpha as a trainable parameter: the network
        then solves the inverse problem, discovering alpha from data."""

        def __init__(self, hidden=64, layers=4, n_freq=16, inverse=False,
                     alpha_init=0.006):
            super().__init__()
            self.embed = FourierFeatures(3, n_freq)
            in_dim = 3 + 2 * n_freq
            blocks = [nn.Linear(in_dim, hidden), nn.Tanh()]
            for _ in range(layers - 1):
                blocks += [nn.Linear(hidden, hidden), nn.Tanh()]
            blocks += [nn.Linear(hidden, 1)]
            self.net = nn.Sequential(*blocks)
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    nn.init.zeros_(m.bias)
            self.inverse = inverse
            if inverse:
                self.log_alpha = nn.Parameter(
                    torch.tensor(math.log(alpha_init)))

        @property
        def alpha(self):
            if self.inverse:
                return torch.exp(self.log_alpha)
            return TRAIN_ALPHA

        def forward(self, xyt):
            # x, y in [0,1]; t normalised to [0,1] by T_MAX before input.
            return torch.sigmoid(self.net(self.embed(xyt)))  # theta in (0,1)


def pde_residual(model, xyt, alpha=None):
    """dT/dt - alpha*laplacian(T) at collocation points (normalised)."""
    if alpha is None:
        alpha = model.alpha if getattr(model, "inverse", False) else TRAIN_ALPHA
    xyt = xyt.clone().detach().requires_grad_(True)
    theta = model(xyt)
    grads = torch.autograd.grad(
        theta, xyt, grad_outputs=torch.ones_like(theta), create_graph=True
    )[0]
    dtheta_dx, dtheta_dy, dtheta_dt = grads[:, 0:1], grads[:, 1:2], grads[:, 2:3]
    d2_dx2 = torch.autograd.grad(
        dtheta_dx, xyt, grad_outputs=torch.ones_like(dtheta_dx), create_graph=True
    )[0][:, 0:1]
    d2_dy2 = torch.autograd.grad(
        dtheta_dy, xyt, grad_outputs=torch.ones_like(dtheta_dy), create_graph=True
    )[0][:, 1:2]
    return dtheta_dt / T_MAX - alpha * (d2_dx2 + d2_dy2)


def loss_terms(model, batch, alpha=None):
    """Individual (unweighted) loss terms, for adaptive weighting."""
    return {
        "pde": torch.mean(pde_residual(model, batch["collocation"], alpha) ** 2),
        "bc": torch.mean((model(batch["bc"]) - 1.0) ** 2),
        "ic": torch.mean((model(batch["ic"]) - 0.0) ** 2),
        "data": torch.mean(
            (model(batch["sensors"]) - batch["sensor_values"]) ** 2),
    }


DEFAULT_WEIGHTS = {"pde": 1.0, "bc": 10.0, "ic": 10.0, "data": 5.0}


def compute_loss(model, batch, alpha=None, weights=None, **legacy):
    """Total loss. `weights` dict overrides DEFAULT_WEIGHTS; legacy kwargs
    w_pde/w_bc/w_ic/w_data still accepted for backwards compatibility."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    for k in ("pde", "bc", "ic", "data"):
        if f"w_{k}" in legacy:
            w[k] = legacy[f"w_{k}"]
    terms = loss_terms(model, batch, alpha)
    total = sum(w[k] * terms[k] for k in terms)
    return total, {k: float(v.detach()) for k, v in terms.items()}


class AdaptiveWeights:
    """Rebalance loss weights so gradient magnitudes stay comparable.

    Every `every` steps, weights move (EMA) towards
    mean_grad_norm / term_grad_norm, clamped to [0.1, 100]."""

    def __init__(self, init=None, every=100, momentum=0.9):
        self.weights = dict(init or DEFAULT_WEIGHTS)
        self.every, self.momentum = every, momentum
        self.step_count = 0

    def maybe_update(self, model, terms):
        self.step_count += 1
        if self.step_count % self.every != 0:
            return self.weights
        params = [p for p in model.parameters() if p.requires_grad]
        norms = {}
        for name, term in terms.items():
            grads = torch.autograd.grad(term, params, retain_graph=True,
                                        allow_unused=True)
            sq = sum(float((g ** 2).sum()) for g in grads if g is not None)
            norms[name] = math.sqrt(sq) + 1e-12
        mean_norm = sum(norms.values()) / len(norms)
        for name in self.weights:
            target = max(0.1, min(100.0, mean_norm / norms[name]))
            self.weights[name] = (self.momentum * self.weights[name]
                                  + (1 - self.momentum) * target)
        return self.weights


def curriculum_collocation(n, progress, rng, blade_mask_fn):
    """Collocation points with a curriculum: progress 0 -> biased to the
    hard region (leading edge, early time); progress 1 -> uniform."""
    import numpy as np
    pts = []
    bias = 1.0 - progress          # 1 at start, 0 at end
    while len(pts) < n:
        cand = rng.random((n * 2, 3))
        # pull x towards 0 and t towards 0 early in training
        cand[:, 0] = cand[:, 0] ** (1.0 + 1.5 * bias)
        cand[:, 2] = cand[:, 2] ** (1.0 + bias)
        mask, _, _ = blade_mask_fn(cand[:, 0], cand[:, 1])
        pts.extend(cand[mask].tolist())
    return np.array(pts[:n], dtype="float32")


def load_model():
    """Return a trained PINN in eval mode, or None if unavailable."""
    if torch is None or not os.path.exists(WEIGHTS_PATH):
        return None
    model = PINN()
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    # tolerate weights saved from inverse mode (extra log_alpha)
    state = {k: v for k, v in state.items() if k != "log_alpha"}
    model.load_state_dict(state)
    model.eval()
    return model


def pinn_predict_grid(model, t, t_inlet, nx=64, ny=40):
    """Evaluate the PINN on the blade grid; returns (T, mask, xs, ys)."""
    import numpy as np
    from physics import blade_mask

    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(xs, ys)
    mask, _, _ = blade_mask(X, Y)
    pts = np.stack([X.ravel(), Y.ravel(),
                    np.full(X.size, t / T_MAX)], axis=1).astype("float32")
    with torch.no_grad():
        theta = model(torch.from_numpy(pts)).numpy().reshape(X.shape)
    T = T0 + (t_inlet - T0) * np.clip(theta, 0, 1)
    return T, mask, xs, ys
