from __future__ import annotations

import csv
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# Reproducibility and output paths
# ============================================================

SEED = 7
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_default_dtype(torch.float64)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if DEVICE.type == "cuda":
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Using device: {DEVICE}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
else:
    print("Using device: CPU")

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = Path("./vdp_results") / f"run_{TIMESTAMP}"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

REPORT = OUT / f"vdp_validation_report_{TIMESTAMP}.pdf"
CSV = OUT / f"vdp_metrics_table_{TIMESTAMP}.csv"
TXT = OUT / f"vdp_summary_{TIMESTAMP}.txt"
MODEL_PATH = OUT / f"vdp_param_modulated_resnode_{TIMESTAMP}.pt"


# ============================================================
# 1. Plot style
# ============================================================

def style_axis(ax, xlabel=None, ylabel=None, title=None):
    ax.tick_params(
        axis="both",
        direction="out",
        colors="black",
        labelcolor="black"
    )

    ax.spines["bottom"].set_color("black")
    ax.spines["left"].set_color("black")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(True, alpha=0.25)

    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=11)

    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=11)

    if title is not None:
        ax.set_title(title, fontsize=11)


def save_fig(fig, name, pdf=None):
    """
    Save individual figures only as PDF.
    PNG output is intentionally removed.
    """

    fig.tight_layout()
    fig.savefig(FIG / f"{name}_{TIMESTAMP}.pdf", bbox_inches="tight")

    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")


# ============================================================
# 2. Reference Van der Pol system
# ============================================================

def vdp_rhs(x, mu, u=0.0, d=0.0):
    """
    Controlled disturbed Van der Pol oscillator:

        dx1/dt = x2
        dx2/dt = mu(1 - x1^2)x2 - x1 + u + d(t)
    """

    x1, x2 = x

    dx1 = x2
    dx2 = mu * (1.0 - x1 * x1) * x2 - x1 + u + d

    return np.array([dx1, dx2], dtype=float)


def vdp_A(x, mu):
    """
    Jacobian A = df/dx of the true Van der Pol vector field.
    """

    x1, x2 = x

    return np.array(
        [
            [0.0, 1.0],
            [-2.0 * mu * x1 * x2 - 1.0, mu * (1.0 - x1 * x1)]
        ],
        dtype=float
    )


def vdp_B():
    """
    True input matrix G = [0, 1]^T.
    """

    return np.array([[0.0], [1.0]], dtype=float)


def u_sig(t, amp=0.0, freq=1.0, phase=0.0):
    """
    Control input signal.
    For autonomous limit-cycle tests, amp = 0.
    """

    return amp * math.sin(freq * t + phase)


def d_sig(t, amp=0.15):
    """
    Bounded disturbance signal.
    """

    return amp * math.sin(2.7 * t) + 0.5 * amp * math.sin(5.1 * t + 0.3)


def rk4_np(f: Callable, x, t, dt):
 

    k1 = f(x, t)
    k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(x + dt * k3, t + dt)

    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def simulate_true(
    mu,
    x0,
    t,
    amp=0.0,
    freq=1.0,
    phase=0.0,
    disturbed=False
):
    """
    Simulate the true Van der Pol oscillator.
    """

    x = np.zeros((len(t), 2))
    u = np.zeros(len(t))

    x[0] = x0

    for k in range(len(t) - 1):

        def f(xx, tt):
            return vdp_rhs(
                xx,
                mu,
                u_sig(tt, amp, freq, phase),
                d_sig(tt) if disturbed else 0.0
            )

        dt = float(t[k + 1] - t[k])
        x[k + 1] = rk4_np(f, x[k], float(t[k]), dt)
        u[k] = u_sig(float(t[k]), amp, freq, phase)

    u[-1] = u_sig(float(t[-1]), amp, freq, phase)

    return x, u


# ============================================================
# 3. Parameter Controlled Neural ODE
# ============================================================

class ParameterModulatedResidualBlock(nn.Module):
    """
    Parameter-modulated residual block.

    The hidden state z is updated as:

        z_next = tanh(z + (1 + gamma(mu)) * h(z) + beta(mu))

    where gamma(mu) and beta(mu) are learned from the operating parameter mu.
    """

    def __init__(self, hidden_dim):
        super().__init__()

        self.hidden_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.modulation_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2 * hidden_dim)
        )

        self.activation = nn.Tanh()

    def forward(self, z, mu_norm):
        """
        z       : [batch, hidden_dim]
        mu_norm : [batch, 1]
        """

        h = self.hidden_net(z)

        gamma_beta = self.modulation_net(mu_norm)
        gamma, beta = torch.chunk(gamma_beta, chunks=2, dim=-1)

        # Bounded modulation improves numerical stability.
        gamma = 0.1 * torch.tanh(gamma)
        beta = 0.1 * torch.tanh(beta)

        z_next = z + (1.0 + gamma) * h + beta

        return self.activation(z_next)


class ParameterModulatedResidualNetwork(nn.Module):
    """
    Parameter-modulated residual network used for f_theta and G_theta.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim=128,
        num_blocks=3
    ):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh()
        )

        self.blocks = nn.ModuleList(
            [
                ParameterModulatedResidualBlock(hidden_dim)
                for _ in range(num_blocks)
            ]
        )

        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, inp, mu_norm):
        """
        inp     : [batch, input_dim]
        mu_norm : [batch, 1]
        """

        z = self.input_layer(inp)

        for block in self.blocks:
            z = block(z, mu_norm)

        return self.output_layer(z)


class ControlledNeuralODE(nn.Module):
    """
    Parameter-Modulated Residual Controlled Neural ODE:

        dx_theta/dt = f_theta(x, mu, t) + G_theta(x, mu, t)u

    Both f_theta and G_theta are parameter-modulated residual networks.
    """

    def __init__(
        self,
        state_dim=2,
        control_dim=1,
        hidden_dim=128,
        num_blocks=3,
        mu_scale=2.25,
        time_scale=25.0
    ):
        super().__init__()

        self.state_dim = state_dim
        self.control_dim = control_dim
        self.mu_scale = mu_scale
        self.time_scale = time_scale

        input_dim = state_dim + 1 + 1  # x + normalized mu + normalized time

        self.f_theta = ParameterModulatedResidualNetwork(
            input_dim=input_dim,
            output_dim=state_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks
        )

        self.G_theta = ParameterModulatedResidualNetwork(
            input_dim=input_dim,
            output_dim=state_dim * control_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks
        )

    def forward(self, x, mu, time, u):
        """
        x    : [batch, 2]
        mu   : [batch, 1]
        time : [batch, 1]
        u    : [batch, 1]

        returns dx/dt : [batch, 2]
        """

        mu_norm = mu / self.mu_scale
        time_norm = time / self.time_scale

        inp = torch.cat([x, mu_norm, time_norm], dim=-1)

        f_val = self.f_theta(inp, mu_norm)

        G_val = self.G_theta(inp, mu_norm)
        G_val = G_val.view(-1, self.state_dim, self.control_dim)

        u_val = u.view(-1, self.control_dim, 1)
        Gu = torch.bmm(G_val, u_val).squeeze(-1)

        return f_val + Gu


def true_derivative_batch(x, mu, u):
    """
    True derivative data for training.

    x  : [N, 2]
    mu : [N, 1]
    u  : [N, 1]
    """

    x1 = x[:, 0:1]
    x2 = x[:, 1:2]

    dx1 = x2
    dx2 = mu * (1.0 - x1 * x1) * x2 - x1 + u

    return torch.cat([dx1, dx2], dim=-1)


def make_mu_split():
    """
    Create 1000 mu samples from [0, 2.25].

    Mixed sampling:
        70% uniformly from [0.0, 2.25]
        30% densely from [2.0, 2.25]

    Then split:
        80% training
        20% validation

    Unseen extrapolation values are outside 2.25.
    """

    rng = np.random.default_rng(SEED)

    n_total = 1000
    n_uniform = 700
    n_boundary = 300

    mu_uniform = rng.uniform(0.0, 2.25, size=n_uniform)
    mu_boundary = rng.uniform(2.0, 2.25, size=n_boundary)

    mu_all = np.concatenate([mu_uniform, mu_boundary])
    rng.shuffle(mu_all)

    n_train_mu = int(0.8 * n_total)

    mu_train_values = mu_all[:n_train_mu]
    mu_val_values = mu_all[n_train_mu:]

    mu_test_values = np.array([2.35, 2.45, 2.55])

    return mu_train_values, mu_val_values, mu_test_values


def fit_model(mu_train_values, mu_val_values):
    """
    Train f_theta and G_theta using sampled derivative data.

    Architecture:
        Parameter-Modulated Residual Controlled Neural ODE

    Training parameter sampling:
        70% from [0.0, 2.25]
        30% from [2.0, 2.25]

    Validation uses the remaining 20% values.
    """

    model = ControlledNeuralODE(
        state_dim=2,
        control_dim=1,
        hidden_dim=128,
        num_blocks=3,
        mu_scale=2.25,
        time_scale=25.0
    ).to(DEVICE)

    n_train = 18000
    n_val = 3000

    x_train_np = np.random.uniform([-3.0, -5.0], [3.0, 5.0], size=(n_train, 2))
    mu_train_np = np.random.choice(mu_train_values, size=(n_train, 1))
    u_train_np = np.random.uniform(-0.5, 0.5, size=(n_train, 1))
    time_train_np = np.random.uniform(0.0, 25.0, size=(n_train, 1))

    X = torch.tensor(x_train_np, dtype=torch.float64, device=DEVICE)
    MU = torch.tensor(mu_train_np, dtype=torch.float64, device=DEVICE)
    U = torch.tensor(u_train_np, dtype=torch.float64, device=DEVICE)
    TIME = torch.tensor(time_train_np, dtype=torch.float64, device=DEVICE)

    Y = true_derivative_batch(X, MU, U)

    x_val_np = np.random.uniform([-3.0, -5.0], [3.0, 5.0], size=(n_val, 2))
    mu_val_np = np.random.choice(mu_val_values, size=(n_val, 1))
    u_val_np = np.random.uniform(-0.5, 0.5, size=(n_val, 1))
    time_val_np = np.random.uniform(0.0, 25.0, size=(n_val, 1))

    XV = torch.tensor(x_val_np, dtype=torch.float64, device=DEVICE)
    MUV = torch.tensor(mu_val_np, dtype=torch.float64, device=DEVICE)
    UV = torch.tensor(u_val_np, dtype=torch.float64, device=DEVICE)
    TIMEV = torch.tensor(time_val_np, dtype=torch.float64, device=DEVICE)

    YV = true_derivative_batch(XV, MUV, UV)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-6
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5000,
        gamma=0.5
    )

    epochs = 25000
    batch_size = 512

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=DEVICE)

        xb = X[idx]
        mub = MU[idx]
        ub = U[idx]
        tb = TIME[idx]
        yb = Y[idx]

        pred = model(xb, mub, tb, ub)
        loss = torch.mean((pred - yb) ** 2)

        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping improves stability for residual architectures.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()
        scheduler.step()

        if epoch % 1000 == 0 or epoch == 1:
            with torch.no_grad():
                val_pred = model(XV, MUV, TIMEV, UV)
                val_loss = torch.mean((val_pred - YV) ** 2)

            val_loss_value = float(val_loss.detach().cpu().item())

            if val_loss_value < best_val_loss:
                best_val_loss = val_loss_value
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            print(
                f"Epoch {epoch:6d} | "
                f"train loss = {loss.item():.4e} | "
                f"val loss = {val_loss.item():.4e} | "
                f"lr = {optimizer.param_groups[0]['lr']:.2e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(DEVICE)

    with torch.no_grad():
        train_mse = torch.mean((model(X, MU, TIME, U) - Y) ** 2)
        val_mse = torch.mean((model(XV, MUV, TIMEV, UV) - YV) ** 2)

    torch.save(
        {
            "timestamp": TIMESTAMP,
            "model_state_dict": model.state_dict(),
            "train_mse": float(train_mse.detach().cpu().item()),
            "val_mse": float(val_mse.detach().cpu().item()),
            "best_val_loss": best_val_loss,
            "architecture": "Parameter-Modulated Residual Controlled Neural ODE",
            "hidden_dim": 128,
            "num_blocks": 3,
        },
        MODEL_PATH
    )

    return (
        model,
        float(train_mse.detach().cpu().item()),
        float(val_mse.detach().cpu().item()),
        best_val_loss
    )


def rk4_model(model, x, mu, time0, time1, u0, u1, dt):
    """
    One RK4 step for the learned controlled Neural ODE.
    """

    timem = 0.5 * (time0 + time1)
    um = 0.5 * (u0 + u1)

    k1 = model(x, mu, time0, u0)
    k2 = model(x + 0.5 * dt * k1, mu, timem, um)
    k3 = model(x + 0.5 * dt * k2, mu, timem, um)
    k4 = model(x + dt * k3, mu, time1, u1)

    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def simulate_model(
    model,
    mu,
    x0,
    t,
    amp=0.0,
    freq=1.0,
    phase=0.0,
    disturbed=False
):
    """
    Simulate the learned controlled Neural ODE.
    """

    xout = np.zeros((len(t), 2))
    uout = np.zeros(len(t))

    xout[0] = x0

    x = torch.tensor(x0.reshape(1, 2), dtype=torch.float64, device=DEVICE)
    mt = torch.tensor([[mu]], dtype=torch.float64, device=DEVICE)

    with torch.no_grad():

        for k in range(len(t) - 1):
            dt = float(t[k + 1] - t[k])

            u0 = u_sig(float(t[k]), amp, freq, phase)
            u1 = u_sig(float(t[k + 1]), amp, freq, phase)

            time0 = torch.tensor([[float(t[k])]], dtype=torch.float64, device=DEVICE)
            time1 = torch.tensor([[float(t[k + 1])]], dtype=torch.float64, device=DEVICE)

            u0_t = torch.tensor([[u0]], dtype=torch.float64, device=DEVICE)
            u1_t = torch.tensor([[u1]], dtype=torch.float64, device=DEVICE)

            x = rk4_model(model, x, mt, time0, time1, u0_t, u1_t, dt)

            if disturbed:
                x = x + torch.tensor(
                    [[0.0, dt * d_sig(float(t[k]))]],
                    dtype=torch.float64,
                    device=DEVICE
                )

            xout[k + 1] = x.detach().cpu().numpy()[0]
            uout[k] = u0

    uout[-1] = u_sig(float(t[-1]), amp, freq, phase)

    return xout, uout


# ============================================================
# 4. Metrics
# ============================================================

def peaks(y, min_dist=10):
    """
    Simple peak detector for period estimation.
    """

    out = []
    last = -10**9

    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] > y[i + 1] and i - last >= min_dist:
            out.append(i)
            last = i

    return np.array(out)


def lc_metrics(t, x):
    """
    Estimate limit-cycle period and amplitude using the second half
    of the trajectory.
    """

    s = len(t) // 2

    tt = t[s:]
    y = x[s:, 0]

    min_dist = max(4, int(1.0 / (t[1] - t[0])))
    p = peaks(y, min_dist=min_dist)

    if len(p) >= 2:
        T = float(np.mean(np.diff(tt[p])))
    else:
        T = np.nan

    A = float(np.max(y) - np.min(y))

    return T, A


def model_jac(model, x_np, mu, time_value=0.0, u_value=0.0):
    """
    Compute learned A = dF_theta/dx and B = dF_theta/du
    using PyTorch automatic differentiation.
    """

    x = torch.tensor(
        x_np.reshape(1, 2),
        dtype=torch.float64,
        device=DEVICE,
        requires_grad=True
    )

    mt = torch.tensor([[mu]], dtype=torch.float64, device=DEVICE)
    tt = torch.tensor([[time_value]], dtype=torch.float64, device=DEVICE)
    ut = torch.tensor(
        [[u_value]],
        dtype=torch.float64,
        device=DEVICE,
        requires_grad=True
    )

    y = model(x, mt, tt, ut)

    A = []
    B = []

    for i in range(2):
        gx, gu = torch.autograd.grad(
            y[0, i],
            (x, ut),
            retain_graph=True
        )

        A.append(gx.detach().cpu().numpy()[0])
        B.append(gu.detach().cpu().numpy()[0])

    return np.vstack(A), np.vstack(B)


def gramians(model, xtraj, mu, t_window, reference=True):
    """
    Compute local controllability and observability Gramians along a trajectory.

    Local LTV model:
        delta_dot{x} = A(t) delta{x} + B(t) delta{u}
        delta{y} = C(t) delta{x}

    Output:
        y = x1, so C = [1, 0].
    """

    dt = float(t_window[1] - t_window[0])

    F = [np.eye(2)]
    A_list = []
    B_list = []

    for k in range(len(t_window)):
        tk = float(t_window[k])

        if reference:
            A = vdp_A(xtraj[k], mu)
            B = vdp_B()
        else:
            A, B = model_jac(model, xtraj[k], mu, tk, 0.0)

        A_list.append(A)
        B_list.append(B)

        if k < len(t_window) - 1:
            F_next = (np.eye(2) + dt * A) @ F[-1]
            F.append(F_next)

    Ff = F[-1]
    C = np.array([[1.0, 0.0]])

    Wc = np.zeros((2, 2))
    Wo = np.zeros((2, 2))

    for k in range(len(t_window)):
        Phi = Ff @ np.linalg.pinv(F[k])
        B = B_list[k]

        Wc += Phi @ B @ B.T @ Phi.T * dt
        Wo += F[k].T @ C.T @ C @ F[k] * dt

    Wc = 0.5 * (Wc + Wc.T)
    Wo = 0.5 * (Wo + Wo.T)

    metrics = {
        "lambda_min_Wc": float(np.min(np.linalg.eigvalsh(Wc))),
        "lambda_min_Wo": float(np.min(np.linalg.eigvalsh(Wo))),
        "cond_Wc": float(np.linalg.cond(Wc + 1e-10 * np.eye(2))),
        "cond_Wo": float(np.linalg.cond(Wo + 1e-10 * np.eye(2))),
    }

    return Wc, Wo, metrics


def lift(X):
    """
    Polynomial lifting used only for Koopman residual evaluation.
    This does not make the Neural ODE polynomial.
    """

    x1 = X[:, 0]
    x2 = X[:, 1]

    return np.vstack(
        [
            x1,
            x2,
            x1 * x1,
            x1 * x2,
            x2 * x2,
            np.ones_like(x1)
        ]
    )


def koop_res(X, U, dt, ridge=1e-6):
    """
    EDMD-style normalized Koopman residual:

        r_K = ||Zdot - K Omega||_F / ||Zdot||_F
    """

    Zall = lift(X)

    Z = Zall[:, :-1]
    Zn = Zall[:, 1:]
    Zd = (Zn - Z) / dt

    Om = np.vstack(
        [
            Z,
            Z * U[:-1].reshape(1, -1)
        ]
    )

    K = Zd @ Om.T @ np.linalg.inv(Om @ Om.T + ridge * np.eye(Om.shape[0]))

    residual = np.linalg.norm(Zd - K @ Om, "fro") / (
        np.linalg.norm(Zd, "fro") + 1e-12
    )

    return float(residual)


# ============================================================
# 5. Main experiment
# ============================================================

def main():

    print(f"\nTimestamp: {TIMESTAMP}")
    print(f"Results folder: {OUT}")

    mu_train_values, mu_val_values, mu_test_values = make_mu_split()

    print("\nParameter setup:")
    print("  mu sampling: 70% uniform from [0.0, 2.25]")
    print("  mu sampling: 30% boundary-focused from [2.0, 2.25]")
    print(f"  total mu samples: {len(mu_train_values) + len(mu_val_values)}")
    print(f"  train mu samples: {len(mu_train_values)}")
    print(f"  validation mu samples: {len(mu_val_values)}")
    print(f"  unseen extrapolation mu values: {mu_test_values.tolist()}")

    model, train_mse, val_mse, best_val_loss = fit_model(
        mu_train_values,
        mu_val_values
    )

    # Total simulation time is 25 seconds.
    t = np.arange(0.0, 25.0 + 1e-12, 0.05)
    dt = float(t[1] - t[0])
    x0 = np.array([2.2, 0.0])

    INSIDE_MU = 1.80
    UNSEEN_MU = 2.35

    mu_grid = np.array(
        [
            0.00, 0.25, 0.50, 0.75, 1.00,
            1.25, 1.50, 1.80, 2.00, 2.25,
            2.35, 2.45, 2.55
        ],
        dtype=float
    )

    rows = []

    for mu in mu_grid:

        xr, ur = simulate_true(mu, x0, t)
        xt, ut = simulate_model(model, mu, x0, t)
        xtd, _ = simulate_model(model, mu, x0, t, disturbed=True)

        Tr, Ar = lc_metrics(t, xr)
        Tt, At = lc_metrics(t, xt)

        # Local Gramian analysis after transient

        i0 = int(12.5 / dt)
        nwin = 180

        tw = t[i0:i0 + nwin]

        Wcr, Wor, gmr = gramians(None, xr[i0:i0 + nwin], mu, tw, reference=True)
        Wct, Wot, gmt = gramians(model, xt[i0:i0 + nwin], mu, tw, reference=False)
        Wcd, Wod, _ = gramians(model, xtd[i0:i0 + nwin], mu, tw, reference=False)

        Aref = vdp_A(np.array([0.0, 0.0]), mu)
        Ath, _ = model_jac(model, np.array([0.0, 0.0]), mu, 0.0, 0.0)

        if mu <= 2.25:
            split = "inside_train_val_range"
        else:
            split = "unseen_extrapolation"

        row = {
            "timestamp": TIMESTAMP,
            "mu": mu,
            "split": split,

            "trajectory_mse": float(np.mean((xr - xt) ** 2)),

            "period_true": Tr,
            "period_learned": Tt,
            "period_error_eT": abs(Tr - Tt),

            "amplitude_true": Ar,
            "amplitude_learned": At,
            "amplitude_error_eA": abs(Ar - At),

            "eWc_fro": float(np.linalg.norm(Wcr - Wct, "fro")),
            "eWo_fro": float(np.linalg.norm(Wor - Wot, "fro")),

            "lambda_min_Wc_ref": gmr["lambda_min_Wc"],
            "lambda_min_Wc_theta": gmt["lambda_min_Wc"],

            "lambda_min_Wo_ref": gmr["lambda_min_Wo"],
            "lambda_min_Wo_theta": gmt["lambda_min_Wo"],

            "cond_Wc_ref": gmr["cond_Wc"],
            "cond_Wc_theta": gmt["cond_Wc"],

            "cond_Wo_ref": gmr["cond_Wo"],
            "cond_Wo_theta": gmt["cond_Wo"],

            "delta_Wc": float(np.linalg.norm(Wcd - Wct, "fro")),
            "delta_Wo": float(np.linalg.norm(Wod - Wot, "fro")),

            "robustness_error": float(np.mean((xtd - xt) ** 2)),

            "stability_true_max_real": float(
                np.max(np.real(np.linalg.eigvals(Aref)))
            ),
            "stability_theta_max_real": float(
                np.max(np.real(np.linalg.eigvals(Ath)))
            ),

            "koopman_residual_ref": koop_res(xr, ur, dt),
            "koopman_residual_theta": koop_res(xt, ut, dt),
        }

        rows.append(row)

    # --------------------------------------------------------
    # Save CSV table
    # --------------------------------------------------------

    with open(CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    def get(key):
        return np.array([float(r[key]) for r in rows])

    mus = get("mu")

    unseen = [r for r in rows if r["split"] == "unseen_extrapolation"]
    inside_range = [r for r in rows if r["split"] == "inside_train_val_range"]

    def mean_std(data_rows, key):
        v = np.array([float(r[key]) for r in data_rows])
        return np.nanmean(v), np.nanstd(v)

    summary = [
        "Van der Pol Neural ODE validation summary\n",
        "\n",
        f"Timestamp: {TIMESTAMP}\n",
        f"Results folder: {OUT}\n",
        "\n",
        "Model: Parameter-Modulated Residual Controlled Neural ODE.\n",
        "Learned form: xdot_theta = f_theta(x, mu, t) + G_theta(x, mu, t)u.\n",
        "Architecture: f_theta and G_theta use parameter-modulated residual blocks.\n",
        "The operating parameter mu modulates hidden features using learned scale and shift functions.\n",
        "\n",
        "Parameter sampling:\n",
        "- 1000 mu samples are generated from mu in [0, 2.25].\n",
        "- 70% are sampled uniformly from [0, 2.25].\n",
        "- 30% are sampled densely near the boundary [2.0, 2.25].\n",
        "- 80% of the total samples are used for training.\n",
        "- 20% of the total samples are used for validation.\n",
        "- Unseen extrapolation uses mu values outside 2.25.\n",
        "\n",
        f"Number of train mu samples: {len(mu_train_values)}\n",
        f"Number of validation mu samples: {len(mu_val_values)}\n",
        f"Unseen extrapolation mu values: {mu_test_values.tolist()}\n",
        f"Main plotted unseen extrapolation mu: {UNSEEN_MU}\n",
        "\n",
        "Total simulation time: 25 seconds\n",
        f"Epochs: 25000\n",
        f"Derivative train MSE: {train_mse:.4e}\n",
        f"Derivative validation MSE: {val_mse:.4e}\n",
        f"Best validation loss: {best_val_loss:.4e}\n",
        f"Saved model: {MODEL_PATH}\n",
        "\n",
        "Inside-range metrics mean +/- std:\n",
    ]

    for key, name in [
        ("trajectory_mse", "Trajectory MSE"),
        ("period_error_eT", "Period error e_T"),
        ("amplitude_error_eA", "Amplitude error e_A"),
        ("eWc_fro", "Controllability Gramian error e_Wc"),
        ("eWo_fro", "Observability Gramian error e_Wo"),
        ("robustness_error", "Robustness error"),
        ("delta_Wc", "Disturbance-induced Delta Wc"),
        ("delta_Wo", "Disturbance-induced Delta Wo"),
        ("koopman_residual_theta", "Koopman residual"),
    ]:
        m, s = mean_std(inside_range, key)
        summary.append(f"- {name}: {m:.4e} +/- {s:.4e}\n")

    summary.append("\nUnseen-extrapolation metrics mean +/- std:\n")

    for key, name in [
        ("trajectory_mse", "Trajectory MSE"),
        ("period_error_eT", "Period error e_T"),
        ("amplitude_error_eA", "Amplitude error e_A"),
        ("eWc_fro", "Controllability Gramian error e_Wc"),
        ("eWo_fro", "Observability Gramian error e_Wo"),
        ("robustness_error", "Robustness error"),
        ("delta_Wc", "Disturbance-induced Delta Wc"),
        ("delta_Wo", "Disturbance-induced Delta Wo"),
        ("koopman_residual_theta", "Koopman residual"),
    ]:
        m, s = mean_std(unseen, key)
        summary.append(f"- {name}: {m:.4e} +/- {s:.4e}\n")

    summary += [
        "\n",
        "Honest limitations:\n",
        "- This implementation uses neural networks for f_theta and G_theta.\n",
        "- The model is trained using derivative samples from the reference system.\n",
        "- The training and validation parameter values lie within mu in [0, 2.25].\n",
        "- The unseen test values are extrapolation points outside the training range.\n",
        "- Gramians are local and trajectory-dependent.\n",
        "- The Gramian results do not prove global controllability or global observability.\n",
        "- The Koopman residual uses polynomial lifting only for evaluation.\n",
        "\n",
        "Main interpretation:\n",
        "The Van der Pol example validates whether the learned controlled Neural ODE\n",
        "can reproduce parameter-dependent limit-cycle dynamics while preserving\n",
        "local controllability, observability, Koopman, and robustness indicators.\n",
    ]

    TXT.write_text("".join(summary))

    # --------------------------------------------------------
    # Example trajectories for report figures
    # --------------------------------------------------------

    xri, _ = simulate_true(INSIDE_MU, x0, t)
    xti, _ = simulate_model(model, INSIDE_MU, x0, t)

    xru, _ = simulate_true(UNSEEN_MU, x0, t)
    xtu, _ = simulate_model(model, UNSEEN_MU, x0, t)
    xtud, _ = simulate_model(model, UNSEEN_MU, x0, t, disturbed=True)

    s = len(t) // 2

    # --------------------------------------------------------
    # Save PDF report and figures
    # --------------------------------------------------------

    with PdfPages(REPORT) as pdf:

        # Cover page
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(
            0.08,
            0.94,
            "Van der Pol Neural ODE Validation Report",
            fontsize=18,
            weight="bold"
        )

        y = 0.88
        for line in summary:
            if y < 0.08:
                break
            fig.text(0.08, y, line.strip(), fontsize=9)
            y -= 0.032

        plt.axis("off")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Figure 1: Steady-state limit cycle
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(
            xri[s:, 0],
            xri[s:, 1],
            label=fr"Reference inside range $\mu={INSIDE_MU}$"
        )

        ax.plot(
            xti[s:, 0],
            xti[s:, 1],
            "--",
            label=fr"Learned inside range $\mu={INSIDE_MU}$"
        )

        ax.plot(
            xru[s:, 0],
            xru[s:, 1],
            label=fr"Reference unseen $\mu={UNSEEN_MU}$"
        )

        ax.plot(
            xtu[s:, 0],
            xtu[s:, 1],
            "--",
            label=fr"Learned unseen $\mu={UNSEEN_MU}$"
        )

        style_axis(
            ax,
            xlabel=r"$x_1$",
            ylabel=r"$x_2$",
            title="Steady-state limit cycle"
        )

        ax.legend(frameon=False, fontsize=8)
        save_fig(fig, "vdp_limit_cycle_inside_unseen", pdf)
        plt.close(fig)

        # Figure 2: Full phase portrait with transient
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(
            xri[:, 0],
            xri[:, 1],
            label=fr"Reference inside range $\mu={INSIDE_MU}$"
        )

        ax.plot(
            xti[:, 0],
            xti[:, 1],
            "--",
            label=fr"Learned inside range $\mu={INSIDE_MU}$"
        )

        ax.plot(
            xru[:, 0],
            xru[:, 1],
            label=fr"Reference unseen $\mu={UNSEEN_MU}$"
        )

        ax.plot(
            xtu[:, 0],
            xtu[:, 1],
            "--",
            label=fr"Learned unseen $\mu={UNSEEN_MU}$"
        )

        style_axis(
            ax,
            xlabel=r"$x_1$",
            ylabel=r"$x_2$",
            title="Phase portrait with transient"
        )

        ax.legend(frameon=False, fontsize=8)
        save_fig(fig, "vdp_phase_portrait_inside_unseen", pdf)
        plt.close(fig)

        # Figure 3a: Separate x1 time response for unseen extrapolation
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(
            t,
            xru[:, 0],
            label=r"Reference $x_1$"
        )

        ax.plot(
            t,
            xtu[:, 0],
            "--",
            label=r"Learned $x_1$"
        )

        style_axis(
            ax,
            xlabel="Time",
            ylabel=r"$x_1$",
            title=fr"Unseen-extrapolation $x_1$ response at $\mu={UNSEEN_MU}$"
        )

        ax.legend(frameon=False, fontsize=8)
        save_fig(fig, "vdp_unseen_extrapolation_x1_response", pdf)
        plt.close(fig)

        # Figure 3b: Separate x2 time response for unseen extrapolation
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(
            t,
            xru[:, 1],
            label=r"Reference $x_2$"
        )

        ax.plot(
            t,
            xtu[:, 1],
            "--",
            label=r"Learned $x_2$"
        )

        style_axis(
            ax,
            xlabel="Time",
            ylabel=r"$x_2$",
            title=fr"Unseen-extrapolation $x_2$ response at $\mu={UNSEEN_MU}$"
        )

        ax.legend(frameon=False, fontsize=8)
        save_fig(fig, "vdp_unseen_extrapolation_x2_response", pdf)
        plt.close(fig)

        # Figure 4: Period and amplitude errors
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(
            mus,
            get("period_error_eT"),
            "o-",
            label=r"Period error $e_T$"
        )

        ax.plot(
            mus,
            get("amplitude_error_eA"),
            "s-",
            label=r"Amplitude error $e_A$"
        )

        ax.axvline(2.25, color="black", lw=1.0, alpha=0.6)

        style_axis(
            ax,
            xlabel=r"Operating parameter $\mu$",
            ylabel="Error",
            title="Limit-cycle period and amplitude errors"
        )

        ax.legend(frameon=False)
        save_fig(fig, "vdp_period_amplitude_error_mu", pdf)
        plt.close(fig)

        # Figure 5: Stability indicator
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(mus, get("stability_true_max_real"), "o-", label="Reference")
        ax.plot(mus, get("stability_theta_max_real"), "s--", label="Learned")
        ax.axhline(0.0, color="black", lw=1.0, alpha=0.6)
        ax.axvline(2.25, color="black", lw=1.0, alpha=0.6)

        style_axis(
            ax,
            xlabel=r"Operating parameter $\mu$",
            ylabel=r"$\max_i \mathrm{Re}(\lambda_i)$",
            title="Local stability indicator at the origin"
        )

        ax.legend(frameon=False)
        save_fig(fig, "vdp_stability_margin_mu", pdf)
        plt.close(fig)

        # Figure 6: Gramian fidelity
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(mus, get("eWc_fro"), "o-", label=r"$e_{W_c}$")
        ax.plot(mus, get("eWo_fro"), "s-", label=r"$e_{W_o}$")
        ax.axvline(2.25, color="black", lw=1.0, alpha=0.6)

        style_axis(
            ax,
            xlabel=r"Operating parameter $\mu$",
            ylabel="Frobenius error",
            title="Controllability and observability Gramian fidelity"
        )

        ax.legend(frameon=False)
        save_fig(fig, "vdp_gramian_fidelity_mu", pdf)
        plt.close(fig)

        # Figure 7: Gramian minimum eigenvalues
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(
            mus,
            get("lambda_min_Wc_ref"),
            "o-",
            label=r"Ref $\lambda_{\min}(W_c)$"
        )

        ax.plot(
            mus,
            get("lambda_min_Wc_theta"),
            "o--",
            label=r"Learned $\lambda_{\min}(W_c)$"
        )

        ax.plot(
            mus,
            get("lambda_min_Wo_ref"),
            "s-",
            label=r"Ref $\lambda_{\min}(W_o)$"
        )

        ax.plot(
            mus,
            get("lambda_min_Wo_theta"),
            "s--",
            label=r"Learned $\lambda_{\min}(W_o)$"
        )

        ax.axvline(2.25, color="black", lw=1.0, alpha=0.6)

        style_axis(
            ax,
            xlabel=r"Operating parameter $\mu$",
            ylabel="Minimum eigenvalue",
            title="Gramian minimum eigenvalues"
        )

        ax.legend(frameon=False, fontsize=8)
        save_fig(fig, "vdp_gramian_eigs_mu", pdf)
        plt.close(fig)

        # Figure 8: Koopman residual
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(mus, get("koopman_residual_ref"), "o-", label="Reference")
        ax.plot(mus, get("koopman_residual_theta"), "s--", label="Learned")
        ax.axvline(2.25, color="black", lw=1.0, alpha=0.6)

        style_axis(
            ax,
            xlabel=r"Operating parameter $\mu$",
            ylabel=r"Normalized residual $r_K$",
            title="Koopman residual"
        )

        ax.legend(frameon=False)
        save_fig(fig, "vdp_koopman_residual_mu", pdf)
        plt.close(fig)

        # Figure 9: Disturbed vs nominal trajectory
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(t, xtu[:, 0], label=r"Nominal learned $x_1$")
        ax.plot(t, xtud[:, 0], "--", label=r"Disturbed learned $x_1$")

        style_axis(
            ax,
            xlabel="Time",
            ylabel=r"$x_1$",
            title=fr"Bounded-disturbance response at unseen $\mu={UNSEEN_MU}$"
        )

        ax.legend(frameon=False)
        save_fig(fig, "vdp_disturbance_trajectory", pdf)
        plt.close(fig)

        # Figure 10: Disturbance-induced Gramian changes
        fig, ax = plt.subplots(figsize=(6.5, 3))

        ax.plot(mus, get("delta_Wc"), "o-", label=r"$\Delta W_c$")
        ax.plot(mus, get("delta_Wo"), "s-", label=r"$\Delta W_o$")
        ax.axvline(2.25, color="black", lw=1.0, alpha=0.6)

        style_axis(
            ax,
            xlabel=r"Operating parameter $\mu$",
            ylabel="Frobenius change",
            title="Disturbance-induced Gramian changes"
        )

        ax.legend(frameon=False)
        save_fig(fig, "vdp_delta_gramians_mu", pdf)
        plt.close(fig)

    print("\nDone.")
    print(f"Timestamp:         {TIMESTAMP}")
    print(f"Saved report:      {REPORT}")
    print(f"Saved metrics:     {CSV}")
    print(f"Saved summary:     {TXT}")
    print(f"Saved model:       {MODEL_PATH}")
    print(f"Saved PDF figures: {FIG}")
    print("\nImportant separate unseen-extrapolation figures:")
    print(f"  {FIG / f'vdp_unseen_extrapolation_x1_response_{TIMESTAMP}.pdf'}")
    print(f"  {FIG / f'vdp_unseen_extrapolation_x2_response_{TIMESTAMP}.pdf'}")


if __name__ == "__main__":
    main()
