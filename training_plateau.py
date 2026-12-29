"""Case study: Escaping Training Plateaus in Neural Networks.
Install: pip install numpy matplotlib
Run: python Training_Plateau_Optimization.py
"""
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "results"
OUTPUT.mkdir(exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt

# 1. Synthetic regression data: one tanh neuron with two parameters.
x = np.linspace(-1, 1, 120)
y = np.tanh(2.0 * x - 0.4)
initial = np.array([0.1, 5.0])  # High bias saturates tanh near +1.
lr, steps = 0.08, 800
optimizers = ["GD", "SGD", "Momentum", "RMSProp", "Adam"]

def loss(theta):
    w, b = theta
    return np.mean((np.tanh(w*x + b) - y)**2)

def gradient(theta, X=x, Y=y):
    w, b = theta
    pred = np.tanh(w*X + b)
    dz = 2 * (pred - Y) * (1 - pred**2)
    return np.array([np.mean(dz*X), np.mean(dz)])

# 2. Compare five algorithms from the same starting point.
def train(method):
    theta = initial.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    rng = np.random.default_rng(42)
    path = [theta.copy()]
    losses = [loss(theta)]
    norms = [np.linalg.norm(gradient(theta))]

    for t in range(1, steps + 1):
        if method == "SGD":
            i = rng.integers(len(x))
            g = gradient(theta, x[i:i+1], y[i:i+1])
        else:
            g = gradient(theta)

        if method in ("GD", "SGD"):
            theta -= lr*g
        elif method == "Momentum":
            m = 0.9*m + g
            theta -= lr*m
        elif method == "RMSProp":
            v = 0.9*v + 0.1*g**2
            theta -= lr*g/(np.sqrt(v) + 1e-8)
        elif method == "Adam":
            m = 0.9*m + 0.1*g
            v = 0.999*v + 0.001*g**2
            m_hat = m/(1 - 0.9**t)
            v_hat = v/(1 - 0.999**t)
            theta -= lr*m_hat/(np.sqrt(v_hat) + 1e-8)

        path.append(theta.copy())
        losses.append(loss(theta))
        norms.append(np.linalg.norm(gradient(theta)))

    return np.array(path), np.array(losses), np.array(norms)

results = {name: train(name) for name in optimizers}

# 3. Define plateau escape as the first 10% reduction in initial loss.
escape_threshold = 0.90 * loss(initial)
print("Initial MSE:", round(loss(initial), 6))
print("Initial gradient norm:", round(np.linalg.norm(gradient(initial)), 8))
print("Escape threshold:", round(escape_threshold, 6))
print(f"\n{'Optimizer':<12}{'Final MSE':>15}{'Escape step':>17}")
for name, (_, losses, _) in results.items():
    hit = np.flatnonzero(losses <= escape_threshold)
    escape = str(hit[0]) if hit.size else "Not reached"
    print(f"{name:<12}{losses[-1]:>15.8f}{escape:>17}")

# 4. Build a two-dimensional loss landscape and plot trajectories.
all_paths = np.concatenate([r[0] for r in results.values()])
w_grid = np.linspace(min(-1.0, all_paths[:, 0].min()-.3),
                     max(3.0, all_paths[:, 0].max()+.3), 180)
b_grid = np.linspace(min(-1.5, all_paths[:, 1].min()-.3),
                     max(6.0, all_paths[:, 1].max()+.3), 180)
W, B = np.meshgrid(w_grid, b_grid)
Z = np.mean((np.tanh(W[..., None]*x + B[..., None])-y)**2, axis=2)

fig = plt.figure(figsize=(14, 10), layout="constrained")
ax = fig.add_subplot(221, projection="3d")
ax.plot_surface(W, B, Z, cmap="viridis", alpha=.9)
ax.scatter(*initial, loss(initial), color="red", s=65, label="Plateau start")
ax.set(xlabel="Weight", ylabel="Bias", zlabel="MSE", title="3D loss landscape")
ax.legend()

ax = fig.add_subplot(222)
contours = ax.contourf(W, B, Z, levels=40, cmap="viridis")
fig.colorbar(contours, ax=ax, label="MSE")
for name, (path, _, _) in results.items():
    ax.plot(path[:, 0], path[:, 1], label=name, linewidth=1.7)
    ax.scatter(*path[-1], s=25)
ax.scatter(*initial, marker="X", color="red", s=90, label="Start")
ax.set(xlabel="Weight", ylabel="Bias", title="Optimizer trajectories")
ax.legend(fontsize=8)

ax = fig.add_subplot(223)
for name, (_, losses, _) in results.items():
    ax.semilogy(np.maximum(losses, 1e-16), label=name)
ax.axhline(escape_threshold, color="gray", linestyle="--",
           label="Escape threshold")
ax.set(xlabel="Update step", ylabel="Training MSE (log scale)",
       title="Loss convergence")
ax.legend(fontsize=8)
ax.grid(alpha=.25)

ax = fig.add_subplot(224)
for name, (_, _, norms) in results.items():
    ax.semilogy(np.maximum(norms, 1e-16), label=name)
ax.set(xlabel="Update step", ylabel="Full gradient norm (log scale)",
       title="Gradient behavior during training")
ax.legend(fontsize=8)
ax.grid(alpha=.25)

fig.suptitle("Escaping Training Plateaus in Neural Networks", fontsize=17)
fig.savefig(OUTPUT / "training_plateau.png", dpi=180)
plt.show()
