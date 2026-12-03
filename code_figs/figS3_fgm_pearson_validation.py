r"""Numerical check of the canonical FGM Pearson formula (eq:pearson-canonical, SI 3-fgm_pearson.tex).

Single panel: rho_sim - rho_theory against walk progress, one curve (mean +/- SD over walks) per
n = 4, 8, 16, 32. The dotted lines are +/- the typical sampling error of a Pearson coefficient
over the m mutations of the pool, (1 - rho^2) / sqrt(m), averaged over the walks.

For every walk and every step t:
  simulation  the sample Pearson correlation, over the walk's fixed pool of m mutations, of
              Delta_delta(r) = -r . delta - |delta|^2 / 2 at r(0) and at r(t);
  theory      rho(t) = (R~(0) R~(t) cos(theta) + n/2) / sqrt((R~(0)^2 + n/2)(R~(t)^2 + n/2)),
              with R~ = |r| / sigma and cos(theta) = r^(0) . r^(t) read off the same walk.

Simulations
-----------
Run here (no stored walks are read). Canonical FGM as in the SI: a fixed pool of m mutations
delta ~ N(0, sigma^2 I_n), drawn once per walk; r(0) = (sqrt(n), 0, ..., 0); SSWM dynamics,
p_fix(Delta) = max(Delta, 0), so each step fixes a beneficial mutation of the pool with
probability proportional to its effect Delta; a mutation may be fixed more than once. The walk
stops when no mutation of the pool is beneficial. Walk progress is the step index divided by the
walk's length, each walk interpolated onto a 0-100 % grid.

The walks are cached in data/sim/cache/; delete the file or pass --refresh to rerun them.
"""

import argparse
import os
import pickle

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ───────────────────────────────────── Style ─────────────────────────────────────
plt.rcParams["font.family"] = "sans-serif"
mpl.rcParams.update({
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
})

CMR_COLORS = sns.color_palette("CMRmap", 4)

# ───────────────────────────────── Configuration ─────────────────────────────────
N_VALUES = (4, 8, 16, 32)
SIGMA = 0.05
N_POOL = 4000          # mutations in the pool, as in the other canonical-FGM figures
N_WALKS = 1000         # walks per n
MAX_STEPS = 10_000     # safety cap; the walks end long before (no beneficial mutation left)
SEED = 20261202

CACHE_PATH = os.path.join(
    _REPO_ROOT, "data", "sim", "cache",
    f"figS3_fgm_pearson_validation_m{N_POOL}_w{N_WALKS}_sig{SIGMA}_seed{SEED}.pkl")
OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS3_fgm_pearson_validation.pdf")

WALK_GRID = np.linspace(0.0, 100.0, 101)   # percent of the walk


def apply_axis_style(ax):
    """Spine/tick geometry shared with the other figures: only the left and bottom spines,
    both pushed outward."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 10))
    ax.spines["left"].set_position(("outward", 10))
    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(width=1.5, length=6, which="major")
    ax.tick_params(width=1.5, length=3, which="minor")
    ax.grid(False)


# ─────────────────────────────────── Simulation ───────────────────────────────────
def run_walk(n, rng):
    """One SSWM adaptive walk in canonical FGM. Returns the trajectory (T x n) and the pool."""
    deltas = rng.normal(0.0, SIGMA, size=(N_POOL, n))
    half_sq = 0.5 * np.sum(deltas ** 2, axis=1)
    r = np.zeros(n)
    r[0] = np.sqrt(n)
    traj = [r.copy()]
    for _ in range(MAX_STEPS):
        effects = -(deltas @ r) - half_sq             # Delta_delta(r)
        beneficial = np.flatnonzero(effects > 0)
        if beneficial.size == 0:
            break
        weights = effects[beneficial]
        r = r + deltas[rng.choice(beneficial, p=weights / weights.sum())]
        traj.append(r.copy())
    else:
        raise RuntimeError(f"n={n}: walk did not end within {MAX_STEPS} steps")
    return np.asarray(traj), deltas


def pearson_canonical(traj, n, sigma):
    """eq:pearson-canonical for every background of ``traj`` (T x n), reference traj[0]."""
    r0 = traj[0]
    R0 = np.linalg.norm(r0) / sigma
    Rt = np.linalg.norm(traj, axis=1) / sigma
    cos = (traj @ r0) / (np.linalg.norm(traj, axis=1) * np.linalg.norm(r0))
    return (R0 * Rt * cos + n / 2.0) / np.sqrt((R0 ** 2 + n / 2.0) * (Rt ** 2 + n / 2.0))


def pearson_rows(x0, X):
    """Sample Pearson correlation of the vector ``x0`` with every row of ``X``."""
    a = x0 - x0.mean()
    B = X - X.mean(axis=1, keepdims=True)
    return (B @ a) / (np.linalg.norm(B, axis=1) * np.linalg.norm(a))


def compute_n(n, seed_seq):
    out = {"sim": [], "theory": [], "steps": []}
    for child in seed_seq.spawn(N_WALKS):
        traj, deltas = run_walk(n, np.random.default_rng(child))
        effects = -(traj @ deltas.T) - 0.5 * np.sum(deltas ** 2, axis=1)[None, :]   # (T, m)
        out["sim"].append(pearson_rows(effects[0], effects))
        out["theory"].append(pearson_canonical(traj, n, SIGMA))
        out["steps"].append(len(traj) - 1)
    err = np.concatenate([s - t for s, t in zip(out["sim"], out["theory"])])
    print(f"  n={n}: {N_WALKS} walks of {np.min(out['steps'])}-{np.max(out['steps'])} steps "
          f"(mean {np.mean(out['steps']):.1f}); rho_sim - rho_theory: mean {err.mean():+.2e}, "
          f"SD {err.std():.2e}, max |.| {np.abs(err).max():.2e}", flush=True)
    return out


def load_curves(refresh=False):
    if os.path.exists(CACHE_PATH) and not refresh:
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)
    print(f"Simulating {N_WALKS} walks per n (m={N_POOL}, sigma={SIGMA})...", flush=True)
    seeds = np.random.SeedSequence(SEED).spawn(len(N_VALUES))
    curves = {n: compute_n(n, s) for n, s in zip(N_VALUES, seeds)}
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(curves, f)
    return curves


def on_grid(series):
    """Map per-walk series of different lengths onto WALK_GRID (percent of the walk)."""
    return np.vstack([np.interp(WALK_GRID, np.linspace(0, 100, len(s)), s) for s in series])


# ───────────────────────────────────── Figure ─────────────────────────────────────
def plot_residuals(ax, curves):
    for color, n in zip(CMR_COLORS, N_VALUES):
        data = curves[n]
        resid = on_grid([s - t for s, t in zip(data["sim"], data["theory"])])
        mu, sd = resid.mean(axis=0), resid.std(axis=0)
        ax.fill_between(WALK_GRID, mu - sd, mu + sd, color=color, alpha=0.18, lw=0)
        ax.plot(WALK_GRID, mu, color=color, lw=2.2, label=rf"$n={n}$")
        se = ((1.0 - on_grid(data["theory"]) ** 2) / np.sqrt(N_POOL)).mean(axis=0)
        ax.plot(WALK_GRID, se, color=color, lw=1.2, ls=":")
        ax.plot(WALK_GRID, -se, color=color, lw=1.2, ls=":")
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Walk progress (%)")
    ax.set_ylabel(r"$\rho_{\mathrm{sim}}(t) - \rho_{\mathrm{theory}}(t)$")
    fmt = ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)
    ax.yaxis.set_major_formatter(fmt)
    n_legend = ax.legend(frameon=False, loc="lower left", ncol=1)
    ax.add_artist(n_legend)
    ax.legend([Line2D([], [], color="0.3", lw=1.2, ls=":")],
              ["Expected finite sample error:\n" + r"$(1-\rho(t)^2)/\sqrt{N}$"],
              frameon=False, loc="lower left", bbox_to_anchor=(0.2, 0.0))


def main(refresh=False):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    curves = load_curves(refresh=refresh)

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    apply_axis_style(ax)
    plot_residuals(ax, curves)

    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight")
    print(f"Saved figure to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="rerun the simulations")
    main(refresh=parser.parse_args().refresh)
