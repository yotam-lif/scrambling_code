r"""Numerical check of the FGM Pearson formulas (SI 3-fgm_pearson.tex), in two panels.

  A  canonical FGM (Gaussian mutations) against eq:pearson-canonical;
  B  heavy-tailed FGM against eq:pearson-general, with the sample moments of each walk's pool.

Each panel shows mean effect correlations against walk progress for n = 4, 8, 16, 32.
Lines show the theoretical means and open circles show simulated means at selected percentages.
Each walk is interpolated onto the same percentage grid before averaging.

For every walk and every step t:
  simulation  the sample Pearson correlation, over the walk's fixed pool of N mutations, of
              Delta_delta(r) = -r . delta - |delta|^2 / 2 at r(0) and at r(t);
  theory (A)  rho(t) = (R~(0) R~(t) cos(theta) + n/2) / sqrt((R~(0)^2 + n/2)(R~(t)^2 + n/2)),
              with R~ = |r| / sigma and cos(theta) = r^(0) . r^(t) read off the same walk;
  theory (B)  rho(t) = (r(0) . r(t) + c) / sqrt((|r(0)|^2 + c)(|r(t)|^2 + c)),
              c = Var[|delta|^2] / (4 sigma^2), sigma^2 = <|delta|^2> / n, both moments taken
              over the walk's own pool (the ensemble Var[|delta|^2] diverges for mu <= 2).

Simulations
-----------
Run here (no stored walks are read). Canonical FGM as in the SI: a fixed pool of N mutations
delta ~ N(0, sigma^2 I_n), drawn once per walk; r(0) = (sqrt(n), 0, ..., 0); SSWM dynamics,
p_fix(Delta) = max(Delta, 0), so each step fixes a beneficial mutation of the pool with
probability proportional to its effect Delta; a mutation may be fixed more than once. The walk
stops when no mutation of the pool is beneficial. Walk progress is the step index divided by the
walk's length, each walk interpolated onto a 0-100 % grid. 1000 walks per n, with N = 4000 and
sigma = 0.05.

Heavy-tailed FGM (panel B) is the same walk with the mutation law of the main text,
delta = z / sqrt(2 G), z ~ N(0, sigma^2 I_n), G ~ Gamma(mu) (so |delta|^2 / sigma^2 ~
BetaPrime(n/2, mu)), with mu = 1.2, close to the fits to the Couce et al. ancestral DFEs.
At this mu, <|delta|^2> is finite but Var[|delta|^2] is not.

The walks are run on the first call, in parallel, and cached in <repo root>/cache/
figS3_fgm_pearson_validation.pkl (canonical) and figS3_fgm_pearson_validation_heavy.pkl
(heavy-tailed) (``cmn_simcache``; per walk only the two rho tracks and the length are
stored); later calls load them. --refresh reruns them, --workers sets the number of
processes.

Output: figs_paper/figS3_fgm_pearson_validation.pdf
"""

import argparse
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_pdf, cmn_simcache  # noqa: E402

cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows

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
N_POOL = 4000          # N, the mutations in the pool, as in the other canonical-FGM figures
N_WALKS = 1000         # walks per n
MAX_STEPS = 10_000     # safety cap; the walks end long before (no beneficial mutation left)
SEED = 20261202

SPEC = {"n_values": N_VALUES, "sigma": SIGMA, "n_pool": N_POOL, "n_walks": N_WALKS,
        "max_steps": MAX_STEPS, "seed": SEED}

HEAVY_MU = 1.2         # Gamma shape of the heavy-tailed law; Var[|delta|^2] diverges for mu <= 2
HEAVY_SEED = 20261221
HEAVY_SPEC = {**SPEC, "mutation_distribution": "heavy_tailed", "mu": HEAVY_MU,
              "seed": HEAVY_SEED}
HEAVY_CACHE = "figS3_fgm_pearson_validation_heavy"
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
def run_walk(n, rng, mu=None):
    """One SSWM adaptive walk in FGM. Returns the trajectory (T x n) and the pool.

    mu=None draws Gaussian mutations (canonical FGM); otherwise each Gaussian mutation is
    divided by sqrt(2 G), G ~ Gamma(mu), as in ``cmn_fgm.Fisher(mutation_distribution=
    "heavy_tailed")``.
    """
    deltas = rng.normal(0.0, SIGMA, size=(N_POOL, n))
    if mu is not None:
        deltas /= np.sqrt(2.0 * rng.gamma(mu, size=(N_POOL, 1)))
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


def pearson_general(traj, deltas):
    """eq:pearson-general for every background of ``traj`` (T x n), reference traj[0], with
    sigma^2 = <|delta|^2> / n and Var[|delta|^2] the sample moments of the pool ``deltas``."""
    sq = np.sum(deltas ** 2, axis=1)
    c = sq.var() / (4.0 * sq.mean() / deltas.shape[1])
    return (traj @ traj[0] + c) / np.sqrt((traj[0] @ traj[0] + c)
                                          * (np.sum(traj ** 2, axis=1) + c))


def pearson_rows(x0, X):
    """Sample Pearson correlation of the vector ``x0`` with every row of ``X``."""
    a = x0 - x0.mean()
    B = X - X.mean(axis=1, keepdims=True)
    return (B @ a) / (np.linalg.norm(B, axis=1) * np.linalg.norm(a))


def walk_task(task):
    """One walk: the simulated and the predicted correlation with the start, at every step."""
    n, mu, seed_seq = task
    traj, deltas = run_walk(n, np.random.default_rng(seed_seq), mu)
    effects = -(traj @ deltas.T) - 0.5 * np.sum(deltas ** 2, axis=1)[None, :]   # (T, N)
    theory = pearson_canonical(traj, n, SIGMA) if mu is None else pearson_general(traj, deltas)
    return pearson_rows(effects[0], effects), theory, len(traj) - 1


def compute_n(n, seed_seq, mu=None):
    """N_WALKS walks at this n, in parallel: {"sim", "theory": per-walk rho tracks, "steps"}."""
    walks = cmn_simcache.run_parallel(walk_task, [(n, mu, c) for c in seed_seq.spawn(N_WALKS)],
                                      label=f"n={n}", chunksize=10)
    out = {"sim": [w[0] for w in walks], "theory": [w[1] for w in walks],
           "steps": [w[2] for w in walks]}
    err = np.concatenate([s - t for s, t in zip(out["sim"], out["theory"])])
    print(f"  n={n}: {N_WALKS} walks of {np.min(out['steps'])}-{np.max(out['steps'])} steps "
          f"(mean {np.mean(out['steps']):.1f}); rho_sim - rho_theory: mean {err.mean():+.2e}, "
          f"SD {err.std():.2e}, max |.| {np.abs(err).max():.2e}", flush=True)
    return out


def simulate(spec):
    mu = spec.get("mu")
    law = "Gaussian" if mu is None else f"heavy-tailed, mu={mu}"
    print(f"Simulating {N_WALKS} walks per n (N={N_POOL}, sigma={SIGMA}, {law})...", flush=True)
    seeds = np.random.SeedSequence(spec["seed"]).spawn(len(N_VALUES))
    return {n: compute_n(n, s, mu) for n, s in zip(N_VALUES, seeds)}


def load_curves(refresh=False):
    """(canonical, heavy-tailed) walks, each from its own cache file."""
    return (cmn_simcache.load_or_simulate(__file__, SPEC, simulate, refresh=refresh),
            cmn_simcache.load_or_simulate(HEAVY_CACHE, HEAVY_SPEC, simulate, refresh=refresh))


def on_grid(series):
    """Map per-walk series of different lengths onto WALK_GRID (percent of the walk)."""
    return np.vstack([np.interp(WALK_GRID, np.linspace(0, 100, len(s)), s) for s in series])


# ───────────────────────────────────── Figure ─────────────────────────────────────
def plot_agreement(ax, curves, legend=True):
    """Compare mean theory and simulation at matched fractions of each walk."""
    for i, (n, color) in enumerate(zip(N_VALUES, CMR_COLORS)):
        theory = on_grid(curves[n]["theory"]).mean(axis=0)
        sim = on_grid(curves[n]["sim"]).mean(axis=0)
        ax.plot(WALK_GRID, theory, color=color, lw=3, label=rf"$n={n}$", clip_on=False)

        # Stagger the circles and space them farther apart where the curves converge.
        idx = np.r_[np.arange(3 + 3 * i, 37, 12), np.arange(38 + 2 * i, 77, 8),
                    np.arange(79 + 3 * i, 101, 12)]
        ax.plot(WALK_GRID[idx], sim[idx], ls="none", marker="o", ms=6.5,
                mec=color, mew=1.5, mfc="white", zorder=3, clip_on=False)

    ax.set(xlim=(0, 100), ylim=(0, 1), xticks=np.arange(0, 101, 20),
           xlabel=r"$t$ (Walk progress %)", ylabel=r"$\langle \rho(t) \rangle$")
    if not legend:
        return
    # Keep the four dimensions together and align the symbol key beside them.
    dimensions = ax.legend(frameon=False, loc="lower left")
    ax.add_artist(dimensions)
    symbols = [
        Line2D([], [], color="black", lw=3, label="Theory"),
        Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec="black",
               mew=1.5, label="Simulation"),
    ]
    ax.legend(handles=symbols, frameon=False, loc="lower left", bbox_to_anchor=(0.36, 0.09))


def main(refresh=False):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    canonical, heavy = load_curves(refresh=refresh)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), sharey=True)
    for ax, sims, label, title, legend in (
            (axes[0], canonical, "A", "Canonical FGM", True),
            (axes[1], heavy, "B", "Heavy-tailed FGM", False)):
        apply_axis_style(ax)
        plot_agreement(ax, sims, legend=legend)
        ax.set_title(title)
        ax.text(-0.13, 1.15, label, transform=ax.transAxes, fontsize=18,
                fontweight="heavy", va="top", ha="left")
    axes[1].set_ylabel("")       # shared with panel A
    axes[1].tick_params(labelleft=False)
    fig.tight_layout(w_pad=0.5)

    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cmn_simcache.add_cache_args(parser)
    args = parser.parse_args()
    cmn_simcache.set_workers(args.workers)
    main(refresh=args.refresh)
