r"""Radial scrambling in FGM (SI section 4-fgm_radial.tex).

Three panels, all simulated here (no stored walks are read):

  A  CV^2 of the radius across replicate walks, against walk progress. Small throughout,
     so a mean-field law for the radius exists at all.
  B  The radial law itself, tested locally: the mean inward step -<Delta R~> of the walk,
     binned by the radius it was taken from, in units of the far-field speed sqrt(pi/2)
     (eq:radial-ode, the dashed line at 1), against R~ / R~_c. Every n leaves the far-field
     line around the crossover radius R~_c = (n-1)/sqrt(2 pi) (eq:radial-critical-scale,
     dotted line).
  C  The radial scrambling time. Walks with the direction to the optimum frozen
     (only the radius moves), started at a grid of R~(0); tau_rs^sim is the time the
     decaying part of rho, (rho - rho_inf) / (1 - rho_inf), takes to reach 1/e, in units of
     tau_rs = sqrt(2/pi) R~(0) (eq:radial-scrambling-timescale).

Model
-----
Canonical FGM as in the SI and figS3_fgm_pearson_validation.py: a fixed pool of m mutations
delta ~ N(0, sigma^2 I_n), drawn once per walk; Malthusian effect
Delta = -r.delta - |delta|^2 / 2; SSWM, p_fix = max(Delta, 0), so each step fixes a beneficial
mutation of the pool with probability proportional to Delta; a mutation may be fixed more than
once; the walk stops when no mutation of the pool is beneficial. In units of sigma
(r~ = r/sigma, delta~ = delta/sigma) the weights only rescale by sigma^2, so sigma enters
only through the starting radius r~(0) = sqrt(n)/sigma of the free walks.

Frozen-axis walk (panel C), as in data/sim/gen_data/gen_dat_fgm_constrained.py (FisherFrozenAxis).
A mutation is carried as the pair (delta_par, |delta_perp|^2),
delta_par ~ N(0, sigma^2), |delta_perp|^2 ~ sigma^2 chi^2_{n-1}, which is all the effect
depends on at r = R rhat0: Delta = -R delta_par - |delta|^2 / 2. A fixation moves the radius
exactly, R -> sqrt((R + delta_par)^2 + |delta_perp|^2), but never the axis, and the fixed
mutation's delta_par flips sign (it is spent; its reverse replaces it). On a pinned axis
the sample Pearson correlation of the pool's effects at R(0) and R(t) is a closed function of
R(0), R(t) and the pool's sample moments of (delta_par, |delta|^2/2), so it is evaluated exactly
rather than by re-correlating m effects every step.

The walks are cached in data/sim/cache/; delete the files or pass --refresh to rerun them.
"""

import argparse
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter1d

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
try:
    from cmn import cmn_pdf  # noqa: E402
    cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows
except ImportError:               # cmn_pdf is not in every checkout
    pass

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
SQRT_HALF_PI = np.sqrt(np.pi / 2.0)   # far-field |dR~/dt|, eq:radial-ode

# ───────────────────────────────── Configuration ─────────────────────────────────
N_VALUES = (4, 8, 16, 32)
SIGMA = 0.05
N_POOL = 4000          # mutations in the pool, as in the other canonical-FGM figures
MAX_STEPS = 10_000     # safety cap; the walks end long before (no beneficial mutation left)

# Panel A: free walks from r~(0) = sqrt(n)/sigma (40, 57, 80, 113).
FREE_WALKS = 1000
FREE_SEED = 20261203

# Panel B: free walks started far enough out to cover R~/R~_c up to SPEED_X_MAX.
SPEED_X_MAX = 100.0
FAR_START = 1.05 * SPEED_X_MAX   # start in units of R~_c (126 for n = 4 ... 1299 for n = 32)
FAR_SEED = 20261205

# Panel C: frozen-axis walks on a grid of R~(0).
FROZEN_R0 = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
FROZEN_REPS = 500
FROZEN_SEED = 20261204
WINDOW_TAUS = 5.0      # record ~5 tau_rs: the walk has stalled well before, so the last
WINDOW_PAD = 20        # fifth of the window is its floor
FLOOR_TAIL = 0.2

_CACHE_DIR = os.path.join(_REPO_ROOT, "data", "sim", "cache")
FREE_CACHE = os.path.join(
    _CACHE_DIR, f"figS4_radial_free_m{N_POOL}_w{FREE_WALKS}_sig{SIGMA}_seed{FREE_SEED}.pkl")
FAR_CACHE = os.path.join(
    _CACHE_DIR, f"figS4_radial_far_m{N_POOL}_w{FREE_WALKS}_x{FAR_START:g}_seed{FAR_SEED}.pkl")
FROZEN_CACHE = os.path.join(
    _CACHE_DIR, f"figS4_radial_frozen_m{N_POOL}_w{FROZEN_REPS}_seed{FROZEN_SEED}.pkl")
OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS4_fgm_radial_scrambling.pdf")

N_PERCENT_POINTS = 100     # panel A progress grid
CV2_SMOOTH_POINTS = 2      # panel A: smooth the replicate-ratio chatter over ~2 grid points
SPEED_EDGES = np.geomspace(0.2, SPEED_X_MAX, 28)   # panel B bins in R~ / R~_c
SPEED_MIN_SAMPLES = 200


def r_crit(n):
    """Crossover radius R~_c = (n-1)/sqrt(2 pi), eq:radial-critical-scale."""
    return (n - 1.0) / np.sqrt(2.0 * np.pi)


def apply_axis_style(ax, label):
    """Bold panel letter plus the spine/tick geometry shared with the other figures."""
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=18, fontweight="bold",
            va="bottom", ha="left")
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
def sswm_pick(rng, effects):
    """Index of a beneficial effect, drawn with probability proportional to it; None if
    there is none."""
    beneficial = np.flatnonzero(effects > 0)
    if beneficial.size == 0:
        return None
    cum = np.cumsum(effects[beneficial])
    return beneficial[min(np.searchsorted(cum, rng.random() * cum[-1]), cum.size - 1)]


def free_walk(args):
    """One unconstrained SSWM walk from R~(0) = r0; returns its radius track R~(t), in units
    of sigma."""
    n, r0, seed = args
    rng = np.random.default_rng(seed)
    deltas = rng.normal(size=(N_POOL, n))               # in units of sigma
    half_sq = 0.5 * np.sum(deltas ** 2, axis=1)
    r = np.zeros(n)
    r[0] = r0
    radius = [r[0]]
    for _ in range(MAX_STEPS):
        k = sswm_pick(rng, -(deltas @ r) - half_sq)
        if k is None:
            return np.asarray(radius)
        r = r + deltas[k]
        radius.append(np.linalg.norm(r))
    raise RuntimeError(f"n={n}: free walk did not end within {MAX_STEPS} steps")


def frozen_walk(args):
    """One frozen-axis SSWM walk from R~(0). Returns its radius track (until it stalls) and
    the pool's sample moments (Var p, Var q, Cov(p, q)) with p = delta_par, q = |delta|^2/2,
    which fix rho(t) given the radius track."""
    n, r0, seed = args
    rng = np.random.default_rng(seed)
    par = rng.normal(size=N_POOL)
    perp_sq = rng.chisquare(n - 1, size=N_POOL)
    q = 0.5 * (par ** 2 + perp_sq)          # invariant under the sign flip below
    cov = np.cov(par, q, bias=True)         # moments of the t = 0 pool, which rho tracks
    R = float(r0)
    radius = [R]
    for _ in range(MAX_STEPS):
        k = sswm_pick(rng, -R * par - q)
        if k is None:
            break
        R = float(np.sqrt((R + par[k]) ** 2 + perp_sq[k]))
        radius.append(R)
        # A fixed mutation is spent: its reverse takes its place in the pool, as in
        # gen_dat_fgm_constrained.py. On a pinned axis a re-fixation is not penalised by
        # its tangential part as it is in the free walk, so without the flip the walk
        # converges onto one mutation's neutral radius in endless ever-smaller steps.
        par[k] = -par[k]
    else:
        raise RuntimeError(f"n={n}, R~(0)={r0}: frozen walk did not end in {MAX_STEPS} steps")
    return np.asarray(radius), (cov[0, 0], cov[1, 1], cov[0, 1])


def _run(fn, tasks):
    with ProcessPoolExecutor() as pool:
        return list(pool.map(fn, tasks, chunksize=16))


def load_free(refresh=False, far=False):
    """{n: list of radius tracks}. far=False: from R~(0) = sqrt(n)/sigma (panel A);
    far=True: from R~(0) = FAR_START R~_c (panel B)."""
    path = FAR_CACHE if far else FREE_CACHE
    if os.path.exists(path) and not refresh:
        with open(path, "rb") as f:
            return pickle.load(f)
    start = (lambda n: FAR_START * r_crit(n)) if far else (lambda n: np.sqrt(n) / SIGMA)
    print(f"Simulating {FREE_WALKS} free walks per n from "
          f"{'R~(0) = %g R~_c' % FAR_START if far else 'R~(0) = sqrt(n)/sigma'} "
          f"(m={N_POOL}) ...", flush=True)
    seeds = np.random.SeedSequence(FAR_SEED if far else FREE_SEED).spawn(len(N_VALUES))
    out = {}
    for n, ss in zip(N_VALUES, seeds):
        tasks = [(n, start(n), int(c.generate_state(1)[0])) for c in ss.spawn(FREE_WALKS)]
        out[n] = _run(free_walk, tasks)
        steps = [len(x) - 1 for x in out[n]]
        print(f"  n={n}: {min(steps)}-{max(steps)} steps (mean {np.mean(steps):.1f}), "
              f"final R~ {np.mean([x[-1] for x in out[n]]):.2f}", flush=True)
    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def load_frozen(refresh=False):
    """{(R~(0), n): list of (radius track, pool moments)}."""
    if os.path.exists(FROZEN_CACHE) and not refresh:
        with open(FROZEN_CACHE, "rb") as f:
            return pickle.load(f)
    print(f"Simulating {FROZEN_REPS} frozen-axis walks per (R~(0), n) cell ...", flush=True)
    keys = [(float(r0), n) for r0 in FROZEN_R0 for n in N_VALUES]
    seeds = np.random.SeedSequence(FROZEN_SEED).spawn(len(keys))
    tasks, spans = [], {}
    for key, ss in zip(keys, seeds):
        start = len(tasks)
        tasks += [(key[1], key[0], int(c.generate_state(1)[0]))
                  for c in ss.spawn(FROZEN_REPS)]
        spans[key] = (start, len(tasks))
    results = _run(frozen_walk, tasks)
    out = {key: results[a:b] for key, (a, b) in spans.items()}
    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(FROZEN_CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


# ──────────────────────────────────── Theory ────────────────────────────────────
def frozen_rho(radius, moments, window):
    """Sample Pearson correlation of the frozen pool's effects Delta = -R p - q at R(0) and
    R(t), t = 0..window, the walk held at its last radius once it has stalled."""
    vp, vq, cpq = moments
    R = np.full(window + 1, radius[-1])
    R[:min(len(radius), window + 1)] = radius[:window + 1]
    R0 = R[0]
    var = R ** 2 * vp + vq + 2.0 * R * cpq
    cov = R0 * R * vp + vq + (R0 + R) * cpq
    return cov / np.sqrt(var[0] * var)


# ─────────────────────────────────── Panels ───────────────────────────────────
def on_percent_grid(radius, n_points=N_PERCENT_POINTS):
    """One walk's radius resampled onto a common 1..100 % progress axis."""
    total = len(radius) - 1
    if total <= 0:
        return np.full(n_points, radius[0])
    idx = np.rint(np.arange(1, n_points + 1) / n_points * total).astype(int)
    return radius[np.clip(idx, 0, total)]


def plot_cv2_panel(ax, free):
    """Panel A: CV^2 of the radius across replicates, against walk progress."""
    pct = np.arange(1, N_PERCENT_POINTS + 1)
    for color, n in zip(CMR_COLORS, N_VALUES):
        grid = np.vstack([on_percent_grid(r) for r in free[n]])
        cv2 = (grid.std(axis=0) / grid.mean(axis=0)) ** 2
        cv2 = gaussian_filter1d(cv2, CV2_SMOOTH_POINTS, mode="nearest")
        ax.plot(pct, cv2, color=color, lw=2.3, label=rf"$n={n}$")
        print(f"  A  n={n}: max CV^2 {cv2.max():.3f} at {pct[np.argmax(cv2)]}%")
    ax.set_xlabel("Walk progress (%)")
    ax.set_ylabel(r"$CV^2(\tilde{R}(t))$")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")


def plot_speed_panel(ax, free):
    """Panel B: mean inward step vs radius, against the far-field law."""
    centers = np.sqrt(SPEED_EDGES[1:] * SPEED_EDGES[:-1])
    for color, n in zip(CMR_COLORS, N_VALUES):
        rc = r_crit(n)
        start = np.concatenate([r[:-1] for r in free[n]]) / rc
        step = np.concatenate([-np.diff(r) for r in free[n]]) / SQRT_HALF_PI
        idx = np.digitize(start, SPEED_EDGES)
        mean = np.full(centers.size, np.nan)
        sem = np.full(centers.size, np.nan)
        for b in range(1, SPEED_EDGES.size):
            sel = idx == b
            if np.count_nonzero(sel) >= SPEED_MIN_SAMPLES:
                mean[b - 1] = step[sel].mean()
                sem[b - 1] = step[sel].std() / np.sqrt(np.count_nonzero(sel))
        ax.errorbar(centers, mean, yerr=sem, marker="o", ms=5, lw=2.0, capsize=0,
                    color=color, zorder=5)
        print(f"  B  n={n}: {np.isfinite(mean).sum()} bins, max SEM {np.nanmax(sem):.4f}")


    ax.axhline(1.0, color="black", ls="--", lw=1.5, zorder=1)   # far field, eq:radial-ode
    ax.axvline(1.0, color="0.6", ls=":", lw=1.5, zorder=0)      # R~ = R~_c
    ax.set_xscale("log")
    ax.set_xlim(SPEED_EDGES[0], SPEED_X_MAX)
    ax.set_xlabel(r"$\tilde{R} \,/\, \tilde{R}_c$")
    ax.set_ylabel(r"$-\langle \Delta\tilde{R} \rangle \,/\, \sqrt{\pi/2}$")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.spines["left"].set_bounds(0, 1.0)


def first_crossing(t, y, level):
    """Interpolated first time y drops below level, NaN if it never does."""
    below = np.nonzero(y < level)[0]
    if below.size == 0 or below[0] == 0:
        return np.nan
    k = int(below[0])
    return float(np.interp(level, [y[k], y[k - 1]], [t[k], t[k - 1]]))


def t_one_e(traces):
    """e-fold time of the replicate-mean decaying part (rho - rho_inf)/(1 - rho_inf), with
    rho_inf the replicate mean over the last FLOOR_TAIL of the window."""
    mean = traces.mean(axis=0)
    k = max(1, int(round(FLOOR_TAIL * mean.size)))
    floor = mean[-k:].mean()
    return first_crossing(np.arange(mean.size), (mean - floor) / (1.0 - floor), 1.0 / np.e)


def plot_timescale_panel(ax, frozen, n_boot=200):
    """Panel C: tau_rs^sim / tau_rs on the frozen-axis walks, over R~(0) > R~_c."""
    rng = np.random.default_rng(0)
    for color, n in zip(CMR_COLORS, N_VALUES):
        xs, ys, errs = [], [], []
        for r0 in FROZEN_R0:
            if r0 <= r_crit(n):     # tau_rs is a far-field time: start above R~_c
                continue
            walks = frozen[(float(r0), n)]
            tau = r0 / SQRT_HALF_PI
            window = int(np.ceil(WINDOW_TAUS * tau)) + WINDOW_PAD
            stalled = np.mean([len(r) - 1 <= (1 - FLOOR_TAIL) * window for r, _ in walks])
            traces = np.vstack([frozen_rho(r, mom, window) for r, mom in walks])
            t1 = t_one_e(traces)
            boot = [t_one_e(traces[rng.integers(0, len(traces), len(traces))])
                    for _ in range(n_boot)]
            xs.append(r0)
            ys.append(t1 / tau)
            errs.append(np.nanstd(boot) / tau)
            # The walk stalls at a local optimum R~_end > 0 rather than at the peak, so its
            # floor is eq:radial-pearson at R~_end, not the R~ -> 0 plateau.
            r_end = np.array([r[-1] for r, _ in walks])
            floor_th = np.mean((r0 * r_end + 0.5 * n)
                               / np.sqrt((r0 ** 2 + 0.5 * n) * (r_end ** 2 + 0.5 * n)))
            floor_r0 = np.sqrt(0.5 * n / (r0 ** 2 + 0.5 * n))
            floor_sim = traces.mean(axis=0)[-max(1, int(round(FLOOR_TAIL * (window + 1)))):].mean()
            print(f"  C  n={n:2d} R~(0)={r0:3d}: tau_sim/tau_rs {t1 / tau:.3f} "
                  f"+- {errs[-1]:.3f}; floor {floor_sim:.3f}, eq at R~_end {floor_th:.3f} "
                  f"(R~_end {r_end.mean():.2f}; R~->0 plateau {floor_r0:.3f}); "
                  f"stalled before floor window {stalled:.0%}")
        ax.errorbar(xs, ys, yerr=errs, marker="o", ms=6, lw=2.0, capsize=3, color=color)

    ax.axhline(1.0, color="black", ls="--", lw=1.5, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(7, 300)
    ax.set_xlabel(r"$\tilde{R}(0)$")
    ax.set_ylabel(r"$\tau_{rs}^{\text{sim}} \,/\, \tau_{rs}$")


# ──────────────────────────────────── Main ────────────────────────────────────
def main(refresh=False):
    free = load_free(refresh)
    far = load_free(refresh, far=True)
    frozen = load_frozen(refresh)

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.8))
    fig.subplots_adjust(wspace=0.32)

    apply_axis_style(axes[0], "A")
    plot_cv2_panel(axes[0], free)
    apply_axis_style(axes[1], "B")
    plot_speed_panel(axes[1], far)
    apply_axis_style(axes[2], "C")
    plot_timescale_panel(axes[2], frozen)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight")
    print(f"Figure saved to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="rerun the simulations")
    main(parser.parse_args().refresh)
