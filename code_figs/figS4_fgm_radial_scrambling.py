r"""Radial scrambling in FGM (SI section 4-fgm_radial.tex).

Four panels, all simulated here (no stored walks are read):

  A  CV^2 of the radius across replicate walks, against walk progress. Small throughout,
     so a mean-field law for the radius exists at all.
  B  The radial law itself: the mean radius <R~(t)>, in units of the crossover radius
     R~_c = (n-1)/sqrt(2 pi) (eq:radial-critical-scale), of free walks started at
     R~(0) = 10 R~_c, against t / tau_rs. In these units the far-field law
     (eq:radial-scrambling-normalized) is one line for every n (black dashed); the walks slow down
     as they approach R~_c (gray dashed line).
  C  The radial scrambling time. Walks with the direction to the optimum frozen
     (only the radius moves), started at a grid of R~(0); tau_rs^sim is the time the
     decaying part of rho, (rho - rho_inf) / (1 - rho_inf), takes to reach 1/e, against the
     theory tau_rs = sqrt(2/pi) R~(0) (eq:radial-scrambling-timescale); dashed line y = x.
     Log-log, so the height above the line is the ratio tau_rs^sim / tau_rs, which is what
     the far-field theory sends to 1. Each n has its own R~(0) values, interleaved with those
     of the other n so that no two points coincide; all are above R~_c.
  D  The final radius R~_f, where free walks end because no mutation of the pool is beneficial,
     against the pool size (N in the SI, m here). Dashed: the small-radius approximation
     R~_f = sqrt(2) [Gamma(n/2+1) / N]^(1/n) (eq:radial-final-radius), which holds for R~_f << 1:
     well for n = 4 and 8, while for n = 16 and 32 it is too low, less so as N grows.

n = 4, 8, 16, 32 throughout, and m = 4000 in A-C; 1000 walks per n in A and in B, 500 per
(R~(0), n) in C and 500 per (n, m) in D. The colours of n are the same in all panels (legend in A).

Model
-----
Canonical FGM as in the SI and figS3_fgm_pearson_validation.py: a fixed pool of m mutations
delta ~ N(0, sigma^2 I_n), drawn once per walk; Malthusian effect
Delta = -r.delta - |delta|^2 / 2; SSWM, p_fix = max(Delta, 0), so each step fixes a beneficial
mutation of the pool with probability proportional to Delta; a mutation may be fixed more than
once; the walk stops when no mutation of the pool is beneficial. In units of sigma
(r~ = r/sigma, delta~ = delta/sigma) the weights only rescale by sigma^2, so sigma enters
only through the starting radius r~(0) = sqrt(n)/sigma of the free walks.

Frozen-axis walk (panel C):
A mutation is carried as the pair (delta_par, |delta_perp|^2),
delta_par ~ N(0, sigma^2), |delta_perp|^2 ~ sigma^2 chi^2_{n-1}, which is all the effect
depends on at r = R rhat0: Delta = -R delta_par - |delta|^2 / 2. A fixation moves the radius
exactly, R -> sqrt((R + delta_par)^2 + |delta_perp|^2), but never the axis, and the fixed
mutation's delta_par flips sign (it is spent; its reverse replaces it). On a pinned axis
the sample Pearson correlation of the pool's effects at R(0) and R(t) is a closed function of
R(0), R(t) and the pool's sample moments of (delta_par, |delta|^2/2), so it is evaluated exactly
rather than by re-correlating m effects every step.

The walks are run on the first call, in parallel, and cached in <repo root>/cache/
figS4_fgm_radial_scrambling.pkl (``cmn_simcache``; free, decay, frozen and final walks together); later
calls load them. --refresh reruns them, --workers sets the number of processes.

Output: figs_paper/figS4_fgm_radial_scrambling.pdf
"""

import argparse
import os
import sys
import warnings

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter1d
from scipy.special import gammaln

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_pdf, cmn_simcache  # noqa: E402

cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows

# ───────────────────────────────────── Style ─────────────────────────────────────
plt.rcParams["font.family"] = "sans-serif"
mpl.rcParams.update({
    "axes.labelsize": 18,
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

# Panel B: free walks that all start at the same multiple of R~_c.
DECAY_START = 10.0     # in units of R~_c (12 for n = 4 ... 124 for n = 32)
DECAY_SEED = 20261205

# Panel C: frozen-axis walks. One log-spaced grid of R~(0), dealt out to the n in turn, so that
# their points do not fall on top of each other; it starts at 8.5 so that the first value of
# n = 32 (12.4) is above its R~_c = 12.37. Rounded, so the cache spec is reproducible.
_R0_GRID = [round(float(r0), 1) for r0 in np.geomspace(8.5, 256, 28)]
FROZEN_R0 = {n: _R0_GRID[i::len(N_VALUES)] for i, n in enumerate(N_VALUES)}
FROZEN_REPS = 500
FROZEN_SEED = 20261204
WINDOW_TAUS = 5.0      # record ~5 tau_rs: the walk has stalled well before, so the last
WINDOW_PAD = 20        # fifth of the window is its floor
FLOOR_TAIL = 0.2

# Panel D: free walks from DECAY_START R~_c with pools of different sizes; only their final radius
# is kept.
FINAL_POOLS = (250, 500, 1000, 2000, 4000, 8000, 16000)
FINAL_WALKS = 500
FINAL_SEED = 20261222

SPEC = {"n_values": N_VALUES, "sigma": SIGMA, "n_pool": N_POOL, "max_steps": MAX_STEPS,
        "free_walks": FREE_WALKS, "free_seed": FREE_SEED, "decay_start": DECAY_START,
        "decay_seed": DECAY_SEED, "frozen_r0": FROZEN_R0, "frozen_reps": FROZEN_REPS,
        "frozen_seed": FROZEN_SEED, "final_pools": FINAL_POOLS, "final_walks": FINAL_WALKS,
        "final_seed": FINAL_SEED}
OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS4_fgm_radial_scrambling.pdf")

N_PERCENT_POINTS = 100     # panel A progress grid
CV2_SMOOTH_POINTS = 2      # panel A: smooth the replicate-ratio chatter over ~2 grid points
DECAY_XMAX = 1.4           # panel B time axis, in units of tau_rs
DASH = (0, (4, 4))   # panels B-D: dash and gap, in line widths
TAU_LIM = (5, 300)         # panel C, both axes
FINAL_XLIM = (180, 22_000)   # panel D
FINAL_YLIM = (0.08, 10)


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
        spine.set_linewidth(1.8)
    ax.tick_params(width=1.8, length=6, which="major")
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
    """One unconstrained SSWM walk from R~(0) = r0 with a pool of n_pool mutations; returns its
    radius track R~(t), in units of sigma."""
    n, r0, n_pool, seed = args
    rng = np.random.default_rng(seed)
    deltas = rng.normal(size=(n_pool, n))               # in units of sigma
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


def final_radius(args):
    """Radius at which a free walk ends."""
    return float(free_walk(args)[-1])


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
        # A fixed mutation is spent: its reverse takes its place in the pool. On a pinned axis a re-fixation is not penalised by
        # its tangential part as it is in the free walk, so without the flip the walk
        # converges onto one mutation's neutral radius in endless ever-smaller steps.
        par[k] = -par[k]
    else:
        raise RuntimeError(f"n={n}, R~(0)={r0}: frozen walk did not end in {MAX_STEPS} steps")
    return np.asarray(radius), (cov[0, 0], cov[1, 1], cov[0, 1])


def _run(fn, tasks):
    return cmn_simcache.run_parallel(fn, tasks, chunksize=16)


def compute_free(decay=False):
    """{n: list of radius tracks}. decay=False: from R~(0) = sqrt(n)/sigma (panel A);
    decay=True: from R~(0) = DECAY_START R~_c (panel B)."""
    start = (lambda n: DECAY_START * r_crit(n)) if decay else (lambda n: np.sqrt(n) / SIGMA)
    print(f"Simulating {FREE_WALKS} free walks per n from "
          f"{'R~(0) = %g R~_c' % DECAY_START if decay else 'R~(0) = sqrt(n)/sigma'} "
          f"(m={N_POOL}) ...", flush=True)
    seeds = np.random.SeedSequence(DECAY_SEED if decay else FREE_SEED).spawn(len(N_VALUES))
    out = {}
    for n, ss in zip(N_VALUES, seeds):
        tasks = [(n, start(n), N_POOL, int(c.generate_state(1)[0])) for c in ss.spawn(FREE_WALKS)]
        out[n] = _run(free_walk, tasks)
        steps = [len(x) - 1 for x in out[n]]
        print(f"  n={n}: {min(steps)}-{max(steps)} steps (mean {np.mean(steps):.1f}), "
              f"final R~ {np.mean([x[-1] for x in out[n]]):.2f}", flush=True)
    return out


def compute_frozen():
    """{(R~(0), n): list of (radius track, pool moments)}."""
    print(f"Simulating {FROZEN_REPS} frozen-axis walks per (R~(0), n) cell ...", flush=True)
    keys = [(r0, n) for n in N_VALUES for r0 in FROZEN_R0[n]]
    seeds = np.random.SeedSequence(FROZEN_SEED).spawn(len(keys))
    tasks, spans = [], {}
    for key, ss in zip(keys, seeds):
        start = len(tasks)
        tasks += [(key[1], key[0], int(c.generate_state(1)[0]))
                  for c in ss.spawn(FROZEN_REPS)]
        spans[key] = (start, len(tasks))
    results = _run(frozen_walk, tasks)
    return {key: results[a:b] for key, (a, b) in spans.items()}


def compute_final():
    """{(n, pool size): final radii of FINAL_WALKS free walks from DECAY_START R~_c}."""
    print(f"Simulating {FINAL_WALKS} free walks per (n, pool size) cell ...", flush=True)
    keys = [(n, m) for n in N_VALUES for m in FINAL_POOLS]
    seeds = np.random.SeedSequence(FINAL_SEED).generate_state(len(keys) * FINAL_WALKS)
    tasks = [(n, DECAY_START * r_crit(n), m, int(seed))
             for (n, m), cell in zip(keys, seeds.reshape(len(keys), FINAL_WALKS))
             for seed in cell]
    radii = np.reshape(_run(final_radius, tasks), (len(keys), FINAL_WALKS))
    return dict(zip(keys, radii))


def simulate(spec):
    return {"free": compute_free(), "decay": compute_free(decay=True),
            "frozen": compute_frozen(), "final": compute_final()}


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


def final_radius_theory(n, n_pool):
    """Small-radius approximation of the final radius, eq:radial-final-radius."""
    return np.sqrt(2.0) * np.exp((gammaln(n / 2 + 1) - np.log(n_pool)) / n)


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
        ax.plot(pct, cv2, color=color, lw=3.5, label=rf"$n={n}$")
        print(f"  A  n={n}: max CV^2 {cv2.max():.3f} at {pct[np.argmax(cv2)]}%")
    ax.set_xlabel("Walk progress (%)")
    ax.set_ylabel(r"$CV^2(\tilde{R}(t))$")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.45)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.legend(frameon=False, loc="upper left", fontsize=16, handlelength=1.3,
              borderaxespad=0.2, labelspacing=0.35)


def mean_decay(walks, times):
    """Replicate-mean radius at the given times (in steps); a walk that has ended is held at
    its last radius."""
    return np.mean([np.interp(times, np.arange(len(r)), r) for r in walks], axis=0)


def plot_decay_panel(ax, decay):
    """Panel B: mean radius against time from DECAY_START R~_c, against the far-field law."""
    x = np.linspace(0, DECAY_XMAX, 601)
    for color, n in zip(CMR_COLORS, N_VALUES):
        rc = r_crit(n)
        mean = mean_decay(decay[n], x * DECAY_START * rc / SQRT_HALF_PI) / rc
        ax.plot(x, mean, color=color, lw=3.5, zorder=5)
        gap = (mean - DECAY_START * (1 - x))[x <= 0.8].max() / DECAY_START
        print(f"  B  n={n}: gap to theory up to 0.8 tau_rs {gap:.1%} of R~(0); "
              f"{np.interp(1.0, x, mean):.2f} R~_c at tau_rs")

    ax.plot([0, 1], [DECAY_START, 0], color="black", ls=DASH, lw=2, zorder=6)
    ax.axhline(1.0, color="0.6", ls=DASH, lw=2, zorder=0)
    ax.text(0.43, 1.15, r"$\tilde{R} = \tilde{R}_c$", fontsize=16, color="0.4",
            ha="center", va="bottom")     # midway between the y axis and the curves
    ax.set_xlim(0, DECAY_XMAX)
    ax.set_ylim(0, DECAY_START)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$t \,/\, \tau_{rs}$")
    ax.set_ylabel(r"$\langle \tilde{R}(t) \rangle \,/\, \tilde{R}_c$")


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
    """Panel C: tau_rs^sim against tau_rs on the frozen-axis walks."""
    rng = np.random.default_rng(0)
    for color, n in zip(CMR_COLORS, N_VALUES):
        xs, ys, errs = [], [], []
        for r0 in FROZEN_R0[n]:
            walks = frozen[(r0, n)]
            tau = r0 / SQRT_HALF_PI
            window = int(np.ceil(WINDOW_TAUS * tau)) + WINDOW_PAD
            stalled = np.mean([len(r) - 1 <= (1 - FLOOR_TAIL) * window for r, _ in walks])
            traces = np.vstack([frozen_rho(r, mom, window) for r, mom in walks])
            t1 = t_one_e(traces)
            boot = [t_one_e(traces[rng.integers(0, len(traces), len(traces))])
                    for _ in range(n_boot)]
            xs.append(tau)
            ys.append(t1)
            errs.append(np.nanstd(boot))
            # The walk stalls at a local optimum R~_end > 0 rather than at the peak, so its
            # floor is eq:radial-pearson at R~_end, not the R~ -> 0 plateau.
            r_end = np.array([r[-1] for r, _ in walks])
            floor_th = np.mean((r0 * r_end + 0.5 * n)
                               / np.sqrt((r0 ** 2 + 0.5 * n) * (r_end ** 2 + 0.5 * n)))
            floor_r0 = np.sqrt(0.5 * n / (r0 ** 2 + 0.5 * n))
            floor_sim = traces.mean(axis=0)[-max(1, int(round(FLOOR_TAIL * (window + 1)))):].mean()
            print(f"  C  n={n:2d} R~(0)={r0:5.1f}: tau_sim/tau_rs {t1 / tau:.3f} "
                  f"+- {errs[-1] / tau:.3f}; floor {floor_sim:.3f}, eq at R~_end {floor_th:.3f} "
                  f"(R~_end {r_end.mean():.2f}; R~->0 plateau {floor_r0:.3f}); "
                  f"stalled before floor window {stalled:.0%}")
        # The bootstrap errors (printed above, about 1% at most) are far smaller than the
        # markers and would only show as specks inside them, so they are not drawn.
        ax.plot(xs, ys, ls="none", marker="o", ms=13, mfc="none", mec=color, mew=2.2,
                zorder=5)

    ax.plot(TAU_LIM, TAU_LIM, color="black", ls=DASH, lw=2, zorder=1)   # y = x
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(TAU_LIM)
    ax.set_ylim(TAU_LIM)
    ax.set_xlabel(r"$\tau_{rs}$")
    ax.set_ylabel(r"$\tau_{rs}^{\text{sim}}$")


def plot_final_radius_panel(ax, final):
    """Panel D: mean final radius of the free walks against the pool size."""
    pools = np.array(FINAL_POOLS)
    for color, n in zip(CMR_COLORS, N_VALUES):
        cells = [final[(n, m)] for m in FINAL_POOLS]
        mean = np.array([x.mean() for x in cells])
        sem = np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in cells])
        theory = final_radius_theory(n, pools)
        ax.plot(pools, mean, ls="none", marker="o", ms=13, mfc="none", mec=color, mew=2.2,
                zorder=5)      # the standard errors (printed below) are smaller than the markers
        ax.plot(pools, theory, color=color, ls=DASH, lw=2, zorder=1)
        print(f"  D  n={n:2d}: final R~ {np.round(mean, 2)}; sim/theory "
              f"{np.round(mean / theory, 2)}; SEM up to {(sem / mean).max():.1%}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(FINAL_XLIM)
    ax.set_ylim(FINAL_YLIM)
    ax.set_xlabel("$N$")
    ax.set_ylabel(r"$\langle \tilde{R}_f \rangle$")


# ──────────────────────────────────── Main ────────────────────────────────────
def main(refresh=False):
    sims = cmn_simcache.load_or_simulate(__file__, SPEC, simulate, refresh=refresh)
    free, decay, frozen = sims["free"], sims["decay"], sims["frozen"]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))   # small, so text and lines stay legible at \textwidth
    fig.subplots_adjust(wspace=0.34, hspace=0.56)

    panels = [(plot_cv2_panel, free), (plot_decay_panel, decay),
              (plot_timescale_panel, frozen), (plot_final_radius_panel, sims["final"])]
    for ax, label, (plot, data) in zip(axes.flat, "ABCD", panels):
        apply_axis_style(ax, label)
        plot(ax, data)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight")
    print(f"Figure saved to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cmn_simcache.add_cache_args(parser)
    args = parser.parse_args()
    cmn_simcache.set_workers(args.workers)
    main(args.refresh)
