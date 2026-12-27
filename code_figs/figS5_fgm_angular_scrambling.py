r"""Angular scrambling in FGM (SI section 5-fgm_angular.tex).

Two panels, both simulated here (no stored walks are read). Each shows a simulated timescale
against its theory, log-log as in panel C of figS4_fgm_radial_scrambling.py: one circle per
(R~(0), n), dashed line y = x, so the height above the line is the ratio of the two.

  A  The pure angular scrambling time. Walks confined to a thin shell around R~(0) (only the
     direction moves), started at a grid of R~(0); tau_pas^sim is the time the decaying part of
     rho, (rho - rho_inf) / (1 - rho_inf), takes to reach 1/e, against
     tau_pas = 2 R~(0)^2 / (n-1) (eq:constant-R-tau).
  B  The total scrambling time. Unconstrained SSWM walks started at a grid of R~(0);
     tau_s^sim, defined the same way (rho_inf here the mean of the walks' final rho),
     against tau_as, with tau_as^-1 = tau_pas^-1 + tau_rs^-1 (eq:total-scrambling-timescale).
     The grid covers both the far field and R~(0) < R~_c (at R~_c, tau_as = (n-1) / (2 pi)).
     A cell is drawn only if at least 90% of its walks take a step and rho crosses 1/e.

n = 4, 8, 16, 32 and m = 4000 throughout; 1000 walks per (R~(0), n) in both panels.

Model
-----
Canonical FGM as in figS4_fgm_radial_scrambling.py: a fixed pool of m mutations
delta ~ N(0, sigma^2 I_n), drawn once per walk; Malthusian effect
Delta = -r.delta - |delta|^2 / 2. Everything is in units of sigma (r~ = r/sigma,
delta~ = delta/sigma), where the effects only rescale by sigma^2, so sigma does not enter.

Unconstrained walk (panel B): SSWM, p_fix = max(Delta, 0), so each step fixes a beneficial
mutation of the pool with probability proportional to Delta; a mutation may be fixed more than
once; the walk stops when no mutation of the pool is beneficial.

Shell walk (panel A):
each step fixes a mutation that lands in the shell | |r + delta| - R~(0) | <= SHELL_EPS, with
no selection among those that do. Unlike the unconstrained walk, the steps are fresh draws
delta ~ N(0, I_n) rather than members of the pool: the pool is only the set of mutations whose
effects rho tracks. A shell walk takes ~tau_pas = 2 R~(0)^2/(n-1) steps to decorrelate, up to
~4 x 10^4 here, and once the number of steps is comparable to m a walk that re-uses a fixed
pool is no longer a diffusion -- the pool's own sample-mean drift takes over and rho decays
several times too fast (tau_sim/tau_pas = 0.33 at n = 4, R~(0) = 256 with m = 4000). The
unconstrained walks end after at most a few hundred steps and are not affected.

rho is the sample Pearson correlation, over the pool, of the effects at r(0) and at r(t).
Since Delta is linear in r, it is a closed function of r(0), r(t) and the pool's sample
moments of (delta, |delta|^2/2), so it is evaluated exactly from those rather than by
re-correlating m effects every step.

The walks are run on the first call, in parallel, and cached in <repo root>/cache/
figS5_fgm_angular_scrambling.pkl (``cmn_simcache``; shell and free walks together); later calls
load them. --refresh reruns them, --workers sets the number of processes.

Output: figs_paper/figS5_fgm_angular_scrambling.pdf
"""

import argparse
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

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
N_POOL = 4000          # mutations in the pool, as in the other canonical-FGM figures
MAX_STEPS = 10_000     # safety cap on an unconstrained walk; it ends long before


def r_crit(n):
    """Crossover radius R~_c = (n-1)/sqrt(2 pi), eq:radial-critical-scale."""
    return (n - 1.0) / np.sqrt(2.0 * np.pi)


def tau_pas(r0, n):
    """Pure angular scrambling time 2 R~(0)^2 / (n-1), eq:constant-R-tau."""
    return 2.0 * r0 ** 2 / (n - 1.0)


def tau_as(r0, n):
    """Angular scrambling time, tau_as^-1 = tau_pas^-1 + tau_rs^-1,
    eq:total-scrambling-timescale."""
    return 1.0 / (1.0 / tau_pas(r0, n) + SQRT_HALF_PI / r0)


# Starting radii. Each panel has one log-spaced grid of its theoretical timescale, dealt out to
# the n in turn, so that no two circles fall on top of each other; R~(0) follows from the
# timescale. Rounded, so the cache spec is reproducible.
def _deal(taus, radius):
    """{n: starting radii whose timescales are every len(N_VALUES)-th value of taus}."""
    return {n: [round(float(radius(tau, n)), 1) for tau in taus[i::len(N_VALUES)]]
            for i, n in enumerate(N_VALUES)}


def _radius_at_tau_as(tau, n):
    """R~(0) at which tau_as(R~(0), n) = tau."""
    b = SQRT_HALF_PI * tau
    return 0.5 * (b + np.sqrt(b ** 2 + 2.0 * tau * (n - 1.0)))


# Panel A: shell walks, R~(0) from ~8 (well above the shell width) to ~150.
SHELL_R0 = {n: [r0 for r0 in radii if 7.5 <= r0 <= 200] for n, radii in
            _deal(np.geomspace(2, 40_000, 41),
                  lambda tau, n: np.sqrt(0.5 * tau * (n - 1.0))).items()}
SHELL_EPS = 1.0        # shell half-width, in units of sigma
SHELL_REPS = 1000
SHELL_BATCH = 50       # walks advanced together in one worker
SHELL_SEED = 20261207
SHELL_WINDOW_TAUS = 6.0   # record ~6 tau_pas: the leftover exponential is e^-6 by the end,
SHELL_WINDOW_PAD = 20     # so the last fifth of the window is the floor
SHELL_MAX_RECORDED = 400  # long windows are subsampled to this many times
SHELL_MAX_TRIES = 100_000
FLOOR_TAIL = 0.2

# Panel B: unconstrained walks, run until they stop; R~(0) from ~0.5 R~_c (n = 32) to ~120 R~_c
# (n = 4).
FREE_R0 = _deal(np.geomspace(1, 200, 28), _radius_at_tau_as)
FREE_REPS = 1000
FREE_SEED = 20261208
FREE_MIN_MOVING = 0.9  # drop a cell unless this fraction of its walks takes a step at all

SPEC = {"n_values": N_VALUES, "n_pool": N_POOL, "max_steps": MAX_STEPS,
        "shell_r0": SHELL_R0, "shell_eps": SHELL_EPS, "shell_reps": SHELL_REPS,
        "shell_batch": SHELL_BATCH, "shell_seed": SHELL_SEED,
        "shell_window_taus": SHELL_WINDOW_TAUS, "shell_window_pad": SHELL_WINDOW_PAD,
        "shell_max_recorded": SHELL_MAX_RECORDED, "shell_max_tries": SHELL_MAX_TRIES,
        "shell_steps": "fresh", "free_r0": FREE_R0, "free_reps": FREE_REPS,
        "free_seed": FREE_SEED}
OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS5_fgm_angular_scrambling.pdf")

DASH = (0, (4, 4))         # y = x lines: dash and gap, in line widths
PAS_LIM = (2, 40_000)      # panel A, both axes
TOTAL_LIM = (0.6, 350)     # panel B, both axes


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


def pool_moments(deltas, half_sq):
    """Sample moments of the pool that fix rho: C = Cov(delta, delta) (n x n),
    b = Cov(delta, q) (n) and Var(q), with q = |delta|^2 / 2."""
    dc = deltas - deltas.mean(axis=0)
    qc = half_sq - half_sq.mean()
    m = deltas.shape[0]
    return dc.T @ dc / m, dc.T @ qc / m, float(qc @ qc / m)


def rho_track(track, moments):
    """Sample Pearson correlation of the pool's effects Delta = -r.delta - q at r(0) = track[0]
    and at every r(t) = track[t]."""
    C, b, vq = moments
    r0 = track[0]
    Ct = track @ C                                  # (T, n)
    var = np.einsum("ti,ti->t", Ct, track) + 2.0 * track @ b + vq
    cov = Ct @ r0 + track @ b + r0 @ b + vq
    return cov / np.sqrt(var[0] * var)


def free_walk(args):
    """One unconstrained SSWM walk from R~(0) = r0, for panel B. Returns rho(t) from t = 0
    until the walk stops, and the radius it stops at."""
    n, r0, seed = args
    rng = np.random.default_rng(seed)
    deltas = rng.normal(size=(N_POOL, n))
    half_sq = 0.5 * np.sum(deltas ** 2, axis=1)
    r = np.zeros(n)
    r[0] = r0
    track = [r]
    for _ in range(MAX_STEPS):
        k = sswm_pick(rng, -(deltas @ r) - half_sq)
        if k is None:
            break
        r = r + deltas[k]
        track.append(r)
    else:
        raise RuntimeError(f"n={n}, R~(0)={r0}: free walk did not end in {MAX_STEPS} steps")
    track = np.asarray(track)
    return rho_track(track, pool_moments(deltas, half_sq)), float(np.linalg.norm(track[-1]))


def shell_horizon(r0, n):
    """(last step, recorded times) of a shell walk: ~6 tau_pas, subsampled when long."""
    max_t = int(np.ceil(SHELL_WINDOW_TAUS * tau_pas(r0, n))) + SHELL_WINDOW_PAD
    if max_t <= SHELL_MAX_RECORDED:
        return max_t, np.arange(max_t + 1)
    return max_t, np.unique(np.rint(np.linspace(0, max_t, SHELL_MAX_RECORDED)).astype(int))


def shell_batch(args):
    """A batch of independent shell walks from R~(0) = r0, each with its own tracked pool,
    advanced together. Every step is a fresh mutation, redrawn until it lands in the shell.
    Returns rho at the recorded times, one row per walk."""
    n, r0, n_walks, seed = args
    rng = np.random.default_rng(seed)
    pool = rng.normal(size=(n_walks, N_POOL, n))
    moments = [pool_moments(p, 0.5 * np.sum(p ** 2, axis=1)) for p in pool]
    max_t, times = shell_horizon(r0, n)

    r = np.zeros((n_walks, n))
    r[:, 0] = r0
    track = np.empty((times.size, n_walks, n))
    track[0] = r
    rows = np.arange(n_walks)
    next_rec = 1
    for t in range(1, max_t + 1):
        pending = rows
        for _ in range(SHELL_MAX_TRIES):
            cand = r[pending] + rng.normal(size=(pending.size, n))
            ok = np.abs(np.sqrt(np.einsum("ij,ij->i", cand, cand)) - r0) <= SHELL_EPS
            r[pending[ok]] = cand[ok]
            pending = pending[~ok]
            if pending.size == 0:
                break
        else:
            raise RuntimeError(f"n={n}, R~(0)={r0}: no mutation lands in the shell")
        if next_rec < times.size and t == times[next_rec]:
            track[next_rec] = r
            next_rec += 1
    return np.vstack([rho_track(track[:, w], moments[w]) for w in range(n_walks)])


def _run(fn, tasks, chunksize=16):
    return cmn_simcache.run_parallel(fn, tasks, chunksize=chunksize)


def compute_shell():
    """{(R~(0), n): {"times", "rho" (walks x times)}}."""
    print(f"Simulating {SHELL_REPS} shell walks per (R~(0), n) cell ...", flush=True)
    keys = [(r0, n) for n in N_VALUES for r0 in SHELL_R0[n]]
    seeds = np.random.SeedSequence(SHELL_SEED).spawn(len(keys))
    tasks, spans = [], {}
    for key, ss in zip(keys, seeds):
        start = len(tasks)
        sizes = [SHELL_BATCH] * (SHELL_REPS // SHELL_BATCH)
        if SHELL_REPS % SHELL_BATCH:
            sizes.append(SHELL_REPS % SHELL_BATCH)
        tasks += [(key[1], key[0], size, int(c.generate_state(1)[0]))
                  for size, c in zip(sizes, ss.spawn(len(sizes)))]
        spans[key] = (start, len(tasks))
    # Longest cells first, so the workers stay evenly loaded to the end.
    order = sorted(range(len(tasks)), key=lambda i: -tau_pas(tasks[i][1], tasks[i][0]))
    done = _run(shell_batch, [tasks[i] for i in order], chunksize=1)
    results = [None] * len(tasks)
    for i, res in zip(order, done):
        results[i] = res
    return {key: {"times": shell_horizon(*key)[1], "rho": np.vstack(results[a:b])}
            for key, (a, b) in spans.items()}


def compute_free():
    """{(R~(0), n): list of (rho track, final radius)}."""
    print(f"Simulating {FREE_REPS} free walks per (R~(0), n) cell ...", flush=True)
    keys = [(r0, n) for n in N_VALUES for r0 in FREE_R0[n]]
    seeds = np.random.SeedSequence(FREE_SEED).spawn(len(keys))
    tasks, spans = [], {}
    for key, ss in zip(keys, seeds):
        start = len(tasks)
        tasks += [(key[1], key[0], int(c.generate_state(1)[0]))
                  for c in ss.spawn(FREE_REPS)]
        spans[key] = (start, len(tasks))
    results = _run(free_walk, tasks)
    return {key: results[a:b] for key, (a, b) in spans.items()}


def simulate(spec):
    return {"shell": compute_shell(), "free": compute_free()}


# ─────────────────────────────────── Panels ───────────────────────────────────
def first_crossing(t, y, level):
    """Interpolated first time y drops below level, NaN if it never does."""
    below = np.nonzero(y < level)[0]
    if below.size == 0 or below[0] == 0:
        return np.nan
    k = int(below[0])
    return float(np.interp(level, [y[k], y[k - 1]], [t[k], t[k - 1]]))


def t_one_e(times, traces, floors=None):
    """e-fold time of the replicate-mean decaying part (rho - rho_inf)/(1 - rho_inf).
    rho_inf is the replicate mean of floors (one per walk) if given, otherwise the replicate
    mean over the last FLOOR_TAIL of the window. Returns (time, rho_inf)."""
    mean = traces.mean(axis=0)
    if floors is None:
        floor = mean[-max(1, int(round(FLOOR_TAIL * mean.size))):].mean()
    else:
        floor = floors.mean()
    return first_crossing(times, (mean - floor) / (1.0 - floor), 1.0 / np.e), floor


def bootstrap_error(rng, times, traces, floors=None, n_boot=200):
    """Std of t_one_e over resamplings of the replicates."""
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(traces), len(traces))
        draws.append(t_one_e(times, traces[idx], None if floors is None else floors[idx])[0])
    return np.nanstd(draws)


def plot_cells(ax, xs, ys, color, label=None):
    """One n's cells as open circles. The bootstrap errors (printed) are far smaller than the
    markers and would only show as specks inside them, so they are not drawn."""
    ax.plot(xs, ys, ls="none", marker="o", ms=13, mfc="none", mec=color, mew=2.2, zorder=5,
            label=label)


def style_timescale_axes(ax, lim):
    """Equal log axes with the line y = x."""
    ax.plot(lim, lim, color="black", ls=DASH, lw=2, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)


def plot_shell_panel(ax, shell):
    """Panel A: tau_pas^sim against tau_pas on the shell walks."""
    rng = np.random.default_rng(0)
    for color, n in zip(CMR_COLORS, N_VALUES):
        xs, ys = [], []
        for r0 in SHELL_R0[n]:
            cell = shell[(r0, n)]
            tau = tau_pas(r0, n)
            t1, floor = t_one_e(cell["times"], cell["rho"])
            err = bootstrap_error(rng, cell["times"], cell["rho"])
            xs.append(tau)
            ys.append(t1)
            floor_th = 0.5 * n / (r0 ** 2 + 0.5 * n)       # eq:pearson-angular-floor
            print(f"  A  n={n:2d} R~(0)={r0:5.1f}: tau_pas {tau:8.1f}, tau_sim/tau_pas "
                  f"{t1 / tau:.3f} +- {err / tau:.3f}; floor {floor:.4f}, eq {floor_th:.4f}")
        plot_cells(ax, xs, ys, color, label=rf"$n={n}$")

    style_timescale_axes(ax, PAS_LIM)
    ax.set_xlabel(r"$\tau_{pas}$")
    ax.set_ylabel(r"$\tau_{pas}^{\text{sim}}$")
    ax.legend(frameon=False, loc="upper left", fontsize=16, handletextpad=0.2,
              borderaxespad=0.2, labelspacing=0.35)


def held_traces(walks):
    """(walks x T) rho, each walk held at its last value once it has stopped, and the
    per-walk final values."""
    length = max(len(rho) for rho, _ in walks)
    out = np.empty((len(walks), length))
    for i, (rho, _) in enumerate(walks):
        out[i, :len(rho)] = rho
        out[i, len(rho):] = rho[-1]
    return out, out[:, -1].copy()


def plot_total_panel(ax, free):
    """Panel B: tau_s^sim against tau_as on the unconstrained walks."""
    rng = np.random.default_rng(0)
    for color, n in zip(CMR_COLORS, N_VALUES):
        xs, ys = [], []
        for r0 in FREE_R0[n]:
            walks = free[(r0, n)]
            moving = np.mean([len(rho) > 1 for rho, _ in walks])
            if moving < FREE_MIN_MOVING:
                print(f"  B  n={n:2d} R~(0)={r0:5.1f}: dropped, only {moving:.0%} of the walks "
                      f"take a step")
                continue
            traces, finals = held_traces(walks)
            times = np.arange(traces.shape[1])
            tau = tau_as(r0, n)
            t1, floor = t_one_e(times, traces, finals)
            if not np.isfinite(t1):
                print(f"  B  n={n:2d} R~(0)={r0:5.1f}: dropped, no 1/e crossing")
                continue
            err = bootstrap_error(rng, times, traces, finals)
            xs.append(tau)
            ys.append(t1)
            r_end = np.mean([r for _, r in walks])
            print(f"  B  n={n:2d} R~(0)={r0:5.1f} ({r0 / r_crit(n):6.2f} R~_c): tau_as {tau:6.2f}"
                  f" (tau_pas {tau_pas(r0, n):8.1f}, tau_rs {r0 / SQRT_HALF_PI:6.1f}), "
                  f"tau_sim/tau_as {t1 / tau:.3f} +- {err / tau:.3f}; floor {floor:.3f}, "
                  f"R~_end {r_end:.2f}, moving {moving:.0%}")
        plot_cells(ax, xs, ys, color)

    style_timescale_axes(ax, TOTAL_LIM)
    ax.set_xlabel(r"$\tau_{as}$")
    ax.set_ylabel(r"$\tau_{s}^{\text{sim}}$")


# ──────────────────────────────────── Main ────────────────────────────────────
def main(refresh=False):
    sims = cmn_simcache.load_or_simulate(__file__, SPEC, simulate, refresh=refresh)
    shell, free = sims["shell"], sims["free"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))   # same scale as figS4
    fig.subplots_adjust(wspace=0.34)

    apply_axis_style(axes[0], "A")
    plot_shell_panel(axes[0], shell)
    apply_axis_style(axes[1], "B")
    plot_total_panel(axes[1], free)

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
