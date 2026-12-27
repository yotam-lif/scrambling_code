r"""Theoretical FGM DFEs against simulation, and the far-field expansion of the heavy-tailed DFE
(SI section 6-fgm_exper.tex).

  A  Canonical (Gaussian) FGM: the exact DFE of eq:fgm-dfe (lines) against the effects of one
     simulated pool of N = 4000 mutations (shaded histograms), for several (n, R, sigma).
  B  The same for the heavy-tailed FGM, eq:ht-dfe, for several (n, R, sigma, mu). The main axes
     are linear and show the bulk; the inset shows the deleterious tail on log-log axes
     from Delta = -0.1 to -10 (the most deleterious effect of a pool ranges from about -1 to -10^6).
  C  Bulk of the heavy-tailed DFE, in the scaled variable x = Delta / (R sigma): exact (thick
     light lines) and the far-field approximation, first order in sigma/R, of
     eq:ht-dfe-far-field (dashed). n and sigma/R are fixed and mu varies; mu = 0.4 and 1.2 are
     close to the values fitted to the LB and DM25 ancestors (Table S4).
  D  The same curves in the deleterious tail, on log axes as in the inset of B. The
     inset shows the approximation divided by the exact DFE.
     The approximation is expected to fail beyond |x| ~ R / sigma (|Delta| ~ R^2), where the
     quadratic term of the effect becomes comparable to the linear one.

In A and B every theory curve is drawn over the range of its simulated effects, from the most
deleterious to the most beneficial mutation of the pool, as far as the axes of B reach.

Simulation
----------
The pool is the one the adaptive walks start from (``cmn_fgm.Fisher``): N mutation vectors,
Gaussian or multivariate Student. Its effects are the log-fitness effects of the paper,
Delta = -r.delta - |delta|^2 / 2 at |r| = R, and not ``Fisher.compute_dfe``, which returns raw
fitness differences for w = exp(-|r|^2). The effects are cached in
cache/figS6_fgm_dfe_validation.pkl (``cmn_simcache``); --refresh redraws them.

Output: figs_paper/figS6_fgm_dfe_validation.pdf
"""

import argparse
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import seaborn as sns
from scipy.special import gammaln

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_pdf, cmn_simcache  # noqa: E402
from cmn.cmn_cauchy_fgm import cauchy_fgm_dfe_pdf  # noqa: E402
from cmn.cmn_fgm import Fisher, fgm_dfe_pdf  # noqa: E402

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
PARAM_LEGEND_FS = 12       # panels A, B: five parameter sets in one panel
THEORY_LW = 2.0            # panels A, B
FILL_ALPHA = 0.10          # histograms of the simulated effects
EXACT_STYLE = {"lw": 5.0, "alpha": 0.35}   # panels C, D: wide band under the approximations
DASH = (0, (4, 2.5))

# ───────────────────────────────── Configuration ─────────────────────────────────
N_POOL = 4000
CANONICAL_SETS = [         # (n, R, sigma)
    (4, 1.0, 0.05),
    (32, 1.0, 0.05),
    (4, 0.5, 0.05),
    (8, 0.5, 0.1),
    (16, 0.2, 0.1),
]
HEAVY_SETS = [             # (n, R, sigma, mu)
    (6, 0.4, 0.02, 0.4),
    (4, 0.2, 0.1, 0.8),
    (10, 0.5, 0.05, 1.2),
    (32, 1.0, 0.05, 1.2),
    (4, 1.0, 0.15, 2.0),
]
SEED = 20261223
SPEC = {"n_pool": N_POOL, "canonical": CANONICAL_SETS, "heavy": HEAVY_SETS, "seed": SEED}

CANONICAL_BINS = 38        # panel A: equal bins over the range of a pool, before merging
HEAVY_BIN = 0.20           # panel B: bin width in asinh(Delta / (R sigma)), before merging
MIN_COUNT = 5              # merge neighbouring bins until each holds this many effects
# The y ranges start just below 0, so that the curves are not clipped where they vanish.
XLIM_A, YLIM_A = (-0.36, 0.18), (-0.5, 17)
XLIM_B, YLIM_B = (-0.18, 0.22), (-1.0, 35)
YLIM_C = (-0.025, 0.9)
INSET_XLIM, INSET_YLIM = (10, 0.1), (5e-5, 10)     # panel B, x in -Delta

# Panels C, D
EXPANSION_N = 10
EXPANSION_EPS = 0.05       # sigma / R
EXPANSION_MUS = (0.4, 1.2, 2.0)
BULK_XLIM = 3.0
TAIL_XLIM = (1e2, 0.3)     # panel D, in -x, reversed so that Delta increases to the right
TAIL_YLIM = (1e-9, 5)
RATIO_YLIM = (0.08, 8)     # inset of panel D

OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS6_fgm_dfe_validation.pdf")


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
def pool_effects(n, radius, sigma, seed, mu=None):
    """Log-fitness effects at |r| = radius of one pool of N_POOL mutations; heavy-tailed if
    mu is given."""
    kwargs = {} if mu is None else {"mutation_distribution": "heavy_tailed", "mu": mu}
    model = Fisher(n, sigma=sigma, m=N_POOL, random_state=seed, initial_radius=radius, **kwargs)
    return -(model.deltas @ model.r) - 0.5 * np.sum(model.deltas ** 2, axis=1)


def simulate(spec):
    seeds = cmn_simcache.task_seeds(SEED, len(CANONICAL_SETS) + len(HEAVY_SETS))
    canonical = [pool_effects(n, r, sigma, seed)
                 for (n, r, sigma), seed in zip(CANONICAL_SETS, seeds)]
    heavy = [pool_effects(n, r, sigma, seed, mu)
             for (n, r, sigma, mu), seed in zip(HEAVY_SETS, seeds[len(CANONICAL_SETS):])]
    return {"canonical": canonical, "heavy": heavy}


# ──────────────────────────────────── Theory ────────────────────────────────────
def far_field(x, n, eps, mu):
    """R sigma p(Delta) at x = Delta/(R sigma), to first order in eps = sigma/R:
    eq:ht-dfe-far-field."""
    log_const = gammaln(mu + 0.5) - gammaln(mu) - 0.5 * np.log(np.pi)
    leading = np.exp(log_const - (mu + 0.5) * np.log1p(x ** 2))
    return leading * (1.0 + eps * x * (1.0 - n / 2 - mu + (mu + 0.5) / (1.0 + x ** 2)))


def exact_scaled(x, n, eps, mu):
    """R sigma p(Delta) from the closed form eq:ht-dfe; it depends on R, sigma only via eps."""
    return eps * cauchy_fgm_dfe_pdf(x * eps, n, eps, 1.0, mu=mu)


# ─────────────────────────────────── Panels ───────────────────────────────────
def binned_density(effects, n_bins, forward=lambda s: s, inverse=lambda u: u):
    """Histogram density of a pool, over its full range.

    Bins are equal in the coordinate u = forward(s), then merged from both ends inwards
    until each holds MIN_COUNT effects. Returns the density in each bin and the bin edges.
    """
    edges = inverse(np.linspace(forward(effects.min()), forward(effects.max()), n_bins + 1))
    edges[0], edges[-1] = effects.min(), effects.max()
    counts, _ = np.histogram(effects, bins=edges)
    peak = int(np.argmax(counts))
    keep = {0, n_bins}
    for indices, step in ((range(0, peak), 1), (range(n_bins - 1, peak, -1), 0)):
        total = 0
        for i in indices:
            total += counts[i]
            if total >= MIN_COUNT:
                keep.add(i + step)
                total = 0
    edges = edges[sorted(keep)]
    counts, _ = np.histogram(effects, bins=edges)
    return counts / (effects.size * np.diff(edges)), edges


def draw_dfe(ax, line, histogram, color, inset=False):
    """Simulation (shaded histogram; outline only in the inset) behind the theory (line)."""
    if not inset:
        ax.stairs(*histogram, color=color, fill=True, alpha=FILL_ALPHA, lw=0, zorder=2)
    ax.stairs(*histogram, color=color, alpha=0.6, lw=0.9 if inset else 1.3, baseline=None,
              zorder=3)
    ax.plot(*line, color=color, lw=1.2 if inset else THEORY_LW, zorder=4)


def add_inset(ax, bounds):
    """Small axes for the full range of the DFEs on a log density axis."""
    inset = ax.inset_axes(bounds)
    inset.spines[["top", "right"]].set_visible(False)
    inset.tick_params(labelsize=10, width=1.1, length=3.5, pad=2)
    inset.set_yscale("log")
    return inset


def add_parameter_legend(ax, title, sets, colors, loc, anchor):
    """Legend listing the parameter tuples, headed by the names of the parameters."""
    handles = [Line2D([], [], color=c, lw=2.5) for c in colors]
    labels = ["(" + ", ".join(f"{value:g}" for value in params) + ")" for params in sets]
    ax.legend(handles, labels, title=title, frameon=False, loc=loc,
              bbox_to_anchor=anchor, fontsize=PARAM_LEGEND_FS,
              title_fontsize=PARAM_LEGEND_FS, alignment="left", handlelength=1.5,
              handletextpad=0.5, labelspacing=0.25, borderaxespad=0.0)


def plot_canonical_panel(ax, pools):
    colors = sns.color_palette("CMRmap", len(CANONICAL_SETS))
    for effects, (n, r, sigma), color in zip(pools, CANONICAL_SETS, colors):
        grid = np.linspace(effects.min(), effects.max(), 1500)
        line = grid, fgm_dfe_pdf(grid, n, sigma, r)
        histogram = binned_density(effects, CANONICAL_BINS)
        draw_dfe(ax, line, histogram, color)
        print(f"  A  n={n}, R={r}, sigma={sigma}: Delta in "
              f"[{effects.min():.3g}, {effects.max():.3g}]")
    ax.set_xlim(XLIM_A)
    ax.set_ylim(YLIM_A)
    ax.set_xlabel(r"Fitness effect ($\Delta$)")
    ax.set_ylabel(r"$p(\Delta)$")
    ax.set_title("Canonical FGM")
    add_parameter_legend(ax, r"$(n,\, R,\, \sigma)$", CANONICAL_SETS, colors,
                         "upper left", (0.0, 1.03))


def plot_heavy_panel(ax, pools):
    colors = sns.color_palette("CMRmap", len(HEAVY_SETS))
    inset = add_inset(ax, (0.105, 0.56, 0.235, 0.44))
    for effects, (n, r, sigma, mu), color in zip(pools, HEAVY_SETS, colors):
        scale = r * sigma
        lo, hi = np.arcsinh(effects.min() / scale), np.arcsinh(effects.max() / scale)
        grid = scale * np.sinh(np.linspace(lo, hi, 3000))
        grid = np.clip(grid, effects.min(), effects.max())
        line = grid, cauchy_fgm_dfe_pdf(grid, n, sigma, r, mu=mu)
        histogram = binned_density(effects, int(np.ceil((hi - lo) / HEAVY_BIN)),
                                   lambda s: np.arcsinh(s / scale), lambda u: scale * np.sinh(u))
        draw_dfe(ax, line, histogram, color)
        # The inset has a log axis in -Delta, reversed so that Delta increases to the right;
        # it takes the bins that lie entirely below 0.
        density, edges = histogram
        k = np.count_nonzero(edges < 0)
        draw_dfe(inset, (-grid[grid < 0], line[1][grid < 0]), (density[:k - 1], -edges[:k]),
                 color, inset=True)
        print(f"  B  n={n}, R={r}, sigma={sigma}, mu={mu}: Delta in "
              f"[{effects.min():.3g}, {effects.max():.3g}]; "
              f"{np.mean((effects > XLIM_B[0]) & (effects < XLIM_B[1])):.1%} in the main axes")
    inset.set_xscale("log")
    inset.set_xlim(INSET_XLIM)
    inset.set_ylim(INSET_YLIM)
    inset.set_xticks([10, 1, 0.1], ["$-10$", "$-1$", "$-0.1$"])
    inset.set_yticks([1e-4, 1e-2, 1])
    inset.set_xlabel(r"$\Delta$", fontsize=12, labelpad=0)
    inset.minorticks_off()
    ax.set_xlim(XLIM_B)
    ax.set_ylim(YLIM_B)
    ax.set_xlabel(r"Fitness effect ($\Delta$)")
    ax.set_ylabel(r"$p(\Delta)$")
    ax.set_title("Heavy-tailed FGM")
    add_parameter_legend(ax, r"$(n,\, R,\, \sigma,\, \mu)$", HEAVY_SETS, colors,
                         "upper right", (1.07, 1.03))


def expansion_colors():
    return list(zip(EXPANSION_MUS, sns.color_palette("CMRmap", len(EXPANSION_MUS) + 1)))


def plot_bulk_panel(ax):
    x = np.linspace(-BULK_XLIM, BULK_XLIM, 801)
    for mu, color in expansion_colors():
        ax.plot(x, exact_scaled(x, EXPANSION_N, EXPANSION_EPS, mu), color=color, zorder=3,
                **EXACT_STYLE)
        ax.plot(x, far_field(x, EXPANSION_N, EXPANSION_EPS, mu), color=color, lw=2.2,
                ls=DASH, zorder=5)
    ax.set_xlim(-BULK_XLIM, BULK_XLIM)
    ax.set_ylim(YLIM_C)
    ax.set_xlabel(r"$\Delta \,/\, R\sigma$")
    ax.set_ylabel(r"$R\sigma\, p(\Delta)$")
    ax.set_title("Bulk (heavy-tailed FGM)")
    colors = ax.legend([Line2D([], [], color=c, lw=2.5) for _, c in expansion_colors()],
                       [rf"$\mu={mu:g}$" for mu in EXPANSION_MUS], frameon=False, loc="upper left",
                       handlelength=1.3, borderaxespad=0.0, labelspacing=0.35)
    ax.add_artist(colors)      # a second legend would replace it
    ax.legend([Line2D([], [], color="black", **EXACT_STYLE),
               Line2D([], [], color="black", lw=2.2, ls=DASH)],
              ["Exact", "Far-field\napprox."], frameon=False, loc="upper right",
              bbox_to_anchor=(1.03, 1.0), handlelength=1.8, borderaxespad=0.0,
              labelspacing=0.35)


def plot_tail_panel(ax):
    x = np.geomspace(*TAIL_XLIM, 400)
    inset = add_inset(ax, (0.61, 0.13, 0.38, 0.38))
    for mu, color in expansion_colors():
        exact = exact_scaled(-x, EXPANSION_N, EXPANSION_EPS, mu)
        approx = far_field(-x, EXPANSION_N, EXPANSION_EPS, mu)
        ax.plot(x, exact, color=color, zorder=3, **EXACT_STYLE)
        ax.plot(x, approx, color=color, lw=2.2, ls=DASH, zorder=5)
        inset.plot(x, approx / exact, color=color, lw=1.8)
    inset.axhline(1.0, color="0.6", lw=1.0, zorder=0)
    inset.set_xscale("log")
    inset.set_xlim(1e2, 1)
    inset.set_ylim(RATIO_YLIM)
    inset.set_xticks([1e2, 10, 1], ["$-10^2$", "$-10$", "$-1$"])
    inset.set_yticks([0.1, 0.5, 1, 2, 5], ["0.1", "0.5", "1", "2", "5"])
    inset.minorticks_off()
    inset.set_title("Approx. / exact", fontsize=12, pad=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(TAIL_XLIM)
    ax.set_ylim(TAIL_YLIM)
    ax.set_xticks([1e2, 1e1, 1], ["$-10^2$", "$-10$", "$-1$"])
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.minorticks_off()
    ax.set_xlabel(r"$\Delta \,/\, R\sigma$")
    ax.set_ylabel(r"$R\sigma\, p(\Delta)$")
    ax.set_title("Del. tail (heavy-tailed FGM)")


def report_expansion():
    """Largest error of the far-field approximation in the bulk, and its ratio to the exact tail."""
    x = np.linspace(-BULK_XLIM, BULK_XLIM, 801)
    for mu in EXPANSION_MUS:
        exact = exact_scaled(x, EXPANSION_N, EXPANSION_EPS, mu)
        error = np.abs(far_field(x, EXPANSION_N, EXPANSION_EPS, mu) - exact).max() / exact.max()
        print(f"  C  mu={mu}: max |error| / peak {error:.1%}")
        t = np.array([-10.0, -20.0, -100.0, -1000.0])
        ratio = (far_field(t, EXPANSION_N, EXPANSION_EPS, mu)
                 / exact_scaled(t, EXPANSION_N, EXPANSION_EPS, mu))
        print(f"  D  mu={mu}: approx/exact at x = {t}: {np.round(ratio, 3)}")


# ──────────────────────────────────── Main ────────────────────────────────────
def main(refresh=False):
    sims = cmn_simcache.load_or_simulate(__file__, SPEC, simulate, refresh=refresh)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4))
    fig.subplots_adjust(wspace=0.32, hspace=0.5)
    for ax, label in zip(axes.flat, "ABCD"):
        apply_axis_style(ax, label)
    plot_canonical_panel(axes[0, 0], sims["canonical"])
    plot_heavy_panel(axes[0, 1], sims["heavy"])
    plot_bulk_panel(axes[1, 0])
    plot_tail_panel(axes[1, 1])
    report_expansion()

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
