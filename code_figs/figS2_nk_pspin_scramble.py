r"""Collapse of the subset DFE-autocorrelation across interaction strength, at two anchor points,
for the pure p-spin model (top row) and the NK model (bottom row).

A 2x2 figure. Each panel plots the log subset-autocorrelation log rho of the DFE against a
connectivity-rescaled step, and overlays a reference line -t/tau_s.

  A  p-spin, anchored at the start of the walk (t_0 = 0%),  x = 2(p-1)*t/N,  p in {2, 3, 4}
     (N=2000 and N=1000 for p=2, N=500 for p=3, N=300 for p=4; 10 walks each, 5 for p=4).
  B  p-spin, anchored near the optimum (t_0 = 75%),          x = 2p*t/N.
  C  NK, t_0 = 0%,   x = t*K/N,  K in {4, 8} at N=2000, {16, 32} at N=1000, 64 at N=500
     (10 walks each).
  D  NK, t_0 = 75%,  x = t*K/N.

The connectivity is K for NK and p-1 for the p-spin (the number of other spins coupled to a given
site in one interaction). In every panel the reference slope is fitted: a through-origin
least-squares slope a per series (K, or p at a given N) over the plotted window, averaged over series, giving
tau_s = c N/K (NK) resp. c N/2(p-1), c N/2p (p-spin) with c = 1/a. The expected values are
c = 3/4 (t_0=0) and 1 (t_0=75%) for NK, and c = 1 for the p-spin. The dashed line is this fit,
and its legend entry gives the fitted tau_s (e.g. "Fit: tau_s = 0.71 x N/K").

Measure
-------
For one walk, anchor at step k0 (a fixed fraction of the walk length T) and keep the subset of
sites still in their anchor state at step k0+t (flipped an even number of times since the anchor).
rho(t) = corr(dF[k0][subset], dF[k0+t][subset]), rho(0) = 1, averaged over replicates in log space
(rho clipped at PEARSON_FLOOR); a step is plotted while at least PEARSON_MIN_REPS walks reach it.
The correlation is taken on the raw fitness effects dF_i. Using the selection coefficient
s_i = dF_i / F instead would rescale each step by a constant, which leaves |rho| unchanged but
flips its sign wherever F < 0 -- and a p-spin walk starts at F ~ -O(sqrt(N)) -- so the raw effects
are the only choice that keeps the t_0 = 0% anchor meaningful.

Simulations and cache
---------------------
The walks are ``cmn_sims.nk_walks`` (NK, ``cmn_nk.relax_nk_incremental``) and
``cmn_sims.pspin_walks`` (pure p-spin, float32): run on the first call and cached in
cache/shared/ (nk_N<N>_K<K>_reps10_seed20261218.pkl, pspin_N<N>_P<p>_reps<reps>_float32_seed1.pkl;
``cmn_simcache``), where other figures read them too; later calls load them. Each walk carries
its DFE at every step, so nothing is replayed here. NK effects are extensive, like the
p-spin's, and are not rescaled; the correlations do not depend on the scale anyway. The p=3 and
p=4 landscapes are large (C(N, p) couplings), so those walks run as many at a time as fit in
half of the memory, and simulating them from scratch is slow. --refresh reruns the walks,
--workers sets the number of processes.

Output: figs_paper/figS2_nk_pspin_scramble.pdf
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter
import seaborn as sns

# Repo root on path so that ``cmn`` imports.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_pdf, cmn_simcache, cmn_sims

cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows


class _FixedOrderFormatter(ScalarFormatter):
    """ScalarFormatter that pins the shared 10^n multiplier to a fixed power (e.g. 10^-2), so
    ticks read 2, 4, 6 with a '×10⁻²' offset rather than 0.02, 0.04, 0.06."""

    def __init__(self, order, **kwargs):
        super().__init__(**kwargs)
        self._fixed_order = order

    def _set_order_of_magnitude(self):
        self.orderOfMagnitude = self._fixed_order


def apply_axis_style(ax, label):
    """Bold panel letter plus the spine/tick geometry shared with the other
    figures: only the left and bottom spines, both pushed outward."""
    ax.text(
        -0.08, 1.04, label,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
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

# ───────────────────────────────────── Style ─────────────────────────────────────
plt.rcParams['font.family'] = 'sans-serif'
mpl.rcParams.update({
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
})

# ───────────────────────────────────── Configuration ─────────────────────────────────────
# NK: several K, each at its own N; connectivity = K. The walks carry their own DFE history.
NK_N = {4: 2000, 8: 2000, 16: 1000, 32: 1000, 64: 500}     # K -> N of the run
K_VALUES = sorted(NK_N)
K_COLORS = dict(zip(K_VALUES, sns.color_palette("viridis", len(K_VALUES))))

# Pure p-spin: connectivity = p-1. Each series is one (p, N) run; p=2 is shown at two sizes.
PSPIN_RUNS = [(2, 2000), (2, 1000), (3, 500), (4, 300)]
P_COLORS = dict(zip(PSPIN_RUNS, sns.color_palette("CMRmap", len(PSPIN_RUNS) + 1)))

N_REPEATS = 10
# p=4 is run with fewer replicates than the rest (C(300, 4) ~ 3.3e8 couplings per landscape).
PSPIN_REPEATS = {2: N_REPEATS, 3: N_REPEATS, 4: 5}
# Anchors computed (a superset of the two that are plotted), as fractions of the walk
# length: anchor step k0 = round(frac * T).
ANCHOR_FRACS = [0.0, 0.25, 0.5, 0.75]
PEARSON_FLOOR = 1e-3      # clip rho before taking the log
# Minimum number of walks that must still reach a step for it to be plotted (used to trim each
# anchor series). Matches the convention of the sibling scrambling scripts.
PEARSON_MIN_REPS = 3

# Anchors shown, and their index into ANCHOR_FRACS.
PANEL_FRACS = [0.0, 0.75]
ANCHOR_IDX = {f: i for i, f in enumerate(ANCHOR_FRACS)}
# Fixed x-window for both p-spin (top-row) panels, and the forced x-axis 10^n multiplier.
PSPIN_XMAX = 0.16
PSPIN_XORDER = -1
# Same explicit control for the NK (bottom-row) panels, set per anchor fraction.
# The NK reference slope is fitted over this same window.
NK_XMAX = {0.0: 0.4, 0.75: 0.4}
NK_XORDER = {0.0: -1, 0.75: -1}
# The legend entries carry both K (or p) and N, so they are set tighter to stay clear of the curves.
SERIES_LEGEND_KW = {"fontsize": 13, "handlelength": 1.2, "labelspacing": 0.25, "borderaxespad": 0.2}
# Forced 10^n y-axis multiplier per panel, so every panel carries an explicit x10^-n on the
# y-axis: order -1 for the NK panels, order -2 for both p-spin panels.
NK_YORDER = {0.0: -1, 0.75: -1}
PSPIN_YORDER = {0.0: -2, 0.75: -2}

OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS2_nk_pspin_scramble.pdf")


# ───────────────────────────────────── Autocorrelation ─────────────────────────────────────

def _finite_mean_std(values):
    """Columnwise mean/std ignoring NaNs, without all-NaN runtime warnings."""
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    counts = mask.sum(axis=0)
    mean = np.full(values.shape[1], np.nan, dtype=float)
    std = np.full(values.shape[1], np.nan, dtype=float)

    valid = counts > 0
    if np.any(valid):
        safe_vals = np.where(mask[:, valid], values[:, valid], 0.0)
        mean_valid = safe_vals.sum(axis=0) / counts[valid]
        diff = np.where(mask[:, valid], values[:, valid] - mean_valid, 0.0)
        mean[valid] = mean_valid
        std[valid] = np.sqrt((diff ** 2).sum(axis=0) / counts[valid])
    return mean, std, counts


def _pad_traces(traces):
    """Stack ragged per-walk traces into one array, NaN-padded to the longest."""
    if not traces:
        return np.empty((0, 0), dtype=float)
    max_len = max(len(trace) for trace in traces)
    padded = np.full((len(traces), max_len), np.nan, dtype=float)
    for idx, trace in enumerate(traces):
        padded[idx, :len(trace)] = trace
    return padded


def _sigma_history(init_sigma, flip_seq):
    """(T+1, N) spin configurations along the stored flip sequence."""
    sigma = np.asarray(init_sigma, dtype=np.int8).copy()
    hist = np.empty((len(flip_seq) + 1, sigma.size), dtype=np.int8)
    hist[0] = sigma
    for j, site in enumerate(flip_seq, start=1):
        sigma[int(site)] *= -1
        hist[j] = sigma
    return hist


def _subset_autocorr_from_anchor(sig_hist, dfe_hist, k0):
    """seg[t] = corr(dF_{k0}[subset], dF_{k0+t}[subset]) over the sites still in their anchor
    state at step k0+t (flipped an even number of times since the anchor). seg[0] = 1."""
    T = sig_hist.shape[0] - 1
    dfe_anchor = dfe_hist[k0]
    sig_anchor = sig_hist[k0]

    seg = np.full(T - k0 + 1, np.nan)
    seg[0] = 1.0
    for dt, t in enumerate(range(k0 + 1, T + 1), start=1):
        subset = sig_hist[t] == sig_anchor
        if subset.sum() >= 2:
            a = dfe_anchor[subset]
            b = dfe_hist[t][subset]
            if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) \
                    and np.std(a) > 1e-12 and np.std(b) > 1e-12:
                seg[dt] = float(np.corrcoef(a, b)[0, 1])
    return seg


def _anchor_curves(walks):
    """Aggregate the per-anchor subset autocorrelation over an iterable of (sig_hist, dfe_hist).

    Returns {"anchors": [...]}, one entry per ANCHOR_FRACS: the columnwise mean/std of log rho
    against steps-since-anchor, plus the number of walks still contributing at each step.
    """
    anchor_traces = [[] for _ in ANCHOR_FRACS]
    for sig_hist, dfe_hist in walks:
        T = sig_hist.shape[0] - 1
        for a, frac in enumerate(ANCHOR_FRACS):
            k0 = min(T, max(0, int(round(frac * T))))
            anchor_traces[a].append(_subset_autocorr_from_anchor(sig_hist, dfe_hist, k0))

    anchors = []
    for a, frac in enumerate(ANCHOR_FRACS):
        arr = _pad_traces(anchor_traces[a])
        with np.errstate(divide="ignore", invalid="ignore"):
            logv = np.log(np.clip(arr, PEARSON_FLOOR, None))
        logv[~np.isfinite(arr) | (arr <= 0)] = np.nan
        mean_logv, std_logv, counts = _finite_mean_std(logv)
        anchors.append({"frac": frac, "mean_logv": mean_logv, "std_logv": std_logv,
                        "counts": counts, "n_reps": len(anchor_traces[a])})
    return {"anchors": anchors}


# ───────────────────────────────────── Walk readers ─────────────────────────────────────

def _walk_histories(walks):
    """(sig_hist, dfe_hist) per walk of cmn_sims (which records the DFE at every step)."""
    for entry in walks:
        flip_seq = np.asarray(entry["flip_seq"], dtype=int)
        yield _sigma_history(entry["init_sigma"], flip_seq), np.asarray(entry["dfes"], float)


def load_curves(refresh=False):
    """{"nk": {K: result}, "pspin": {(p, N): result}}: the per-anchor curves of the walks."""
    curves = {"nk": {}, "pspin": {}}
    for k in K_VALUES:
        walks = cmn_sims.nk_walks(NK_N[k], k, N_REPEATS, refresh=refresh)
        curves["nk"][k] = _anchor_curves(_walk_histories(walks))
    for p, n in PSPIN_RUNS:
        walks = cmn_sims.pspin_walks(n, p, PSPIN_REPEATS[p], refresh=refresh)
        curves["pspin"][(p, n)] = _anchor_curves(_walk_histories(walks))
    return curves


# ───────────────────────────────────── Plotting ─────────────────────────────────────

def _trim_anchor(anchors, anchor_idx):
    """Return (t, mean_logv) for one anchor, trimmed to steps reached by >= PEARSON_MIN_REPS reps."""
    a = anchors[anchor_idx]
    counts = a["counts"]
    enough = np.flatnonzero(counts >= PEARSON_MIN_REPS)
    last = int(enough[-1]) if enough.size else 0
    t = np.arange(last + 1)
    return t, a["mean_logv"][:last + 1]


def plot_panel(ax, series, a, title, xlabel, line_label, xmax, show_ylabel=True,
               xorder=None, yorder=None, series_legend_kw=None):
    """One panel: log rho vs the rescaled step, plus the -a x reference line, which enters the
    legend as line_label. series_legend_kw overrides the legend's styling (e.g. a smaller font
    for long labels)."""
    handles = []
    for label, tau, y, color in series:
        m = np.isfinite(y) & (tau <= xmax)
        (h,) = ax.plot(tau[m], y[m], color=color, lw=2.0, marker="o", markersize=4,
                       label=label)
        handles.append(h)

    xs = np.linspace(0.0, xmax, 40)
    # Drawn after, and pinned above, every series; listed last in the legend.
    # Long dashes (6 on, 3 off, in units of lw): the default "--" is short enough to read as dotted.
    (h,) = ax.plot(xs, -a * xs, color="black", lw=2.0, ls=(0, (6, 3)), zorder=4, label=line_label)
    handles.append(h)

    ax.set_xlim(0, xmax)
    # rho(t_0) = 1 by construction, so the curves start at log rho = 0: pin the top of the view
    # there and let the bottom autoscale.
    ax.set_ylim(top=0.0)
    # Shared 10^n x-axis multiplier. xorder pins the power (e.g. -2); otherwise auto sci notation.
    if xorder is not None:
        fmt = _FixedOrderFormatter(xorder, useMathText=True)
        fmt.set_scientific(True)
        ax.xaxis.set_major_formatter(fmt)
    else:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    # Same shared 10^n multiplier on the y-axis. yorder pins the power; otherwise auto sci notation.
    if yorder is not None:
        fmt = _FixedOrderFormatter(yorder, useMathText=True)
        fmt.set_scientific(True)
        ax.yaxis.set_major_formatter(fmt)
    else:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.set_xlabel(xlabel)
    if show_ylabel:
        ax.set_ylabel(r"$\log\,\rho(t_0, t_0 + t)$")
    ax.set_title(title)

    # Series (K / p) plus the fitted-tau_s line, single column, lower left.
    ax.legend(handles=handles, frameon=False, loc="lower left", ncol=1,
              **(series_legend_kw or {}))


# ───────────────────────────────────── Data assembly ─────────────────────────────────────

def _nk_series(curves, frac):
    """(series, xmax) for the NK panel at anchor fraction ``frac``. x = t*K/N."""
    series = []
    for k in K_VALUES:
        n = NK_N[k]
        t, y = _trim_anchor(curves["nk"][k]["anchors"], ANCHOR_IDX[frac])
        series.append((rf"$K={k},\ N={n}$", t * k / n, y, K_COLORS[k]))
    return series, NK_XMAX[frac]


def _mean_slope(series, xmax):
    """Average over series of the through-origin least-squares slope a in log rho = -a x,
    each fitted on its plotted points (x <= xmax). log rho(0) = 0 by construction, so the line
    is pinned at the origin."""
    slopes = []
    for _, x, y, _ in series:
        m = np.isfinite(y) & (x <= xmax)
        slopes.append(-np.sum(x[m] * y[m]) / np.sum(x[m] ** 2))
    return float(np.mean(slopes)), slopes


def _fit_and_log(name, keys, series, xmax):
    """Series-averaged slope a (see _mean_slope), printed per series. log rho = -t/tau_s = -a x,
    so tau_s = (1/a) times the panel's rescaling unit (N/K, N/2(p-1) or N/2p)."""
    a, slopes = _mean_slope(series, xmax)
    print(f"  {name}: per-series slopes "
          + ", ".join(f"{key}: {s:.3f}" for key, s in zip(keys, slopes))
          + f"  -> mean {a:.3f}, tau_s coefficient {1.0 / a:.3f}")
    return a


def _pspin_series(curves, frac):
    """(series, xmax, xlabel, tau_unit) for the p-spin panel at anchor fraction ``frac``.

    The collapse variable folds in the expected p-spin decorrelation rate, which differs by regime:
      * early (t_0=0):    x = 2(p-1) t / N   (unflipped-subset rate near the start)
      * late  (t_0=0.75): x = 2 p     t / N   (rate near the optimum)
    so a collapse onto a fitted -a x with a ~ 1 confirms the expected rate.
    """
    early = (frac == 0.0)
    factor = (lambda pp: 2 * (pp - 1)) if early else (lambda pp: 2 * pp)
    xlabel = r"$t \times 2(p-1)/N$" if early else r"$t \times 2p/N$"
    tau_unit = r"N/2(p-1)" if early else r"N/2p"

    series = []
    for p, n in PSPIN_RUNS:
        t, y = _trim_anchor(curves["pspin"][(p, n)]["anchors"], ANCHOR_IDX[frac])
        series.append((rf"$p={p},\ N={n}$", t * factor(p) / n, y, P_COLORS[(p, n)]))
    return series, PSPIN_XMAX, xlabel, tau_unit


def main(refresh=False):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    curves = load_curves(refresh=refresh)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.6))
    fig.subplots_adjust(wspace=0.28, hspace=0.45)
    for ax, label in zip(axes.flat, ("A", "B", "C", "D")):
        apply_axis_style(ax, label)

    # Top row: p-spin. Bottom row: NK. Both draw the series-averaged fitted line, whose legend
    # entry gives the fitted tau_s = (1/a) x unit.
    for col, frac in enumerate(PANEL_FRACS):
        title = rf"$t_0={100 * frac:g}\%$"

        ps_series, ps_xmax, ps_xlabel, ps_unit = _pspin_series(curves, frac)
        a = _fit_and_log(f"p-spin t_0={100 * frac:g}%", [f"p={p},N={n}" for p, n in PSPIN_RUNS],
                         ps_series, ps_xmax)
        plot_panel(axes[0, col], ps_series, a, title=title,
                   xlabel=ps_xlabel,
                   line_label=rf"Fit: $\tau_s = {1.0 / a:.2f} \times {ps_unit}$",
                   xmax=ps_xmax, show_ylabel=(col == 0), xorder=PSPIN_XORDER,
                   yorder=PSPIN_YORDER[frac], series_legend_kw=SERIES_LEGEND_KW)

        nk_series, nk_xmax = _nk_series(curves, frac)
        a = _fit_and_log(f"NK t_0={100 * frac:g}%", [f"K={k}" for k in K_VALUES],
                         nk_series, nk_xmax)
        plot_panel(axes[1, col], nk_series, a, title=title,
                   xlabel=r"$t \times K/N$",
                   line_label=rf"Fit: $\tau_s = {1.0 / a:.2f} \times N/K$",
                   xmax=nk_xmax, show_ylabel=(col == 0), xorder=NK_XORDER[frac],
                   yorder=NK_YORDER[frac], series_legend_kw=SERIES_LEGEND_KW)

    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight")
    print(f"Saved figure to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cmn_simcache.add_cache_args(parser)
    args = parser.parse_args()
    cmn_simcache.set_workers(args.workers)
    main(refresh=args.refresh)
