r"""Figure S7: choosing the partition between the correlated tail and the scrambled bulk.

Illustrates the SI section "Separating the bulk" (sections_si/8-separating_bulk.tex in the paper
repo).  Mutations are ranked by |ancestral effect|, the largest P percent are excluded, and the
Pearson rho between ancestral and evolved effects is recomputed on what is left.

    A  One LB lineage (REL606 -> ARA-3, not shown in figs 2, S10), drawn as in fig 2D-F: a
       density map with the bulk at the P used in the paper outlined.  The large-effect tail
       follows the identity line, the bulk is a cloud at the origin.
    B  The LB rate drho/dP against P.  P* is where the mean falls fastest, and the
       partition P is the first point past P* where the rate is below half its maximum.  The
       band is the 95% bootstrap interval of P.
    C  rho against P for the ten retained LB lineages (grey) and their mean (dark red).
    D  drho/dP for DM25 (Couce Ara+2 lineage).  It is steepest at the smallest P at which
       the rate is defined, so there is no interior P* and the rule cannot be applied; the
       dashed line is the P = 4% chosen by eye.

NOTATION follows the SI text: P* is the steepest point and P the partition.  Table S5 and the
other scripts in this repo call the partition ``p_star``.

METHOD.  P runs over 0-30% in steps of 0.05 points and the rate is a centred difference over one
point on either side, so it is defined on 1-29%.  Excluding P percent of n genes removes
floor(P n / 100) of them, as in ``cmn_scatter`` and Table S1.  The interval comes from resampling
matched gene pairs with replacement within each lineage, N_BOOTSTRAP times.

TABLE S5.  data/TableS5_limdi_half_max.csv holds P for every lineage and for the mean ("pooled"),
which is the cut figs 2, 4, S10, S11, S15 and Table S1 read.  ``--write-table`` rewrites it; without
the flag the script stops if the pooled row disagrees with the P it finds.  cmn_walksim stores the
same cut in TAIL_EXCLUSIONS, so a new pooled P also means new walk caches.

Run from anywhere:  python code_figs/figS7_separating_bulk.py [--write-table]
Inputs:             data/data_limdi/, data/data_couce/
Output:             figs_paper/figS7_separating_bulk.pdf, and Table S5 with --write-table
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_exper, cmn_pdf, cmn_plots, cmn_scatter  # noqa: E402

cmn_scatter.apply_style()
cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows

OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS7_separating_bulk.pdf")

# ───────────────────────────────────── Parameters ────────────────────────────────
STEP = 0.05                                  # percentage points
HALF_WINDOW = 20                             # steps on either side: one percentage point
P_GRID = STEP * np.arange(601)               # 0-30%
N_BOOTSTRAP = 1000
SEED = 0

EXAMPLE = ("REL606", "Ara-3")                # panel A
LB_EXCLUDED = ("Ara-2", "Ara+4")             # dropped by Couce et al. on quality grounds

DM25_TRANSITIONS = (("0K", "2K"), ("0K", "15K"), ("2K", "15K"))
DM25_P = 100 * cmn_exper.DM25_EXCLUSIONS[1]

LINEAGE_COLOR = "#BDBDBD"
MEAN_COLOR = "#941F1F"                       # dark red for the LB mean in B and C
GUIDE_COLOR = "#444444"
ANNOT_FS = 15
BULK_LEADER = (8, 55)                        # panel A, as in fig 2E
RATE_LIMITS = (-0.150, 0.030)
RATE_LABEL_Y = -0.141                        # below every trace


# ───────────────────────────────────── Analysis ──────────────────────────────────
def matched_pair(early, late):
    """Effects in two backgrounds, over the mutations measured in both."""
    shared = early.index.intersection(late.index)
    return early.loc[shared].to_numpy(float), late.loc[shared].to_numpy(float)


def exclusion_curve(x, y):
    """Pearson rho of (x, y) after excluding the P_GRID percent of pairs with the largest |x|."""
    order = np.argsort(np.abs(x), kind="stable")
    x, y = x[order] - x.mean(), y[order] - y.mean()
    # The 1e-9 keeps an exact whole number of genes from being floored to the one below.
    kept = x.size - np.floor(P_GRID / 100 * x.size + 1e-9).astype(int)
    mean_x, mean_y, mean_xy, mean_xx, mean_yy = (
        np.cumsum(v)[kept - 1] / kept for v in (x, y, x * y, x * x, y * y))
    return ((mean_xy - mean_x * mean_y)
            / np.sqrt((mean_xx - mean_x**2) * (mean_yy - mean_y**2)))


def rate_of_change(r):
    """drho/dP per percentage point; NaN where the centred window leaves the grid."""
    rate = np.full(r.size, np.nan)
    rate[HALF_WINDOW:-HALF_WINDOW] = ((r[2 * HALF_WINDOW:] - r[:-2 * HALF_WINDOW])
                                      / (2 * HALF_WINDOW * STEP))
    return rate


def partition(rate):
    """Grid indices of the steepest point P* and of the half-maximum partition P."""
    steepest = int(np.nanargmin(rate))
    return steepest, steepest + int(np.argmax(rate[steepest:] > rate[steepest] / 2))


def bootstrap_interval(pairs):
    """95% interval of the partition of the mean curve, resampling genes within each lineage."""
    rng = np.random.default_rng(SEED)
    edges = []
    for _ in range(N_BOOTSTRAP):
        draws = [(pair, rng.integers(0, pair[0].size, pair[0].size)) for pair in pairs]
        mean_r = np.mean([exclusion_curve(x[i], y[i]) for (x, y), i in draws], axis=0)
        edges.append(P_GRID[partition(rate_of_change(mean_r))[1]])
    return np.percentile(edges, [2.5, 97.5])


def write_table(pairs, p_pooled, interval):
    """Table S5: P and its 95% interval for every lineage, then for the mean curve."""
    with open(cmn_scatter.HALF_MAX_TABLE, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["lineage", "n_genes", "p_star", "p_star_lo", "p_star_hi", "excluded"])
        for name, pair in pairs.items():
            p = P_GRID[partition(rate_of_change(exclusion_curve(*pair)))[1]]
            row = [f"{value:.4g}" for value in (p, *bootstrap_interval([pair]))]
            writer.writerow([name, pair[0].size, *row, "yes" if name in LB_EXCLUDED else ""])
        writer.writerow(["pooled", "", *(f"{value:.4g}" for value in (p_pooled, *interval)), ""])
    print(f"Saved: {cmn_scatter.HALF_MAX_TABLE}")


# ───────────────────────────────────── Drawing ───────────────────────────────────
def draw_partition(ax, p, interval):
    ax.axvspan(*interval, color=GUIDE_COLOR, alpha=0.13, lw=0, zorder=0)
    ax.axvline(p, color=GUIDE_COLOR, lw=1.5, ls="--", zorder=2)


def draw_mean(ax, values, marked):
    """The mean curve, with a dot at each grid index in ``marked``."""
    ax.plot(P_GRID, values, color=MEAN_COLOR, lw=3, zorder=5)
    ax.plot(P_GRID[marked], values[marked], "o", ms=10, mfc=MEAN_COLOR, mec="white", mew=1.5,
            zorder=7)


def finish_curve_axes(ax, ylabel, title):
    ax.set_box_aspect(1)
    ax.set_xlim(0, 30)
    ax.set_xticks(range(0, 31, 10))
    ax.set_xlabel(r"Excluded mutations, $P$ (%)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)


def main():
    parser = argparse.ArgumentParser(description="Figure S7: separating the bulk")
    parser.add_argument("--write-table", action="store_true", help="also rewrite Table S5")
    args = parser.parse_args()

    pairs = {evolved: matched_pair(cmn_exper.limdi_gene_series(ancestor),
                                   cmn_exper.limdi_gene_series(evolved))
             for ancestor, clones in cmn_exper.LIMDI_EVOLVED.items() for evolved in clones}
    retained_pairs = [pair for name, pair in pairs.items() if name not in LB_EXCLUDED]
    retained = [exclusion_curve(*pair) for pair in retained_pairs]
    mean_r = np.mean(retained, axis=0)
    mean_rate = rate_of_change(mean_r)
    steepest, edge = partition(mean_rate)
    p_steepest, p_edge = P_GRID[steepest], P_GRID[edge]
    interval = bootstrap_interval(retained_pairs)
    print(f"LB mean: p* = {p_steepest:.2f}%, p = {p_edge:.2f}% "
          f"(95% CI {interval[0]:.2f}-{interval[1]:.2f}%), "
          f"r {mean_r[0]:.3f} -> {mean_r[edge]:.3f} at p -> {mean_r[-1]:.3f} at 30%")
    if args.write_table:
        write_table(pairs, p_edge, interval)
    elif not np.isclose(p_edge / 100, cmn_scatter.limdi_half_max_cut()):
        raise SystemExit("Table S5's pooled p differs; rerun with --write-table")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 13.5))
    fig.subplots_adjust(wspace=0.36, hspace=0.36)
    ax_scatter, ax_rate, ax_r, ax_dm25 = axes.flat

    # A: what the partition separates
    x, y = pairs[EXAMPLE[1]]
    correlations, _ = cmn_scatter.scatter_panel(
        ax_scatter, x, y, "", r"Ancestral effect $(s)$", r"Evolved effect $(s)$",
        (cmn_scatter.SCATTER_FLOOR, cmn_scatter.envelope_limits(x, y)[1]),
        exclusions=(0.0, p_edge / 100), r_labels=cmn_scatter.R_LABELS, show_inset=False)
    cmn_scatter.finish_density_panel(ax_scatter, x, y, correlations, leader=BULK_LEADER)

    # B: the half-maximum rule
    for r in retained:
        ax_rate.plot(P_GRID, rate_of_change(r), color=LINEAGE_COLOR, lw=1.0, alpha=0.7, zorder=1)
    draw_partition(ax_rate, p_edge, interval)
    draw_mean(ax_rate, mean_rate, [steepest, edge])
    for level, label in ((mean_rate[steepest], "steepest"),
                         (mean_rate[steepest] / 2, "half of steepest")):
        ax_rate.axhline(level, color=GUIDE_COLOR, lw=1.2, ls=":", zorder=2)
        ax_rate.text(29.8, level - 0.002, label, fontsize=ANNOT_FS, ha="right", va="top")
    ax_rate.annotate(rf"$P^*={p_steepest:.2f}\%$", (p_steepest, mean_rate[steepest]),
                     xytext=(0.6, RATE_LABEL_Y), fontsize=ANNOT_FS, va="center",
                     arrowprops={"arrowstyle": "-", "color": GUIDE_COLOR, "lw": 1.0,
                                 "shrinkB": 6})
    ax_rate.text(p_edge + 0.9, RATE_LABEL_Y, rf"$P={p_edge:.2f}\%$", fontsize=ANNOT_FS, va="center")
    ax_rate.set_ylim(*RATE_LIMITS)
    finish_curve_axes(ax_rate, r"Rate of change, $d\rho/dP$ (per %)", "LB, ten lineages")

    # C: rho falls while the tail is removed, then flattens
    for r in retained:
        ax_r.plot(P_GRID, r, color=LINEAGE_COLOR, lw=1.2, zorder=1)
    draw_partition(ax_r, p_edge, interval)
    draw_mean(ax_r, mean_r, [edge])
    ax_r.text(p_edge + 0.9, 0.93, rf"$P={p_edge:.2f}\%$", fontsize=ANNOT_FS, va="center")
    ax_r.set_ylim(0, 1)
    ax_r.legend(handles=[Line2D([], [], color=LINEAGE_COLOR, lw=1.5, label="Single lineage"),
                         Line2D([], [], color=MEAN_COLOR, lw=3, label="Mean")],
                loc="upper right", bbox_to_anchor=(1.03, 0.88), frameon=False)
    finish_curve_axes(ax_r, r"Pearson correlation, $\rho$", "LB, ten lineages")

    # D: no interior maximum in DM25
    colors = plt.cm.viridis(np.linspace(0.12, 0.76, len(DM25_TRANSITIONS)))
    for (early, late), color in zip(DM25_TRANSITIONS, colors):
        rate = rate_of_change(exclusion_curve(*matched_pair(
            cmn_exper.load_couce_segment_series(early), cmn_exper.load_couce_segment_series(late))))
        ax_dm25.plot(P_GRID, rate, color=color, lw=2.2, label=f"{early} → {late}")
        print(f"DM25 {early} -> {late}: steepest at {P_GRID[np.nanargmin(rate)]:.2f}% "
              f"(rate defined from {P_GRID[HALF_WINDOW]:.0f}%)")
    ax_dm25.axvline(DM25_P, color=GUIDE_COLOR, lw=1.5, ls="--", zorder=1)
    ax_dm25.text(DM25_P + 0.9, RATE_LABEL_Y, rf"$P={DM25_P:.0f}\%$", fontsize=ANNOT_FS, va="center")
    ax_dm25.set_ylim(*RATE_LIMITS)
    ax_dm25.legend(loc="center right", frameon=False)
    finish_curve_axes(ax_dm25, r"Rate of change, $d\rho/dP$ (per %)", "ARA+2 (DM25)")

    for ax, label in zip(axes.flat, "ABCD"):
        cmn_scatter.style_scatter_axes(ax)
        cmn_scatter.panel_label(ax, label)
    cmn_plots.arrow_title(ax_scatter, f"{EXAMPLE[1].upper()} (LB), 0K", "50K")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
