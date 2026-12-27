#!/usr/bin/env python3
r"""Figure S15: the autocorrelation panel of Figure 4, for every lineage it does not draw.

Figure 4 shows two autocorrelation panels, chosen because each has a fitted ancestral DFE drawn
above it: REL606 -> Ara-1 and the Couce 0K -> 15K span.  This sheet is the same panel for the
REST of the walk registry, which is what says whether those two were representative or lucky.
Nothing is drawn twice: the two Figure 4 transitions are left out here.  Also left out are

  * Ara-2 and Ara+4 -- the two populations Limdi et al. themselves drop, on measurement-quality
    grounds they state before any cross-background comparison (a few insertions swept and
    biased the Ara-2 assay; Ara+4's technical replicates are poor).  TableS1 carries the
    verification, and still reports them.
  * DM25 0K -> 2K and 0K -> 15K -- both start from the 0K landscape Figure 4 already shows.
    2K -> 15K is the one DM25 interval on a landscape no other panel draws, since a walk out
    of 2K starts where the population actually was at 2K and so carries its own fit.

    Row 1  REL606 -> Ara-3, Ara-4, Ara-5, Ara-6   (LB, Limdi)
    Row 2  REL607 -> Ara+1, Ara+2, Ara+3, Ara+5   (LB, Limdi)
    Row 3  REL607 -> Ara+6 (LB, Limdi), then Ara+2 2K -> 15K (DM25, Couce), then the key

The panels run in reading order: REL606's four clones, REL607's five (so its last, Ara+6,
opens the last row), then the DM25 interval.  The clones of an ancestor descend from it, so
they are simulated on the same landscape (one FGM fit) and differ only in their observation
layer -- the matched gene set and the published per-gene errors of that particular clone, so
the spread between their curves is measurement noise and nothing else.

TITLES.  The registry label: the population and the medium, ``ARA-3 (LB)``, and for the DM25
panel its interval too, ``ARA+2 2K→15K (DM25)``.  The ancestor is not named on the sheet (the
caption gives it).

LEGEND.  One boxed key for the whole sheet, in the two empty cells of the last row: simulated
mean ± 1 SD / measured, then rho_All / rho_Bulk as fig2 and Figure 4 name the subsets. Figure 4 keeps its keys
inside a panel, but at four panels to a row there is no corner of a panel the curves leave
free.  One key serves every row because the subsets are named, not
numbered: rho_Bulk is the p* cut in LB and the 4% cut in DM25, in the same colour either way,
and the caption gives both fractions.

WHAT EACH PANEL DRAWS.  Figure 4's bottom row, through the same ``cmn_walkpanel.draw``: the
solid curve is the arithmetic mean of walks re-measured with rank-matched published errors.
The band is the mean ± 1 population SD over pooled walk × noise replicates at each step,
omitting NaNs. Stars are measured correlations. As in Figure 4, the latent (noise-free)
correlation is not drawn; it is still in the caches.

WHERE THE STARS SIT.  The t = 0 star is the ISOGENIC control -- one library against its own
two channels, nothing fixed in between -- recomputed on the panel's own |s|-ranked ladder, as
Figure 4 does; it is TableS1's ``<ancestor> green -> red`` row, and agrees with that table's
r_89 column.  It is the ceiling the panel's curves start from.  The
Couce release publishes no replicate of a timepoint, so the DM25 panel has no t = 0 star; see
the FIT-VARIANT ROWS block in TableS2 for why its fitted1/fitted2 pair is not one.

The right-hand star is placed differently in the two blocks, and the difference is the point.
An LTEE clone at 50K carries between 70 and 2600 mutations, almost all of them hitchhikers no
SSWM walk would fix, so the LB rows put their measured star at the right-hand EDGE (t = 20, as
in Figure 4), labelled with the real count: it is a plateau reference, not a claim about how
many mutations fixed.
The 2K -> 15K interval is short enough to sit inside the walk, so its star goes at the
substitution count itself.

SUBSETS.  Two per panel, as in Figure 4: the whole library (rho_All), and the library minus its
largest-|s| ancestral fraction (rho_Bulk) -- in LB the pooled Limdi half-max edge p* from Table S5
(also fig2 D-E and figs S10-S11); in DM25 4%, since the Couce effects are compact enough that a
10% cut would reach inside the bulk.

Reads the walk caches in cache/shared/fgm_ht (``cmn_walksim``); a missing one is simulated on
first use.

Run from anywhere:  python code_figs/figS15_lineage_autocorr.py
Output:             figs_paper/figS15_lineage_autocorr.pdf
"""

import os
import sys

import cmasher  # noqa: F401  (registers the cmr.* colormaps with matplotlib)
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cmn import cmn_exper, cmn_walkpanel, cmn_walksim  # noqa: E402
from cmn.cmn_scatter import R_LABELS, limdi_half_max_cut  # noqa: E402

# Figure 4's typography.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 16
mpl.rcParams['axes.labelsize'] = 16
mpl.rcParams['axes.titlesize'] = 16
mpl.rcParams['xtick.labelsize'] = 16
mpl.rcParams['ytick.labelsize'] = 16
mpl.rcParams['legend.fontsize'] = 16

OUT_DIR = os.path.join(_REPO_ROOT, "figs_paper")

# Per-medium display rules, Figure 4's: the pooled p* in LB and 4% in DM25.  ``steps`` is
# Figure 4's 20 for LB -- the walks peak after a median of about 18 steps and write NaN
# afterwards, so the last few steps already run over fewer than all 500, which the console
# reports -- while the DM25 walks are held at their peak and all contribute.
DISPLAY = {
    "LB":   {"fractions": (0.00, limdi_half_max_cut()), "steps": 20},
    # 25 rather than Figure 4's 35: the only DM25 interval left here is 2K -> 15K, whose
    # substitution count is 22, and a frame wider than the marker it carries is empty space.
    "DM25": {"fractions": cmn_exper.DM25_EXCLUSIONS, "steps": 25},
}

# Frame reaching below zero rather than clipping a star off the bottom of the sheet.  r = 1 is
# the latent starting value and r = 0 is no correlation left, so the scale is read
# against the same two landmarks Figure 4 uses.
Y_LIMITS = (-0.1, 1.0)

# What this sheet leaves out, and why.  Named here rather than imported, since figure and table
# scripts in this repo do not import one another; the module docstring argues each entry.
LIMDI_OMITTED = {"Ara-1": "drawn in Figure 4",
                 "Ara-2": "biased by sweeping insertions",
                 "Ara+4": "poor technical replicates"}
COUCE_OMITTED = {("0K", "2K"): "starts from the 0K landscape Figure 4 draws",
                 ("0K", "15K"): "drawn in Figure 4"}

# Four panels per row, in reading order; the key takes the cells left over in the last row.
COLUMNS = 4
ROWS = 3
LAST_ROW = 2
ROW_GAP = 0.42
# Two cells of room for the key, so smaller than the panel text.
KEY_FONTSIZE = 15


def control_ladder(transition, fractions):
    """The isogenic t = 0 ceiling for one ancestor: its green -> red channel pair.

    Recomputed on the same |s|-ranked ladder as every other marker, as Figure 4 does.  It is
    TableS1's ``<ancestor> green -> red`` row and agrees with that table's columns.
    """
    green, red = cmn_exper.limdi_channel_series(transition.ancestor)
    green, red = green.to_numpy(float), red.to_numpy(float)
    finite = np.isfinite(green) & np.isfinite(red)
    green, red = green[finite], red[finite]
    order = np.argsort(np.abs(green), kind="stable")
    ladder = {}
    for excluded in fractions:
        kept = order[: green.size - int(np.floor(excluded * green.size))]
        ladder[cmn_walkpanel.cut_key(excluded)] = float(
            np.corrcoef(green[kept], red[kept])[0, 1])
    return ladder


def markers_for(transition, profile, fractions, last_time):
    """``(time, ladder, note)`` triples for one panel.

    LB transitions get the isogenic ceiling at t = 0 and a plateau reference at the right-hand
    edge, labelled with the substitution count so its position cannot be read as a step count.
    DM25 intervals get their star at the substitution count itself, which is inside the walk.
    """
    measured = cmn_walksim.empirical_ladder(profile, fractions)
    if transition.read_at == "substitutions":
        return [(transition.substitutions, measured, None)]
    # No inline note on the star: at four panels to a row there is no room above it, so the
    # count is written into the panel's own corner by ``build`` instead.
    return [(0, control_ladder(transition, fractions), None),
            (last_time, measured, None)]


def panel_title(transition):
    """The registry label, e.g. ``ARA-3 (LB)`` or ``ARA+2 2K→15K (DM25)``."""
    return transition.label


def legend_entries(axis, fractions):
    """The style key's and the colour key's handles and labels, for one figure-level key.

    Built by ``cmn_walkpanel``'s own legend functions and then removed again, so the sheet's key
    cannot drift from the one Figure 4 draws.
    """
    handles, labels = [], []
    for probe in (cmn_walkpanel.style_legend(axis, latent=False),
                  cmn_walkpanel.cut_legend(axis, fractions, labels=R_LABELS)):
        handles += probe.legend_handles
        labels += [text.get_text() for text in probe.get_texts()]
        probe.remove()
    return handles, labels


def panel_grid():
    """Which registry entry sits in each cell, as ``{(row, column): transition}``.

    Reading order, ``COLUMNS`` to a row: the REL606 and then the REL607 clones, in clone order
    and minus the omitted populations, then the single surviving DM25 interval.
    """
    panels = [t for ancestor in ("REL606", "REL607") for t in cmn_walksim.TRANSITIONS.values()
              if t.dataset == "limdi" and t.ancestor == ancestor
              and t.evolved not in LIMDI_OMITTED]
    couce = [t for t in cmn_walksim.TRANSITIONS.values()
             if t.dataset == "couce" and (t.ancestor, t.evolved) not in COUCE_OMITTED]
    if len(couce) != 1:
        raise SystemExit(f"{len(couce)} DM25 intervals survive the omissions; the grid holds "
                         f"exactly one")
    panels += couce
    if len(panels) > ROWS * COLUMNS - 2:
        raise SystemExit(f"{len(panels)} panels leave no two cells for the key")
    return {divmod(index, COLUMNS): transition for index, transition in enumerate(panels)}


def build(path):
    grid = panel_grid()
    figure = plt.figure(figsize=(19.5, 13.6))
    layout = figure.add_gridspec(ROWS, COLUMNS, hspace=ROW_GAP, wspace=0.14)
    cells = {(row, column): layout[row, column]
             for row in range(ROWS) for column in range(COLUMNS)}

    axes, shared = {}, None
    for cell in sorted(grid):
        axes[cell] = shared = figure.add_subplot(cells[cell], sharey=shared)

    floor = 1.0
    for (row, column), transition in sorted(grid.items()):
        axis = axes[(row, column)]
        rules = DISPLAY[transition.medium]
        fractions = rules["fractions"]
        profile = cmn_walksim.noise_profile(transition)
        curves = cmn_walkpanel.curves(
            cmn_walksim.find_cache(transition), rules["steps"], fractions)
        last_time = int(curves["times"][-1])
        ladders = markers_for(transition, profile, fractions, last_time)
        floor = min(floor, cmn_walkpanel.draw(axis, curves, ladders, latent=False))
        # Only the last row names the x axis; the rows above keep their tick labels.
        cmn_walkpanel.finish_axis(
            axis, last_time, title=panel_title(transition),
            xlabel="Fixed background mutations" if row == LAST_ROW else "",
            ylabel="Pearson autocorrelation" if column == 0 else None,
            limits=Y_LIMITS)
        # The substitution count belongs in the corner, not on the star: at t = 20 the star is
        # a plateau reference, and writing the count beside it would read as a claim that this
        # many mutations fixed in twenty steps.
        # Under the title, in the top strip, which the r100 curves (plateauing below 0.9) leave
        # free on every LB panel.
        if transition.read_at == "plateau":
            axis.text(0.97, 0.995, f"measured at $t = {transition.substitutions}$",
                      transform=axis.transAxes, ha="right", va="top",
                      fontsize=11.5, color="#555555")
        # finish_axis restores the shared axis's tick labels; switch them off again.
        axis.tick_params(axis="y", labelleft=(column == 0))
        axis.tick_params(axis="x", labelbottom=True)
        measured = ladders[-1][1]
        simulated = curves["observed"][ladders[-1][0]]
        print(f"{transition.key:22s} {transition.medium:5s} "
              + "  ".join(f"{key}: meas {measured[key]:+.3f} / sim {value:+.3f}"
                          for key, value in zip(curves["keys"], simulated))
              + f"   walks alive {curves['surviving'][-1]}/{curves['walks']}")

    axes[(0, 0)].set_ylim(*Y_LIMITS)
    if floor < Y_LIMITS[0]:
        print(f"note: lowest drawn value is {floor:+.3f}, clipped by the "
              f"[{Y_LIMITS[0]}, {Y_LIMITS[1]}] y limits")

    # One boxed key for the sheet, centred in the empty cells of the last row.
    empty = [cells[(LAST_ROW, column)].get_position(figure)
             for column in range(COLUMNS) if (LAST_ROW, column) not in grid]
    centre = ((empty[0].x0 + empty[-1].x1) / 2, (empty[0].y0 + empty[0].y1) / 2)
    key = figure.legend(*legend_entries(axes[(0, 0)], DISPLAY["LB"]["fractions"]),
                        loc="center", bbox_to_anchor=centre, ncol=2, frameon=True,
                        fontsize=KEY_FONTSIZE, markerscale=1.3, handlelength=3.0,
                        columnspacing=3.0, labelspacing=0.8, borderpad=1.1,
                        fancybox=False)
    key.get_frame().set(edgecolor="#555555", linewidth=1.0)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {path}")


def main():
    build(os.path.join(OUT_DIR, "figS15_lineage_autocorr.pdf"))


if __name__ == "__main__":
    main()
