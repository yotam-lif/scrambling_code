r"""Figure S13: simulated scrambling -- fig2 row 1 for the SK, NK and Fisher landscapes.

One row per model -- SK (A-C), NK (D-F), FGM (G-I) -- each drawn by the same code as fig2 row 1
(``cmn/cmn_plots.py``).  There are no panel titles; the caption names the rows.

    left    fate bars: what the mutations beneficial at one time are at the other, as
            deleterious / beneficial there.  See NO NEUTRAL CLASS below.
    middle  forward: the ancestral beneficial DFE in front, where those mutations land in the
            evolved background on the raised back layer, and the full evolved DFE as a line.
    right   backward: the evolved beneficial DFE, where those mutations sat in the ancestral
            background, and the full ancestral DFE.
    In the middle and right panels the selected beneficial set is white and the DFE it lands in
    is coloured by the bars' classes, with a bin edge at zero, so the coloured areas are the
    bars' percentages.

The ancestral and evolved backgrounds are two snapshots of one walk per model (walk [k]: the
k-th of the cached set, counted from 0):
    SK   pure p = 2, N = 2000: walk [1] of 10,  at 5 % and 50 % of its flips;
    NK   N = 2000, K = 32:     walk [2] of 10,  at 5 % and 50 % of its flips;
    FGM  n = 4, m = 4000, sigma = 0.05, seed 1, ``Fisher.relax(revert=False)``: at 80 % and
         90 % of the walk.

NO NEUTRAL CLASS.  Fig2 calls an effect neutral when |s| <= 0.015, Couce et al.'s own cut, set
by what their assay can resolve.  The simulations have no measurement noise, so that rationale
has no analogue here, and any band would be a free choice.  The bars therefore split at zero:
beneficial above it, deleterious below, and the legend names only those two classes.  No
simulated effect is exactly zero.

SIMULATIONS.  All three walks are run here on the first call and cached (``cmn_simcache``):
the SK and NK walk sets in cache/shared/ (``cmn_sims.pspin_walks``:
pspin_N2000_P2_reps10_float32_seed1.pkl, shared with figS2; ``cmn_sims.nk_walks``:
nk_N2000_K32_reps10_seed20261218.pkl), the FGM walk in cache/figS13_scrambling_sim_res.pkl.
Later calls load them; --refresh reruns them, --workers sets the number of processes.

Run from anywhere:  python code_figs/figS13_scrambling_sim_res.py
Output:             figs_paper/figS13_scrambling_sim_res.pdf
"""

import argparse
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn.cmn_plots import (  # noqa: E402  (shared with fig2 row 1)
    FATE_CLASSES, SOFT_FATE_COLORS, create_fate_bars, create_overlapping_dfes,
    plain_histogram, style_dfe_axes, zero_aligned_histogram,
)
from cmn import cmn_scatter, cmn_simcache, cmn_sims  # noqa: E402


# Every DFE is plotted as the raw (absolute) fitness effect ΔF, NOT as a selection
# coefficient -- no effect is divided by the fitness at that point in the walk. Per model:
#   * FGM   : ΔF_i = w(r + delta_i) - w(r) along the SSWM walk of Fisher.relax (revert=False:
#             a locus chosen again adds delta_i again), recomputed
#             at the two steps from the cached trajectory (cmn_sims.fgm_dfes).
#   * p-spin: ΔF_i for flipping each spin i, as recorded along the walk (dfes[k] is the DFE
#             after k flips).
#   * NK    : the same, from cmn_nk.relax_nk_incremental. NK fitness is extensive (the sum
#             of f_i over loci), like the p-spin's sum over interactions, so the two models
#             are on the same scale without any rescaling.


def auto_xlim(dfe1, dfe2, q=99.0):
    """Pick a symmetric x-limit from the beneficial (positive) effects of both DFEs.

    Uses the ``q``-th percentile so a single outlier does not blow up the box.
    Returns a positive float; falls back to 1.0 if there are no positive effects.
    """
    vals = np.concatenate([np.asarray(dfe1, float), np.asarray(dfe2, float)])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return 1.0
    return float(np.percentile(vals, q))


# FGM parameters
FGM_N = 4
FGM_SIGMA = 0.05
FGM_M = 4 * 10 ** 3
FGM_RANDOM_STATE = 1
FGM_T1 = 0.8
FGM_T2 = 0.9
FGM_XLIM = 0.08  # x-axis half-width of the fitness-effect (ΔF) box
FGM_AXIS_ORDER = -2  # power of ten pulled out of the x tick labels

# FGM walk, cached in cache/figS13_scrambling_sim_res.pkl
FGM_PARAMS = cmn_sims.fgm_params(n=FGM_N, sigma=FGM_SIGMA, m=FGM_M)
SPEC = {"fgm": FGM_PARAMS, "fgm_seed": FGM_RANDOM_STATE}

# p-spin parameters: walk SK_ENTRY of cmn_sims.pspin_walks(SK_N, 2, SK_REPS)
SK_N, SK_REPS = 2000, 10
SK_ENTRY = 1
SK_T1 = 0.05
SK_T2 = 0.5
SK_XLIM = 12  # x-axis half-width of the fitness-effect (ΔF) box
SK_AXIS_ORDER = 0

# NK parameters: walk NK_ENTRY of cmn_sims.nk_walks(NK_N, NK_K, NK_REPS)
NK_N, NK_K, NK_REPS = 2000, 32, 10
NK_ENTRY = 2
NK_T1 = 0.05
NK_T2 = 0.5
NK_XLIM = 40  # x-axis half-width of the fitness-effect (ΔF) box
NK_AXIS_ORDER = 0

# Output parameters
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figs_paper")
OUTPUT_FILE = "figS13_scrambling_sim_res.pdf"


# Histogram bins per curve: the simulated DFEs hold ~2000 effects and their beneficial
# subsets a few hundred, so fewer bins than fig2's tens of thousands of Couce segments.
SIM_BINS = {"forward_subset": 15, "forward_anchor": 8, "forward_backdrop": 15,
            "backward_subset": 10, "backward_anchor": 10, "backward_backdrop": 15}
# No measurement noise, so every curve is a plain density histogram; the two landing DFEs, which
# are coloured by class, get a bin edge at zero.
SIM_HISTOGRAMS = {**dict.fromkeys(SIM_BINS, plain_histogram),
                  "forward_subset": zero_aligned_histogram,
                  "backward_anchor": zero_aligned_histogram}
# The two walk snapshots (T1, T2 above) are the ancestral and evolved backgrounds, named as
# in fig2.
BACKGROUND_LABELS = ("anc.", "evo.")


def fate_caption(forward):
    """The fate bar's title, worded as fig2's: where the effects are read, and selected."""
    target, source = BACKGROUND_LABELS[::-1] if forward else BACKGROUND_LABELS
    return (f"Mutation effects measured in {target} background,\n"
            f"conditioned on being beneficial in {source} background")


def main(refresh=False):
    cmn_scatter.apply_style()

    # fig2's row-1 layout, three rows deep: explicit spacer rows rather than hspace, and the fate
    # bars widened into the free left margin.
    fig = plt.figure(figsize=(18, 16.5))
    gs = GridSpec(5, 3, figure=fig, wspace=0.36, hspace=0.0,
                  height_ratios=(1.0, 0.28, 1.0, 0.28, 1.0))
    axes = np.array([[fig.add_subplot(gs[2 * row, col]) for col in range(3)]
                     for row in range(3)])
    panel_positions = [ax.get_position().frozen() for ax in axes.ravel()]
    for row in range(3):
        fate_position = axes[row, 0].get_position()
        extra_width = 0.055
        axes[row, 0].set_position([fate_position.x0 - extra_width, fate_position.y0,
                                   fate_position.width + extra_width, fate_position.height])

    # FGM simulation
    walk = cmn_simcache.load_or_simulate(
        __file__, SPEC, lambda spec: cmn_sims.fgm_walk((FGM_PARAMS, FGM_RANDOM_STATE)),
        refresh=refresh)
    n_dfes = len(walk["flips"]) + int(walk["at_peak"])      # len(dfes) of Fisher.relax
    ind1 = int(FGM_T1 * (n_dfes - 1))
    ind2 = int(FGM_T2 * (n_dfes - 1))
    # Raw fitness effects ΔF_i = w(r + delta_i) - w(r) at phenotypes traj[ind1], traj[ind2].
    fgm_dfe1, fgm_dfe2 = cmn_sims.fgm_dfes(walk, FGM_PARAMS, (ind1, ind2))

    # SK data
    data_entry = cmn_sims.pspin_walks(SK_N, 2, SK_REPS, refresh=refresh)[SK_ENTRY]
    flip_seq = data_entry["flip_seq"]
    ind1 = int(SK_T1 * (len(flip_seq) - 1))
    ind2 = int(SK_T2 * (len(flip_seq) - 1))
    # Raw fitness effects ΔF_i for flipping each spin i, after ind1 and ind2 flips.
    sk_dfe1 = np.asarray(data_entry["dfes"][ind1], dtype=float)
    sk_dfe2 = np.asarray(data_entry["dfes"][ind2], dtype=float)

    # NK data (extensive effects, no rescaling)
    data_entry = cmn_sims.nk_walks(NK_N, NK_K, NK_REPS, refresh=refresh)[NK_ENTRY]
    flip_seq = data_entry["flip_seq"]
    dfes = data_entry["dfes"]
    ind1 = int(NK_T1 * (len(flip_seq) - 1))
    ind2 = int(NK_T2 * (len(flip_seq) - 1))
    nk_dfe1 = np.asarray(dfes[ind1], dtype=float)
    nk_dfe2 = np.asarray(dfes[ind2], dtype=float)

    # One row per model: (name for the printout, ancestral DFE, evolved DFE, x half-width,
    # x tick order).
    ROWS = (
        ("SK", sk_dfe1, sk_dfe2, SK_XLIM, SK_AXIS_ORDER),
        ("NK", nk_dfe1, nk_dfe2, NK_XLIM, NK_AXIS_ORDER),
        ("FGM", fgm_dfe1, fgm_dfe2, FGM_XLIM, FGM_AXIS_ORDER),
    )
    fate_summaries = []
    for row_axes, (model, dfe1, dfe2, xlim, order) in zip(axes, ROWS):
        fate_summaries.append((model, create_fate_bars(
            row_axes[0], dfe1, dfe2, labels=BACKGROUND_LABELS, neutral_band=None,
            caption=fate_caption, colors=SOFT_FATE_COLORS)))
        create_overlapping_dfes(
            row_axes[1], row_axes[2], dfe1, dfe2, SIM_HISTOGRAMS,
            headroom=lambda ylim: 0.1 * ylim, xlim=xlim, bins=SIM_BINS, axis_order=order,
            xlabel=r"Fitness effect $(\Delta)$", class_band=0.0,
            class_colors=SOFT_FATE_COLORS)

    for index, (ax, label) in enumerate(zip(axes.ravel(), "ABCDEFGHI")):
        position = panel_positions[index]
        fig.text(position.x0 - 0.30 * position.width, 1.15, label,
                 transform=mpl.transforms.blended_transform_factory(fig.transFigure, ax.transAxes),
                 fontsize=18, fontweight="heavy", va="top", ha="left")
        style_dfe_axes(ax)

    # Save the figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    for model, summary in fate_summaries:
        for n, counts, src, dst in summary:
            print(f"{model}: beneficial at {src} (n={n}), measured at {dst}:  "
                  + "  ".join(f"{name} {c} ({100 * c / n:.1f}%)"
                              for name, c in zip(FATE_CLASSES, counts) if name != "Neutral"))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cmn_simcache.add_cache_args(parser)
    args = parser.parse_args()
    cmn_simcache.set_workers(args.workers)
    main(refresh=args.refresh)
