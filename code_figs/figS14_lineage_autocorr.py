#!/usr/bin/env python3
"""Figure S14. Measured and simulated Pearson correlations for All and Bulk.

The LB plateau reference is step 20, as in Figure 4. Only walks that reach
this step contribute. DM25 uses each interval's observed substitution count.
Dots show measured minus simulated mean. Bars show one population SD of the
pooled walk × noise replicates on each side of the dot.

Run from anywhere with python code_figs/figS14_lineage_autocorr.py.
"""
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cmn import cmn_exper, cmn_pdf, cmn_walkpanel, cmn_walksim
from cmn.cmn_scatter import limdi_half_max_cut, R_LABELS

cmn_pdf.inline_pdf_colors()
mpl.rcParams.update({'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
OUTPUT = ROOT / "figs_paper" / "figS14_lineage_autocorr.pdf"

# Keep the groups aligned with the printed headers. Omit the two LB
# populations flagged for assay quality (Ara-2 and Ara+4).
GROUPS = (
    ("REL606", "LB", [f"limdi_REL606_Ara-{i}" for i in (1, 3, 4, 5, 6)]),
    ("REL607", "LB", [f"limdi_REL607_Ara+{i}" for i in (1, 2, 3, 5, 6)]),
    ("ARA+2", "DM25", ["couce_0K_2K", "couce_0K_15K", "couce_2K_15K"]),
)


def readouts():
    """Return row labels and an array indexed by row, subset and statistic."""
    fractions = {"LB": (0., limdi_half_max_cut()), "DM25": cmn_exper.DM25_EXCLUSIONS}
    labels, values = [], []
    for _, medium, keys in GROUPS:
        for key in keys:
            t = cmn_walksim.TRANSITIONS[key]
            cuts = fractions[medium]
            step = t.substitutions if t.read_at == "substitutions" else 20
            # curves() preserves the final requested step without smoothing.
            curves = cmn_walkpanel.curves(cmn_walksim.find_cache(t), step, cuts)
            if curves["times"][-1] != step:
                raise ValueError(f"{key} cache ends before step {step}")
            measured = cmn_walksim.empirical_ladder(cmn_walksim.noise_profile(t), cuts)
            mean = curves["observed"][-1]
            sd = curves["upper"][-1] - mean
            values.append(np.column_stack(([measured[k] for k in curves["keys"]], mean, sd)))
            labels.append(t.evolved.replace("-", "−") if medium == "LB"
                          else f"{t.ancestor} → {t.evolved}")
    return labels, np.array(values)


def differences(labels, values):
    """Plot measured minus simulated Pearson rho with ±1 pooled simulation SD."""
    fig = plt.figure(figsize=(515/72, 282/72))
    page = fig.add_axes([0, 0, 1, 1], xlim=(0, 515), ylim=(282, 0))
    page.axis('off')

    def text(x, y, label, size=8.4, color='black', align='center'):
        page.text(x, y, label, fontsize=size, color=color, ha=align, va='center',
                  fontfamily='DejaVu Sans')

    def rule_at(x1, x2, y, color='#c6c6c6', width=.5):
        page.plot([x1, x2], [y, y], color=color, lw=width, solid_capstyle='butt')

    ys = np.r_[np.arange(5)*15+48, np.arange(5)*15+134, np.arange(3)*15+220]
    for y in [35, 121, 207]:
        rule_at(6, 509, y)
    for y, (group, medium, _) in zip([78, 164, 235], GROUPS):
        text(25, y-6, group)
        text(25, y+6, f'({medium})')
    for label, y in zip(labels, ys):
        text(101, y, label.upper(), align='right')

    for j, left in enumerate([110, 316]):
        color = cmn_walkpanel.CURVE_COLORS[j]
        subset = R_LABELS[j]
        text(left+96, 10, rf'$\rho_{{{subset}}}$', 12, color)
        rule_at(left, left+78, 10, color, .85)
        rule_at(left+114, left+193, 10, color, .85)
        for x, title in [(14, 'Exper.'), (47, 'Sim.'), (133, 'Difference (Exper. − Sim.)')]:
            text(left+x, 26, title)

        # Match the detached x-axis and light grid of Fig. 4 at final print size.
        ax = fig.add_axes([(left+73)/515, 21/282, 120/515, 226/282])
        ax.set(xlim=(-.35, .15), ylim=(261, 35), yticks=[])
        cmn_walkpanel.style_axis(ax)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_position(('outward', 2))
        ax.spines['bottom'].set_linewidth(.75)
        ax.set_xticks([-.3, -.2, -.1, 0, .1], ['−0.3', '−0.2', '−0.1', '0', '0.1'],
                      fontfamily='DejaVu Sans')
        ax.tick_params(axis='x', length=4, width=.75, pad=2, labelsize=8.2)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=cmn_walkpanel.GRID_COLOR, lw=.45)
        ax.axvline(0, color='#555555', lw=.8, ls=(0, (3, 2)))
        ax.patch.set_visible(False)
        for y, (meas, mu, sd) in zip(ys, values[:, j]):
            text(left+14, y, f'{meas:.3f}')
            text(left+47, y, f'{mu:.3f}')
            ax.errorbar(meas-mu, y, xerr=sd, fmt='o', color=color, ms=4.5,
                        mec='white', mew=.45, elinewidth=1.05, capsize=1.85, zorder=3)
    return fig


def build(path=OUTPUT):
    fig = differences(*readouts())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    build()
