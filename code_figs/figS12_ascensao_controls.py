r"""Figure S12: within-experiment Ascensao controls -- fig2 D in a second dataset.

Fig2 D is an isogenic control built from the Limdi assay's two reference channels.  The
Ascensao release supports the same control by a different route: each strain in each
experiment was fit twice, once per biological replicate, and replicate 1 against replicate 2
is one genotype, one library and one condition with nothing between the two numbers but assay
noise.  No evolution, so whatever decorrelation these panels show is measurement error, and it
is what calibrates the ancestor-to-evolved panels of fig S11.

    A  R (GHI)     B  R (MNO)
    C  L (GHI)     D  S (MNO)

``R`` is REL606, the Ara-2 ancestor; ``S`` and ``L`` are the two ecotypes that diversified from
it.  All three genotypes appear, and two of them twice over, in two experiments each -- so a high
correlation cannot be an artefact of one strain or one condition.  The experiment code in each
title is the whole condition label: the five monoculture regimes -- all serial dilution, differing
in dilution factor and transfer interval, GHI on acetate and MNO on DM27.8 at 1:10 -- are
documented in ``cmn/cmn_exper.py`` under ``ASENCAO_MONO``, and repeating the medium in the title
would only crowd it.

Panels are drawn by the same code as fig2 row 2 (``cmn/cmn_scatter.py``), in
fig2 D's control colours: pink density, gold bulk.  The partition drops the largest 2% of
|ancestral effect| rather than fig2 D's pooled p*: the Ascensao DFEs are an order of magnitude more
compact than Limdi's -- their 5th percentile already sits inside the bulk -- so anything deeper
would reach past the large-effect points.  The exclusion is defined only from the replicate-1 measurement and never from
replicate 2.

Rows are keyed on ``gene_ID``, never on row position -- gene sets differ substantially between
strains -- so the two indices are intersected per panel.  Nothing is clipped: each panel's
limits are the envelope of its own data, which is why the four differ.

Run from anywhere:  python code_figs/figS12_ascensao_controls.py
Inputs:             data/data_ascensao/{I,O,H,M}{1,2}.csv, the per-replicate monoculture
                    tables read by ``cmn_exper.asencao_mono_series``
Output:             figs_paper/figS12_ascensao_controls.pdf
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_exper, cmn_pdf, cmn_scatter  # noqa: E402
from cmn.cmn_scatter import SHALLOW_MAGNITUDE_EXCLUSIONS, envelope_limits  # noqa: E402

cmn_scatter.apply_style()
cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows

OUT_DIR = os.path.join(_REPO_ROOT, "figs_paper")

# Genotype label used in the panel titles.  The release calls the ancestor REL606; "R" is what
# the rest of this figure's row/column vocabulary uses and what fits a title next to S and L.
ECOTYPE_LABEL = {"REL606": "R"}

# Ascensao monoculture strain letters, in panel order: R in GHI and MNO, L in GHI, S in MNO.
CONTROLS = ("I", "O", "H", "M")

# Bulk-label leaders, (rise, run) in points; see ``cmn_scatter.annotate_bulk``.  R in MNO has
# its bulk topping out just above y = 0, so the shared downward leader would set the label on
# the Pearson block; it goes up instead.
BULK_LEADERS = {"O": (12, 12)}


def replicate_pair(letter):
    """The two biological-replicate fits of one Ascensao monoculture, matched on gene_ID."""
    first = cmn_exper.asencao_mono_series(letter, rep=1)
    second = cmn_exper.asencao_mono_series(letter, rep=2)
    shared = first.index.intersection(second.index)
    x = first.loc[shared].to_numpy(float)
    y = second.loc[shared].to_numpy(float)
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def mono_label(letter):
    """``(genotype, experiment folder)`` as they appear in the panel title, e.g. ``("R", "GHI")``."""
    folder, ecotype = cmn_exper.ASENCAO_MONO[letter][:2]
    return ECOTYPE_LABEL.get(ecotype, ecotype), folder


def main():
    panels = []
    for letter in CONTROLS:
        x, y = replicate_pair(letter)
        ecotype, folder = mono_label(letter)
        panels.append({
            "name": f"{ecotype} {folder} rep1 vs rep2", "x": x, "y": y,
            "title": f"Isogenic control ({ecotype}, {folder})",
            "xlabel": r"Fitness effect $(s)$, replicate 1",
            "ylabel": r"Fitness effect $(s)$, replicate 2",
            "limits": envelope_limits(x, y),
            "leader": BULK_LEADERS.get(letter, cmn_scatter.BULK_LEADER),
        })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 13.5))
    fig.subplots_adjust(wspace=0.32, hspace=0.34)
    ladders = cmn_scatter.draw_panel_grid(
        axes, panels, exclusions=SHALLOW_MAGNITUDE_EXCLUSIONS, control=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "figS12_ascensao_controls.pdf")
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    for (name, results), panel in zip(ladders, panels):
        cmn_scatter.print_correlations(name, results)
        print(f"{'':30s} limits {panel['limits']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
