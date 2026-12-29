r"""Figure 4: ancestral DFEs and the autocorrelation of the walks that leave them.

Five panels on a 2 x 3 grid.  The prediction-pipeline schematic spans the first column.
Each remaining column pairs an ancestral DFE with the autocorrelation of walks started
from that ancestor.

    A  Prediction pipeline -- code_figs/ext_svg/fig4_prediction_pipeline_schematic.svg, exported
       by Inkscape to figs_paper/fig4_schematic.pdf (only when that PDF is missing or older than
       the SVG) and placed into the page with PyMuPDF.
    B  REL606 (LB)   -- Limdi ancestor, 3488 genes above the cut.
    C  REL606 (DM25) -- Couce 0K sample, 13247 segments above the cut.

    D  ARA-1  (LB)   -- Limdi REL606 -> Ara-1 at 50K, assayed in DM25.
    E  ARA+2  (DM25) -- Couce Ara+2, 0K -> 15K, assayed in DM25.

The column pairing is not decorative.  The walk in each bottom panel is simulated in the
heavy-tailed FGM whose parameters were fitted to the DFE drawn directly above it, so a
column reads as one claim: this is the landscape the fit sees, and this is what a walk on
that landscape does to the correlation between an early and a late measurement of the same
mutation.  The walk below and the curve above it are the SAME fit: both read
cache/shared/fgm_fits.json, and each cache records the parameters it used in its own metadata
block, so the two rows of a column cannot come to describe different landscapes.


ROW 1 -- the fitted DFEs
------------------------
The two panels share a y axis, so only the first carries tick labels and the legend;
the fitted values are repeated in both panels.

Each panel spans the deleterious tail, the bulk and the beneficial tail at once.  A
single bin width cannot do that -- the bulk needs bins the deep tail would leave empty --
so the histogram is adaptive: fine bins are merged left to right until each carries at
least MIN_COUNT observations.  Horizontal bars are the bin extents, so a wide point in
the tail reads as the wide bin it is.

Two models, both fitted by full unbinned maximum likelihood directly to the measured
effects.  Neither is convolved with the published measurement errors, so each curve is a
prediction for the pooled histogram it is drawn against.

    canonical    Fisher's Geometric Model with isotropic Gaussian mutation vectors:
                 delta ~ N(0, sigma^2 I_n), s = -x.delta - ||delta||^2 / 2.
                 Fitted on that log-fitness effect, as the heavy-tailed model is.
    heavy-tailed The same geometry with a beta-prime radial mixture on the mutation
                 length -- delta = sqrt(q) omega with q = sigma^2 T and
                 T ~ BetaPrime(n/2, mu).  mu = 1/2 recovers a radial Cauchy; the
                 canonical model is the mu -> infinity limit at fixed sigma^2.

Both likelihoods are conditional on the observed effect clearing the dataset's own lower cut,
below which that assay reports essentially no effects: LB_LOWER_CUT = -0.5 for the Limdi (LB)
data and DM25_LOWER_CUT = -0.2 for the Couce (DM25) data.  The DM25 effects stop near -0.2,
so conditioning them on -0.5 would tell the model that nothing lies in between.

Both fits use every retained effect -- no tail trimming -- so the two logliks are
maximised on the same sample and are directly comparable.

Fits are cached in cache/shared/fgm_fits.json (``cmn_walksim.FIT_JSON``, also read by
TableS4_fgm_params.py and the walk caches); pass --refit to recompute them, and a missing file
is fitted on the next run.  It also holds the unplotted REL607 (LB) and couce_2K fits;
the six REL607 lineages' walks start from the former and the 2K -> 15K walk from the latter.


ROW 2 -- the simulated and measured autocorrelations
----------------------------------------------------
Each panel shows SSWM adaptive walks in the heavy-tailed FGM fitted to that column's
ancestor *without* measurement-error convolution.  Two probe subsets are drawn per panel:
all probes (r100) and the probes surviving a cut of the largest-|s| ancestral effects,
defined once from the noisy ancestral measurement and then held fixed.

Panel D cuts at p* = 11.25%, the pooled half-max edge of the ten retained Limdi lineages, read
from Table S5 (row ``pooled``) -- the same cut as the Limdi panels of fig2.  Panel E cuts 4%,
since the Couce effects are compact enough that a 10% cut would reach inside the bulk.  The
subsets are labelled rho_All and rho_Bulk, as in fig2.  Both rank on |s| and drop the
LARGEST-magnitude fraction, not the signed effect.  Every cache carries a wider ladder than
any one panel draws, and a panel names the FRACTION it wants rather than a column number, so
a dot and the curve it sits on cannot come to mean different things.

Curves are smoothed for display, both endpoints pinned to their raw values; the filter and
the argument that it is cosmetic are in ``cmn/cmn_walkpanel.py``, which draws the panels.

The solid curve is the arithmetic mean of the noisy simulations. Rank-matched
measurement noise is added, each simulated mutation being assigned the published error of the
empirical gene at its own effect rank, drawn fresh at every step for the endpoint and once per
replicate for the ancestor.  The latent (noise-free) correlation is still in the caches but is
not drawn, here or in figS14. The band is the mean ± 1 population SD, computed over
pooled walk × noise replicates at each step, omitting NaNs.
Open circles are the measured correlations.

The insets
----------
Each panel's inset shows how its evolved-timepoint correlation depends on where the bulk is
cut: rho against the excluded percentage P of largest-|s| ancestral effects, simulated (light
green, ± 1 SD band) and measured (dark green).  P = 0 is rho_All, and the dashed line is the cut
the panel draws as rho_Bulk.  D is read at its step-20 plateau reference, over the walks still
going there, and E at the 30 substitutions of 0K -> 15K.  The simulations are the panel's own
walks: the cuts never touch the random streams, so ``cut_scan`` reruns the same seeds on a
denser ladder, up to the evolved step only, into cache/shared/fgm_ht_cut_scan.

Where the markers sit
---------------------
Panel D carries a t = 0 marker, E does not.  The t = 0 marker is the ISOGENIC CONTROL:
the same genotype assayed twice, so nothing has fixed between the two measurements and the
only thing separating them is the assay itself.  It is the ceiling the panel's curves start
from -- the latent simulation has r = 1 at t = 0, and the control says what the measurement can
actually deliver there.  It is the ``REL606 green -> red`` pair of TableS1, recomputed here on
the same |s|-ranked ladder as every other marker; it agrees with that table's columns,
r_89 (the p* cut) included, to every printed digit.

Panel E has no such row to draw.  The Couce release publishes no replicate of a timepoint;
its only same-background pair is ``fitted1`` against ``fitted2``, two fits of the SAME five
read counts.  Their disagreement is 0.29x the published per-segment error where a genuine
replicate scores about 1 (Limdi's green/red channels give 1.5-1.8), so their r = 0.98 is an
upper bound on a ceiling, not a control -- see the FIT-VARIANT ROWS block in
``code_figs/TableS2_couce_autocorr.py``.  Drawn at t = 0 it would sit pinned at the top of
the frame and read as an assay far more reproducible than Limdi's, when it is really the only
column whose t = 0 would not be a replicate.  Better absent than misleading.

Panel E places the 0K -> 15K and 0K -> 2K markers at the counts shared with Table S2.
Both markers are computed from the matched segment measurements at the displayed cutoff.
The rightward bars in E show model-based 95% upper limits for the count, assuming
no false positives. The simulated means and bands remain conditional on walk step.

Panel D instead puts its dots at the right-hand edge, labelled with the substitution
count they really correspond to, so that their position is not read as a claim about how many
mutations fixed.  Ara-1 is a point-mutator carrying of order 1100 mutations by 50K, almost
all of them hitchhikers that SSWM would never fix.  That number is not a step count.
Twenty steps is inside the range over which the simulated walks reach their plateau, so
the dots are plateau references placed where the curves have levelled off.

The panels stop at different times.  The Couce cache holds a walk at its peak once it runs
out of beneficial mutations, so all 500 walks contribute at every step.  The Limdi caches
write NaN instead, so once walks start to peak the mean and SD are computed over a shrinking
and increasingly atypical set of survivors. The Ara-1 walks peak after a
median of about 18 steps, so panel D's last few steps, out to 20, already run over fewer than
all 500 walks.

Both datasets now ascertain their probe libraries the same way -- inside the measured effect
window of the matched empirical library.  That is not cosmetic: a Pearson r over the whole
library is anchored by its most extreme |s| probes, so admitting simulated mutations the assay
could never have reported moves r100 hard and the cut subsets barely at all (0.117 on Couce
r100 against 0.0002 on r90).  See ``cmn/cmn_walksim.py``.

Reads the walk caches in cache/shared/fgm_ht (``cmn_walksim``); a missing one is simulated on
first use.

Panel D's cut p* is read from data/TableS5_limdi_half_max.csv, which is read as committed:
the script that produced it is not in this repo.

Run from anywhere:  python code_figs/fig4_autocorrelation.py [--refit]
Output:             figs_paper/fig4_autocorrelation.pdf
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from io import BytesIO

import cmasher  # noqa: F401  (registers the cmr.* colormaps with matplotlib)
import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import minimize
from scipy.stats import fisher_exact

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import (  # noqa: E402
    cmn_exper, cmn_fgm, cmn_pdf, cmn_walkpanel, cmn_walksim,
)
from cmn.cmn_cauchy_fgm import (  # noqa: E402
    cauchy_fgm_dfe_logpdf, cauchy_fgm_dfe_pdf, cauchy_fgm_survival,
)

# ───────────────────────────────────── Style ─────────────────────────────────────
cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows
# Typography, spine weight and tick geometry are all kept identical to fig2 so the
# figures read as one set.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 16
mpl.rcParams['axes.labelsize'] = 16
mpl.rcParams['axes.titlesize'] = 16
mpl.rcParams['xtick.labelsize'] = 16
mpl.rcParams['ytick.labelsize'] = 16
mpl.rcParams['legend.fontsize'] = 16

DATA_COLOR = "#666666"
DATA_EDGE = "#4A4A4A"

# Row 1 draws two models over one histogram, so its palette is two bands -- exactly the
# structure cmn_scatter's bands have, and picked the same way: two positions along a single
# cmasher ramp rather than two independently chosen hexes, so the pair cannot drift out of
# gamut relative to each other when either is retuned.  cmr.fall runs deep plum -> maroon ->
# rust -> amber -> olive.  0.30 for the heavy-tailed model, because the dark maroon end
# carries the curve that is the figure's claim and reads over the grey data at every density;
# 0.60 for the canonical model, far enough along the ramp to be unmistakably the other colour
# while staying warm rather than turning to the pale olive the top of the ramp ends in.
MODEL_POSITIONS = (0.30, 0.60)         # (heavy-tailed, canonical)
CANONICAL_DASH = (0, (4.0, 3.5))  # widely spaced dashes, in units of the line width
HEAVY_COLOR, CANONICAL_COLOR = (
    mpl.colors.to_hex(mpl.colormaps["cmr.fall"](position))
    for position in MODEL_POSITIONS)

# Row 2's palette, its grid and its marker geometry all live in ``cmn_walkpanel``, which
# draws the panel itself.  They are deliberately a different ramp from row 1's: the two
# rows say different things with colour -- which MODEL up top, which SUBSET below -- and
# reusing one palette across both would invite the reader to carry a meaning between them.

# ─────────────────────────────── Fit configuration ────────────────────────────────
LB_LOWER_CUT = -0.5          # the Limdi dataset stops resolving below this
DM25_LOWER_CUT = -0.2        # the DM25 assay stops resolving below this
N_BOUNDS = (2.0, 500.0)
R_BOUNDS = (1.0e-5, 5.0)
C_BOUNDS = (1.0e-6, 0.2)     # C = n sigma^2
A_BOUNDS = (1.0e-5, 0.2)     # A = r sigma
MU_BOUNDS = (0.10, 5.0)
PLOT_DX = 1.0e-4
DFE_Y_LIMITS = (1.0e-2, 1.0e2)   # shared by both DFE panels
MAX_INTEGER_EVALUATIONS = 10  # ceiling on the integer-n profile search
# The scale the measured effects are read on, for BOTH models: log fitness.  The canonical
# model used to be fitted to the absolute fitness difference W(r + delta) - W(r) while the
# heavy-tailed one was fitted to the log-fitness effect.  A cached entry without this marker
# predates the switch; ``load_or_fit`` refits its canonical half and keeps its heavy-tailed
# half, which the walk caches are built from, exactly as stored.
EFFECT_SCALE = "log_fitness"

# The fit cache is defined once, in cmn_walksim, which TableS4_fgm_params.py and the walk
# caches read it through: cache/shared/fgm_fits.json.
FIT_JSON = cmn_walksim.FIT_JSON
# Caches are located through the registry rather than by filename: the stems carry the
# matched-gene and replicate counts, and no figure should have to track either.
WALK_DIR = cmn_walksim.WALK_DIR
# Panel D's cut, the pooled Limdi half-max edge p*.  The CSV is made by
# figS7_separating_bulk.py --write-table.
HALF_MAX_TABLE = os.path.join(_REPO_ROOT, "data", "TableS5_limdi_half_max.csv")
R_LABELS = ("All", "Bulk")
WALK_LEGEND_FONTSIZE = 17      # simulated / measured key
WALK_CUT_FONTSIZE = 25         # rho_All / rho_Bulk colour key
# The insets' cuts: the 0-30% range of figS7, in steps of one point.  Their caches keep apart
# from WALK_DIR, whose readers expect a single cache per transition.
SCAN_EXCLUSIONS = tuple(percent / 100 for percent in range(31))
SCAN_DIR = os.path.join(os.path.dirname(WALK_DIR), "fgm_ht_cut_scan")
INSET_FONTSIZE = 13
# Greens, a hue the panels do not use, and no markers: the insets have their own axes, so
# nothing in them should look like the panels' curves or measured circles.
INSET_SIMULATED_COLOR = "#4FAE6A"
INSET_MEASURED_COLOR = "#12492B"
OUT_DIR = os.path.join(_REPO_ROOT, "figs_paper")
SCHEMATIC_SVG = os.path.join(_REPO_ROOT, "code_figs", "ext_svg/fig4_prediction_pipeline_schematic.svg")
SCHEMATIC_PDF = os.path.join(OUT_DIR, "fig4_schematic.pdf")


# ─────────────────────────────────── Data loading ─────────────────────────────────
def limdi_effects(population="REL607"):
    effects = cmn_exper.limdi_gene_series(population).to_numpy(float)
    return effects[np.isfinite(effects)]


def couce_effects(timepoint="0K"):
    effects = cmn_exper.load_couce_segment_series(timepoint).to_numpy(float)
    return effects[np.isfinite(effects)]


def retained_effects(config):
    """The effects a dataset is fitted and drawn on: everything above its own cut."""
    effects = config["load"]()
    return effects[effects >= config["lower_cut"]]


PLOTTED = ("limdi_REL606", "couce_0K")

DATASETS = {
    "limdi_REL607": {
        "title": "Limdi REL607 ancestor",
        "load": limdi_effects,
        "lower_cut": LB_LOWER_CUT,
        "panel_title": "REL607 (LB)",
        "xlim": (-0.52, 0.106),
        "fine_bin_width": 0.0025,
        "min_count": 8,
    },
    "couce_0K": {
        "title": "Couce 0K ancestor",
        "load": couce_effects,
        "lower_cut": DM25_LOWER_CUT,
        "panel_title": "REL606 (DM25)",
        "xlim": (-0.245, 0.102),
        "fine_bin_width": 0.0020,
        "min_count": 12,
    },
    # REL606 is also the ancestor whose no-error heavy-tailed MLE the REL606 -> Ara-1
    # walks in panel D are simulated from.
    "limdi_REL606": {
        "title": "Limdi REL606 ancestor",
        "load": lambda: limdi_effects("REL606"),
        "lower_cut": LB_LOWER_CUT,
        "panel_title": "REL606 (LB)",
        "xlim": (-0.52, 0.106),
        "fine_bin_width": 0.0025,
        "min_count": 8,
    },
    # Fitted but not plotted.  2K is an EVOLVED background, not an ancestor, so it does not
    # belong in a row of ancestral DFEs -- but the 2K -> 15K walk has to start from the
    # landscape the population was actually on at 2K, and that means its own MLE rather than
    # the 0K one.  It is also the only place in either dataset where the same lineage is
    # fitted twice, so the pair 0K/2K is the one direct check on whether the fitted radius
    # really falls as the population climbs.
    "couce_2K": {
        "title": "Couce 2K background",
        "load": lambda: couce_effects("2K"),
        "lower_cut": DM25_LOWER_CUT,
        "panel_title": "ARA+2 2K (DM25)",
        "xlim": (-0.245, 0.102),
        "fine_bin_width": 0.0020,
        "min_count": 12,
    },
}


# ─────────────────────────────────── Likelihoods ──────────────────────────────────
class CanonicalLikelihood:
    """Exact conditional Gaussian-mutation FGM likelihood, no error convolution.

    The measured effects are treated as LOG-fitness effects, s = -x.delta - ||delta||^2 / 2,
    exactly as in ``HeavyLikelihood``, so the two models differ only in the mutation law.
    """

    def __init__(self, effects, lower_cut):
        self.effects = np.asarray(effects, dtype=float)
        self.lower_cut = float(lower_cut)

    def survival(self, n, r, sigma):
        return cmn_fgm.fgm_survival(self.lower_cut, n=n, sigma=sigma, r=r)

    def loglik(self, n, r, sigma):
        log_density = cmn_fgm.fgm_dfe_logpdf(
            self.effects, n=n, sigma=sigma, r=r)
        survival = self.survival(n=n, r=r, sigma=sigma)
        if (np.any(~np.isfinite(log_density))
                or not np.isfinite(survival) or survival <= 0.0):
            return -np.inf
        return float(np.sum(log_density) - self.effects.size * np.log(survival))

    def pdf(self, grid, n, r, sigma):
        return (cmn_fgm.fgm_dfe_pdf(grid, n=n, sigma=sigma, r=r)
                / self.survival(n=n, r=r, sigma=sigma))


class HeavyLikelihood:
    """Exact conditional beta-prime radial FGM likelihood, no error convolution."""

    def __init__(self, effects, lower_cut):
        self.effects = np.asarray(effects, dtype=float)
        self.lower_cut = float(lower_cut)

    def survival(self, n, r, sigma, mu):
        return float(cauchy_fgm_survival(
            self.lower_cut, n=n, sigma=sigma, r=r, eps=0.0, mu=mu))

    def loglik(self, n, r, sigma, mu):
        log_density = cauchy_fgm_dfe_logpdf(
            self.effects, n=n, sigma=sigma, r=r, mu=mu)
        survival = self.survival(n=n, r=r, sigma=sigma, mu=mu)
        if (np.any(~np.isfinite(log_density))
                or not np.isfinite(survival) or survival <= 0.0):
            return -np.inf
        return float(np.sum(log_density) - self.effects.size * np.log(survival))

    def pdf(self, grid, n, r, sigma, mu):
        return (cauchy_fgm_dfe_pdf(grid, n=n, sigma=sigma, r=r, mu=mu)
                / self.survival(n=n, r=r, sigma=sigma, mu=mu))


# ──────────────────────────────────── Optimisers ──────────────────────────────────
# Both models are fitted in log(n, C, A[, mu]) coordinates.  Bounds are used only to
# discover local basins; each interior candidate is then polished without bounds, so the
# reported point is a genuine stationary point and not a boundary artefact.

def unpack(theta, heavy, fixed_n=None):
    """Read a log-coordinate vector.  With ``fixed_n`` set, n is pinned and dropped
    from the vector, which then holds log(C, A[, mu]) alone."""
    values = np.exp(np.asarray(theta, dtype=float))
    if fixed_n is None:
        n, c_scale, a_scale = values[:3]
        rest = values[3:]
    else:
        n, (c_scale, a_scale), rest = float(fixed_n), values[:2], values[2:]
    sigma = np.sqrt(c_scale / n)
    parameters = {"n": float(n), "r": float(a_scale / sigma), "sigma": float(sigma)}
    if heavy:
        parameters["mu"] = float(rest[0])
    return parameters


def bounds_for(heavy, fixed_n=None):
    box = [] if fixed_n is not None else [(np.log(N_BOUNDS[0]), np.log(N_BOUNDS[1]))]
    box += [(np.log(C_BOUNDS[0]), np.log(C_BOUNDS[1])),
            (np.log(A_BOUNDS[0]), np.log(A_BOUNDS[1]))]
    if heavy:
        box.append((np.log(MU_BOUNDS[0]), np.log(MU_BOUNDS[1])))
    return box


def multistart_interior(likelihood, starts, heavy, label, fixed_n=None):
    box = bounds_for(heavy, fixed_n)
    lower, upper = np.asarray(box)[:, 0], np.asarray(box)[:, 1]

    def objective(theta):
        parameters = unpack(theta, heavy, fixed_n)
        if not R_BOUNDS[0] <= parameters["r"] <= R_BOUNDS[1]:
            return 1.0e100
        value = likelihood.loglik(**parameters)
        return -value if np.isfinite(value) else 1.0e100

    def interior(result):
        theta = np.asarray(result.x, dtype=float)
        parameters = unpack(theta, heavy, fixed_n)
        margin = 2.0e-3
        # 1e100 is the objective's stand-in for an infeasible point, not a likelihood.
        return bool(np.isfinite(result.fun) and result.fun < 1.0e99
                    and np.all(theta > lower + margin)
                    and np.all(theta < upper - margin)
                    and (fixed_n is not None
                         or N_BOUNDS[0] * 1.002 < parameters["n"] < N_BOUNDS[1] / 1.002)
                    and R_BOUNDS[0] * 1.002 < parameters["r"] < R_BOUNDS[1] / 1.002)

    bounded = [minimize(objective, np.clip(np.log(start), lower, upper),
                        method="L-BFGS-B", bounds=box,
                        options={"ftol": 1.0e-12, "gtol": 1.0e-7,
                                 "maxiter": 2000, "maxls": 60})
               for start in starts]
    candidates = [result for result in bounded if interior(result)]
    if not candidates:
        raise RuntimeError(f"{label}: no finite interior maximum was found.")

    polished = [minimize(objective, result.x, method="BFGS",
                         options={"gtol": 2.0e-6, "maxiter": 1500})
                for result in candidates]
    eligible = [result for result in polished if interior(result)] or candidates
    best = min(eligible, key=lambda result: result.fun)

    fit = unpack(best.x, heavy, fixed_n)
    fit["loglik"] = float(-best.fun)
    fit["C_n_sigma2"] = fit["n"] * fit["sigma"] ** 2
    fit["A_r_sigma"] = fit["r"] * fit["sigma"]
    diagnostics = {
        "converged": bool(best.success),
        "message": str(best.message),
        "starts": len(starts),
        "interior_bounded_candidates": len(candidates),
        "interior_polished_candidates": len(
            [result for result in polished if interior(result)]),
        "selection_rule": ("highest interior local maximum from multistart; "
                           "final polish has no parameter bounds"),
    }
    return fit, diagnostics


CANONICAL_STARTS = ((2.2, 3.0e-2, 4.0e-2), (3.0, 2.0e-2, 3.0e-2),
                    (5.0, 1.0e-2, 2.0e-2), (10.0, 5.0e-3, 1.0e-2),
                    (30.0, 5.0e-3, 1.0e-2), (100.0, 5.0e-3, 1.0e-2),
                    (5.0, 1.0e-3, 1.0e-2), (12.0, 2.0e-3, 1.5e-2))

HEAVY_STARTS = ((4.0, 1.0e-4, 4.0e-3, 0.13), (4.0, 1.0e-4, 4.0e-3, 0.25),
                (6.0, 1.2e-4, 2.0e-3, 0.13), (7.0, 1.2e-4, 2.0e-3, 0.21),
                (10.0, 2.5e-4, 4.0e-3, 0.20), (12.0, 2.0e-4, 2.5e-3, 0.35),
                (30.0, 2.0e-4, 2.0e-3, 0.20), (10.0, 9.0e-3, 1.6e-2, 1.30),
                (6.0, 2.6e-3, 1.0e-2, 1.02), (20.0, 5.0e-3, 1.2e-2, 0.80))


def feasible_starts(starts, effects):
    """Lift each start's radius above the support edge.

    A log-fitness effect cannot exceed r^2 / 2, so a start with r below sqrt(2 max(s)) has
    zero likelihood and a flat objective the optimiser cannot leave.  Starts are
    (n, C, A, ...) with r = A / sigma and sigma = sqrt(C / n); raising A moves r alone.
    """
    edge = np.sqrt(2.0 * max(float(np.max(effects)), 0.0))
    lifted = []
    for n, c_scale, a_scale, *rest in starts:
        sigma = np.sqrt(c_scale / n)
        lifted.append((n, c_scale, max(a_scale, 1.05 * edge * sigma), *rest))
    return lifted


def integer_n_fit(likelihood, continuous, heavy, label):
    """Refit with n pinned to each integer neighbouring the continuous MLE.

    n counts phenotypic dimensions, so only integers are realisable.  Pinning it to
    floor and ceil of the continuous optimum and re-maximising the remaining parameters
    at each is a profile likelihood in n; the better of the two is the integer fit.
    """
    seed = [continuous["C_n_sigma2"], continuous["A_r_sigma"]]
    if heavy:
        seed.append(continuous["mu"])
    # The profile at a pinned integer sits right next to the continuous optimum, so a
    # modest spread of perturbations around it is enough to rule out a second basin.
    starts = [tuple(seed)]
    for c_factor in (0.5, 1.0, 2.0):
        for a_factor in (0.7, 1.4):
            for mu_factor in ((0.6, 1.5) if heavy else (1.0,)):
                scaled = [seed[0] * c_factor, seed[1] * a_factor]
                if heavy:
                    scaled.append(seed[2] * mu_factor)
                starts.append(tuple(scaled))

    candidates = {}

    def evaluate(n):
        if n in candidates or not N_BOUNDS[0] <= n <= N_BOUNDS[1]:
            return
        fit, diagnostics = multistart_interior(
            likelihood, starts, heavy, f"{label} at n={n}", fixed_n=n)
        candidates[n] = {"fit": fit, "diagnostics": diagnostics}

    neighbours = sorted({int(np.floor(continuous["n"])), int(np.ceil(continuous["n"]))})
    for n in neighbours:
        evaluate(n)
    if not candidates:
        raise RuntimeError(f"{label}: no integer neighbour of n is inside the bounds.")

    def loglik(n):
        return candidates[n]["fit"]["loglik"]

    # The two neighbours are the answer whenever the continuous search really found the
    # maximum.  When it did not -- it can stall in a poor basin -- both neighbours can
    # sit on the same side of the integer profile's peak, so climb outward from the
    # better of them until neither step up nor step down improves.
    chosen = max(candidates, key=loglik)
    improved = True
    while improved and len(candidates) < MAX_INTEGER_EVALUATIONS:
        improved = False
        for step in (chosen - 1, chosen + 1):
            evaluate(step)
            if step in candidates and loglik(step) > loglik(chosen):
                chosen, improved = step, True

    print(f"  {label} integer n: "
          + ",  ".join(f"n={n} loglik={loglik(n):.2f}" for n in sorted(candidates))
          + f"   -> n={chosen}", flush=True)
    return {
        "continuous_n": continuous["n"],
        "neighbours_of_continuous_n": neighbours,
        "n_tested": sorted(candidates),
        "chosen_n": chosen,
        # True when the integer profile beat the continuous optimum, i.e. the continuous
        # search had stalled below the real maximum.
        "beat_continuous_mle": bool(loglik(chosen) > continuous["loglik"]),
        "candidates": {str(n): entry for n, entry in candidates.items()},
        "fit": candidates[chosen]["fit"],
    }


def fit_dataset(label, config, heavy_from=None):
    """Fit both models to one dataset.

    ``heavy_from`` is a stored entry whose heavy-tailed fits are reused as they are, so
    that only the canonical model is refitted.
    """
    effects = retained_effects(config)
    cut = config["lower_cut"]
    print(f"{label}: N={effects.size} above cut {cut} "
          f"range=({effects.min():.4f}, {effects.max():.4f})", flush=True)

    canonical_fit, canonical_diagnostics = multistart_interior(
        CanonicalLikelihood(effects, cut), feasible_starts(CANONICAL_STARTS, effects),
        heavy=False, label=f"{label} canonical")
    if heavy_from is None:
        # Seed the heavy search with the canonical solution as well as the fixed starts.
        heavy_starts = list(HEAVY_STARTS) + [(
            canonical_fit["n"], canonical_fit["C_n_sigma2"],
            max(canonical_fit["A_r_sigma"], A_BOUNDS[0]), 0.25)]
        heavy_fit, heavy_diagnostics = multistart_interior(
            HeavyLikelihood(effects, cut), heavy_starts, heavy=True,
            label=f"{label} heavy-tailed")
    else:
        heavy_fit = heavy_from["heavy_tailed_full_mle"]["fit"]
        heavy_diagnostics = heavy_from["heavy_tailed_full_mle"]["diagnostics"]

    print(f"  canonical    n={canonical_fit['n']:.3f}  r={canonical_fit['r']:.4f}  "
          f"sigma={canonical_fit['sigma']:.5f}  loglik={canonical_fit['loglik']:.2f}")
    print(f"  heavy-tailed n={heavy_fit['n']:.3f}  r={heavy_fit['r']:.4f}  "
          f"sigma={heavy_fit['sigma']:.5f}  mu={heavy_fit['mu']:.3f}  "
          f"loglik={heavy_fit['loglik']:.2f}", flush=True)

    # n is a dimension count, so the reported fit is the better of its two integer
    # neighbours, with the remaining parameters re-maximised at each.
    canonical_integer = integer_n_fit(
        CanonicalLikelihood(effects, cut), canonical_fit, heavy=False,
        label=f"{label} canonical")
    if heavy_from is None:
        heavy_integer = integer_n_fit(
            HeavyLikelihood(effects, cut), heavy_fit, heavy=True,
            label=f"{label} heavy-tailed")
    else:
        heavy_integer = heavy_from["heavy_tailed_integer_n"]

    # Both models are maximised on the same sample, so their logliks compare directly.
    comparison = {
        "sample": "all effects above the cut",
        "N": int(effects.size),
        "canonical_loglik": canonical_integer["fit"]["loglik"],
        "heavy_loglik": heavy_integer["fit"]["loglik"],
        "continuous_n_canonical_loglik": canonical_fit["loglik"],
        "continuous_n_heavy_loglik": heavy_fit["loglik"],
    }
    comparison["heavy_minus_canonical"] = (
        comparison["heavy_loglik"] - comparison["canonical_loglik"])
    print(f"  heavy - canonical at integer n = "
          f"{comparison['heavy_minus_canonical']:+.1f} nats "
          f"(N={comparison['N']})", flush=True)
    return {
        "dataset": {
            "name": config["title"],
            "N": int(effects.size),
            "observed_lower_cut": cut,
            "minimum": float(effects.min()),
            "maximum": float(effects.max()),
        },
        "effect_scale": EFFECT_SCALE,
        "canonical_full_mle": {"fit": canonical_fit,
                               "diagnostics": canonical_diagnostics},
        "heavy_tailed_full_mle": {"fit": heavy_fit, "diagnostics": heavy_diagnostics},
        "canonical_integer_n": canonical_integer,
        "heavy_tailed_integer_n": heavy_integer,
        "loglik_comparison": comparison,
    }


def load_or_fit(refit):
    """Return the stored fits, fitting only the datasets that are missing.

    Fitting is INCREMENTAL rather than all-or-nothing.  Adding a dataset used to
    invalidate the whole cache, so every already-published number was re-optimised
    alongside the new one -- and a multistart search is not bit-reproducible across
    SciPy versions, so figures and tables that quote these fits could move for a reason
    that has nothing to do with the change being made.  Only ``--refit`` refits
    everything now; otherwise a stored entry is kept exactly as it is.
    """
    stored = None
    if os.path.exists(FIT_JSON):
        with open(FIT_JSON, encoding="utf-8") as handle:
            stored = json.load(handle)
    entries = dict(stored.get("datasets", {})) if (stored and not refit) else {}
    # An entry fitted under a different cut is stale, so changing one dataset's cut refits
    # that dataset alone.
    missing = [label for label in DATASETS
               if label not in entries or "canonical_integer_n" not in entries[label]
               or entries[label]["dataset"].get("observed_lower_cut")
               != DATASETS[label]["lower_cut"]]
    # An entry whose canonical model was fitted on another effect scale has only that half
    # refitted; see EFFECT_SCALE.
    stale_canonical = [label for label in DATASETS if label not in missing
                       and entries[label].get("effect_scale") != EFFECT_SCALE]
    if not missing and not stale_canonical:
        print(f"Loaded cached fits from {FIT_JSON}")
        return stored
    if entries:
        print(f"Cached: {', '.join(sorted(entries))}; fitting: {', '.join(missing) or 'none'}; "
              f"refitting canonical only: {', '.join(stale_canonical) or 'none'}")

    started = time.perf_counter()
    for label in missing:
        entries[label] = fit_dataset(label, DATASETS[label])
    for label in stale_canonical:
        entries[label] = fit_dataset(label, DATASETS[label], heavy_from=entries[label])
    payload = {
        "analysis": ("Canonical Gaussian and heavy-tailed beta-prime FGM DFE fits, "
                     "full unbinned MLE, no measurement-error convolution"),
        "likelihood": {
            "measurement_error_convolution": False,
            "effect_scale": EFFECT_SCALE,
            "conditional_on_s_at_least": {label: config["lower_cut"]
                                          for label, config in DATASETS.items()},
            "lower_tail_trim": None,
        },
        "datasets": entries,
    }
    payload["elapsed_seconds"] = time.perf_counter() - started
    os.makedirs(os.path.dirname(FIT_JSON), exist_ok=True)
    with open(FIT_JSON, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved {FIT_JSON}  (fitted {len(missing)} of {len(DATASETS)} datasets, "
          f"canonical-only refit of {len(stale_canonical)})")
    return payload


# ══════════════════════════════ Row 2: cached walks ═══════════════════════════════
# Each panel names a transition in ``cmn_walksim.TRANSITIONS`` and the ancestral subsets it
# draws.  Subsets are named as EXCLUDED FRACTIONS, not as column indices: the caches carry one
# ladder wide enough for every consumer, and ``cmn_walkpanel`` resolves a fraction to whatever
# column holds it, so a panel cannot silently draw a different subset under the old label.
#
# Panel D cuts at the pooled Limdi half-max edge p* from Table S5, as fig2 D-E do; panel E cuts
# 4%.  The walk caches must hold both fractions -- see ``cmn_walksim.TAIL_EXCLUSIONS``.
def limdi_half_max_cut():
    """The pooled half-max edge p* from Table S5, as a fraction."""
    with open(HALF_MAX_TABLE, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["lineage"] == "pooled":
                return float(row["p_star"]) / 100
    raise SystemExit(f"{HALF_MAX_TABLE} has no pooled row")


PANELS = (
    {
        "transition": "limdi_REL606_Ara-1",
        "title": "ARA-1 (LB)",
        # The pooled half-max edge of -dr/dp over the ten retained Limdi lineages.
        "fractions": (0.00, limdi_half_max_cut()),
        # These walks peak after a median of about 18 steps, so by 20 the mean uses a
        # shrinking set of survivors; the frame is 20 by choice, and the console reports how
        # many walks are still going there.
        "display_steps": 20,
        # The row's only legends: the colour key in the bottom-left corner, the style key in
        # the bottom-right one.  Both hold for E as well.
        "legend": True,
        # Evolved step, axes rectangle and top of the y axis of the inset, which sits in the
        # gap between the two curves.
        "inset": {"time": 20, "rect": (0.46, 0.475, 0.48, 0.31), "top": 1.0},
        # A plateau reference, not a substitution count -- see the module docstring.  The
        # note says so on the face of the figure, since the marker's position would
        # otherwise read as a claim that Ara-1 fixed 20 mutations.
        "markers": ({"time": 0, "control": "REL606"},
                    {"time": 20, "pair": ("limdi", "REL606", "Ara-1"),
                     "note": "Measured at $t = 1100$ $\\rightarrow$"}),
    },
    {
        "transition": "couce_0K_15K",
        "title": "ARA+2 (DM25)",
        # The 4% Couce cut matches Figure 2F, Figure S14 and Table S2's r_96.
        "fractions": cmn_exper.DM25_EXCLUSIONS,
        # Terminated walks are held at their peak, so all 500 contribute throughout.
        "display_steps": 35,
        # Ticks every 5 steps, matching D, rather than finish_axis's default of 10 past 25.
        "tick_spacing": 5,
        # No legend: D's keys cover both panels.  "Bulk" is this panel's own 4% cut.
        "legend": False,
        "inset": {"time": cmn_exper.COUCE_SUBSTITUTIONS["0K", "15K"],
                  "rect": (0.55, 0.675, 0.43, 0.31), "top": 0.5},
        # Compare both measured intervals with the same 0K-starting walk.
        # NO t = 0 marker here, unlike D.  The Couce release publishes no replicate
        # of a timepoint; its only same-background pair is fitted1 against fitted2, two fits
        # of the SAME read counts, whose disagreement is 0.29x the published per-segment
        # error (a real replicate scores about 1).  It correlates at r = 0.98 and would sit
        # pinned at the top of the frame, reading as an assay far more reproducible than
        # Limdi's when it is really the only column whose t = 0 is not a replicate at all.
        "markers": tuple(
            {"time": cmn_exper.COUCE_SUBSTITUTIONS["0K", late], "pair": ("couce", "0K", late)}
            for late in ("15K", "2K")
        ),
    },
)


# ─────────────────────────────── Measured correlations ────────────────────────────
def couce_pair(ancestor, evolved):
    """Matched Couce segment effects for two timepoints."""
    early = cmn_exper.load_couce_segment_series(ancestor)
    late = cmn_exper.load_couce_segment_series(evolved)
    shared = early.index.intersection(late.index)
    return early.loc[shared].to_numpy(float), late.loc[shared].to_numpy(float)


def limdi_pair(founder, clone):
    """Matched Limdi per-gene effects, on the genes measured in both libraries.

    Matching is on the row index of the .npy fitness matrices, NOT on the ``Genes`` column
    of ``dfe_data_pandas.csv`` -- that column is mislabelled upstream by a pandas
    index-alignment slip, so matching on it pairs genes by row position.  See the block
    comment in ``cmn/cmn_exper.py``.  Duplicated from TableS1_limdi_autocorr.py rather than
    imported: figure and table scripts in this repo do not import one another.
    """
    early = cmn_exper.limdi_gene_series(founder)
    late = cmn_exper.limdi_gene_series(clone)
    shared = early.index.intersection(late.index)
    return early[shared].to_numpy(float), late[shared].to_numpy(float)


def measured_pair(spec):
    """``(ancestor, evolved)`` effect arrays for one panel's marker."""
    source, early, late = spec
    return {"couce": couce_pair, "limdi": limdi_pair,
            "limdi_control": limdi_channels}[source](early, late)


def empirical_ladder(spec, exclusions):
    """Measured r for each retained fraction, ranked on |ancestral effect| as in fig2 row 2.

    The largest-|s| ``exclusions`` fraction is dropped, defined from the ancestor side only so
    the retained subset is not conditioned on the outcome whose correlation is reported.  This
    is the same rule cmn_scatter applies, and the same rule the cached walks were simulated
    under, so a marker and the curve it sits on mean the same thing.
    """
    ancestor, evolved = measured_pair(spec)
    finite = np.isfinite(ancestor) & np.isfinite(evolved)
    ancestor, evolved = ancestor[finite], evolved[finite]
    order = np.argsort(np.abs(ancestor), kind="stable")
    ladder = {}
    for excluded in exclusions:
        kept = order[: ancestor.size - int(np.floor(excluded * ancestor.size))]
        ladder[cmn_walkpanel.cut_key(excluded)] = float(
            np.corrcoef(ancestor[kept], evolved[kept])[0, 1])
    return ladder


def limdi_channels(pop, _unused=None):
    """The green and red channels of one Limdi library -- TableS1's ``<pop> green -> red`` pair."""
    green, red = cmn_exper.limdi_channel_series(pop)
    return green.to_numpy(float), red.to_numpy(float)


def control_ladder(pop, exclusions):
    """Measured r for each retained fraction, for the green -> red control of one library.

    The t = 0 markers are the ISOGENIC controls: the same genotype measured twice, so the
    only thing separating the two assays is measurement noise and no background mutation
    has fixed between them.  They are the ceiling every curve in the panel starts from --
    r = 1 is what the simulation asserts at t = 0, and these say what the assay itself can
    actually deliver there. The same pairing and ranked-|s| rule reproduce Table S1's
    full-set (``r_100``) and bulk (``r_89``) correlations.
    """
    return empirical_ladder(("limdi_control", pop, None), exclusions)


def marker_ladder(marker, exclusions):
    """Compute measured correlations using the same exclusions as the plotted curves."""
    if "control" in marker:
        return control_ladder(marker["control"], exclusions)
    return empirical_ladder(marker["pair"], exclusions)


# ══════════════════════════════════ Row 1 drawing ═════════════════════════════════
def adaptive_histogram(effects, fine_bin_width, min_count):
    """Variable-width histogram: fine in the bulk, merged where the data run out.

    Fine bins of ``fine_bin_width`` are merged left to right until each carries at least
    ``min_count`` observations.  The bulk keeps the fine width -- it has counts to spare
    -- while the deleterious and beneficial tails coarsen until their Poisson errors mean
    something, which is what lets one panel show the whole DFE on a log axis.
    """
    left = fine_bin_width * np.floor(float(effects.min()) / fine_bin_width)
    right = fine_bin_width * np.ceil(float(effects.max()) / fine_bin_width)
    fine_edges = np.arange(left, right + 1.0001 * fine_bin_width, fine_bin_width)
    fine_counts, fine_edges = np.histogram(effects, bins=fine_edges)

    edges, counts, running = [float(fine_edges[0])], [], 0
    for index, count in enumerate(fine_counts):
        running += int(count)
        if running >= min_count:
            edges.append(float(fine_edges[index + 1]))
            counts.append(running)
            running = 0
    if running > 0 and counts:          # fold the short last bin into its neighbour
        counts[-1] += running
        edges[-1] = float(fine_edges[-1])
    elif running > 0:
        edges.append(float(fine_edges[-1]))
        counts.append(running)

    edges = np.asarray(edges, dtype=float)
    counts = np.asarray(counts, dtype=float)
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = counts / (effects.size * widths)
    error = np.sqrt(counts) / (effects.size * widths)
    return centers, density, error, counts, widths


def draw_dfe_panel(axis, effects, grid, canonical, heavy, config):
    xlim = config["xlim"]
    centers, density, error, counts, widths = adaptive_histogram(
        effects, config["fine_bin_width"], config["min_count"])
    visible = (counts > 0) & (centers >= xlim[0]) & (centers <= xlim[1])
    axis.errorbar(centers[visible], density[visible], yerr=error[visible],
                  xerr=0.5 * widths[visible], fmt="o",
                  ms=4.2, mfc=DATA_COLOR, mec=DATA_EDGE, mew=0.45, ecolor=DATA_COLOR,
                  elinewidth=0.8, capsize=0, alpha=0.9, zorder=5)

    shown = (grid >= xlim[0]) & (grid <= xlim[1])
    axis.plot(grid[shown], canonical[shown], color=CANONICAL_COLOR,
              lw=2.4, linestyle=CANONICAL_DASH, alpha=0.8, zorder=3)
    axis.plot(grid[shown], heavy[shown], color=HEAVY_COLOR, lw=2.6, zorder=4)

    axis.set_yscale("log")
    axis.set_xlim(*xlim)
    cmn_walkpanel.style_axis(axis)


def parameter_block(fit, heavy):
    """Fitted values only -- the colour matches the curve's legend entry."""
    lines = [rf"$n={int(round(fit['n']))}$", rf"$\sigma={fit['sigma']:.2f}$",
             rf"$R={fit['r']:.2f}$"]
    if heavy:
        lines.append(rf"$\mu={fit['mu']:.2f}$")
    return "\n".join(lines)


def build_dfe_row(axes, payload):
    """Draw the two ancestral DFEs.

    Returns the row's one legend and the per-panel fits, because the fitted-value blocks
    are positioned relative to where that legend ends and so cannot be placed until the
    figure has been laid out once.  ``place_parameter_blocks`` finishes the job.
    """
    grid = np.arange(-0.56, 0.1201, PLOT_DX)

    blocks = []
    for axis, label in zip(axes, PLOTTED):
        config = DATASETS[label]
        entry = payload["datasets"][label]
        effects = retained_effects(config)
        canonical_fit = entry["canonical_integer_n"]["fit"]
        heavy_fit = entry["heavy_tailed_integer_n"]["fit"]

        canonical = CanonicalLikelihood(effects, config["lower_cut"]).pdf(
            grid, n=canonical_fit["n"], r=canonical_fit["r"],
            sigma=canonical_fit["sigma"])
        heavy = HeavyLikelihood(effects, config["lower_cut"]).pdf(
            grid, n=heavy_fit["n"], r=heavy_fit["r"], sigma=heavy_fit["sigma"],
            mu=heavy_fit["mu"])

        draw_dfe_panel(axis, effects, grid, canonical, heavy, config)
        blocks.append((axis, heavy_fit, canonical_fit))
        # set_ticks_position("left") undoes the shared-axis label suppression, so the
        # labels have to be switched off again on every panel but the first.
        if axis is not axes[0]:
            axis.tick_params(axis="y", labelleft=False)
        axis.set_xlabel(r"Fitness effect $(s)$")
        axis.set_title(config["panel_title"], pad=10)

    # One shared y range.  Both models dive by decades past the edges of the measured
    # support; the curves are allowed to leave the frame rather than set the scale.
    axes[0].set_ylim(*DFE_Y_LIMITS)
    axes[0].set_ylabel("Probability density")

    # The legend goes in the first panel only; the fitted values are repeated in each,
    # in the colour of the curve they belong to, so the blocks need no headings.
    legend = axes[0].legend(
        [Line2D([], [], color=HEAVY_COLOR, lw=2.6),
         Line2D([], [], color=CANONICAL_COLOR, lw=2.4, linestyle=CANONICAL_DASH, alpha=0.8),
         Line2D([], [], marker="o", linestyle="none", ms=4.2, mfc=DATA_COLOR,
                mec=DATA_EDGE)],
        ["FGM DFE, heavy-tailed mutations", "FGM DFE, Gaussian mutations", "Data"],
        loc="upper left", bbox_to_anchor=(0.012, 0.99), frameon=False,
        fontsize=16, handlelength=2.0, labelspacing=0.42,
        handletextpad=0.7, borderpad=0.0)
    return legend, blocks


def place_parameter_blocks(axes, legend, blocks):
    """Line the fitted-value blocks up across the row, just under where the legend ends."""
    below = legend.get_window_extent().transformed(axes[0].transAxes.inverted()).y0
    for axis, heavy_fit, canonical_fit in blocks:
        for offset, (fit, is_heavy, colour) in enumerate((
                (heavy_fit, True, HEAVY_COLOR),
                (canonical_fit, False, CANONICAL_COLOR))):
            axis.text(0.040 + 0.285 * offset, below - 0.055,
                      parameter_block(fit, heavy=is_heavy),
                      transform=axis.transAxes, ha="left", va="top",
                      fontsize=18, linespacing=1.35, color=colour)


# ══════════════════════════════════ Row 2 drawing ═════════════════════════════════
# The panel itself -- bands, curves, circles, smoothing, legends and grid -- is drawn by
# ``cmn_walkpanel``, which the all-lineages supplement calls the same way.  What stays here is
# the two-column arrangement: which transitions, which subsets, where the markers go, and
# which panel carries which legend.
def count_upper_limit(observed, alpha=0.05):
    """Invert a one-sided Fisher test for the true background mutation count.

    Assume independent detection with a common probability and no false positives.
    Barrick et al. (Nature 2009, doi:10.1038/nature08480, Methods) detected
    33/34 SNPs and 20/21 other reported mutations in Ara-1 by Illumina WGS.
    Rows are [detected, missed] for the candidate count and the reference.
    """
    reference = [33 + 20, 1 + 1]
    upper = observed
    while True:
        candidate = upper + 1
        table = [[observed, candidate - observed], reference]
        if fisher_exact(table, alternative="less").pvalue < alpha:
            return upper
        upper = candidate


def draw_count_limits(axis, time, ladder, curves):
    """Extend each measured circle to its upper limit at unchanged correlation."""
    upper = count_upper_limit(time)
    if upper > curves["times"][-1]:
        raise ValueError(f"Count limit {upper} exceeds the displayed steps")
    colors = cmn_walkpanel.colors_for(len(curves["keys"]))
    for col, (key, color) in enumerate(zip(curves["keys"], colors)):
        rho = ladder[key]
        axis.plot([time, upper], [rho, rho], color=color, linewidth=2.2,
                  marker="|", markevery=[1], markersize=12, markeredgewidth=2.2,
                  solid_capstyle="butt", clip_on=False, zorder=6)
        mean = curves["observed"][upper, col]
        sd = curves["upper"][upper, col] - mean
        print(f"  {key} at upper limit {upper}: {(rho - mean) / sd:+.2f} plotted SD")


def cut_scan(panel):
    """Evolved-timepoint rho against the excluded fraction, measured and simulated."""
    transition = cmn_walksim.TRANSITIONS[panel["transition"]]
    time, cut = panel["inset"]["time"], panel["fractions"][-1]
    exclusions = tuple(sorted({*SCAN_EXCLUSIONS, cut}))
    path = cmn_walksim.load_or_run(
        transition, max_walk_steps=time, exclusions=exclusions, directory=SCAN_DIR)[0]
    simulated = cmn_walkpanel.curves(path, time, exclusions)

    pair = next(marker["pair"] for marker in panel["markers"]
                if marker.get("pair", (None,) * 3)[1:] == (transition.ancestor,
                                                           transition.evolved))
    ancestor, evolved = measured_pair(pair)
    finite = np.isfinite(ancestor) & np.isfinite(evolved)
    ancestor, evolved = ancestor[finite], evolved[finite]
    measured = [cmn_walksim.pearson_1d(ancestor[kept], evolved[kept])
                for kept in cmn_walksim.subset_indices(ancestor, exclusions)]
    return {"percent": 100 * np.asarray(exclusions), "cut": 100 * cut,
            "measured": np.asarray(measured),
            **{key: simulated[key][-1] for key in ("observed", "lower", "upper")}}


def draw_cut_inset(axis, panel):
    """Inset: the evolved-timepoint correlation as the bulk cut is moved."""
    scan = cut_scan(panel)
    inset = axis.inset_axes(panel["inset"]["rect"], zorder=8)
    percent = scan["percent"]
    band = inset.fill_between(percent, scan["lower"], scan["upper"], linewidth=0,
                              color=INSET_SIMULATED_COLOR, alpha=0.32)
    simulated, = inset.plot(percent, scan["observed"], color=INSET_SIMULATED_COLOR,
                            linewidth=2.2)
    measured, = inset.plot(percent, scan["measured"], color=INSET_MEASURED_COLOR,
                           linewidth=2.2)
    inset.axvline(scan["cut"], color="#777777", linewidth=1.5, linestyle=(0, (4.0, 4.0)),
                  zorder=1)
    inset.text(scan["cut"] + 0.8, 1.0, rf"$P={scan['cut']:g}\%$", color="#555555",
               fontsize=INSET_FONTSIZE, ha="left", va="top",
               transform=inset.get_xaxis_transform())
    inset.legend([(band, simulated), measured], ["Sim. ± 1 SD", "Measured"],
                 loc="upper right", bbox_to_anchor=(1.0, 0.86), frameon=False,
                 fontsize=INSET_FONTSIZE, handlelength=1.4, handletextpad=0.5,
                 labelspacing=0.25, borderpad=0.0, borderaxespad=0.0)

    inset.set_xlim(0, 30)
    top = panel["inset"]["top"]
    inset.set_ylim(0, top)
    inset.set_xticks([0, 10, 20, 30])
    inset.set_yticks([0, top / 2, top], [f"{tick:g}" for tick in (0, top / 2, top)])
    inset.tick_params(labelsize=INSET_FONTSIZE, length=5, width=1.1, pad=3)
    inset.set_xlabel(r"Excluded mutations, $P$ (%)", fontsize=INSET_FONTSIZE, labelpad=2)
    inset.set_ylabel(r"Evolved $\rho$", fontsize=INSET_FONTSIZE, labelpad=2)
    for side, spine in inset.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_linewidth(1.1)

    # White behind the inset and its labels, so the panel's grid and rules stop at its edge.
    box = inset.get_tightbbox(axis.figure.canvas.get_renderer()).transformed(
        axis.transAxes.inverted())
    # An inset at the top of the frame clears all the way up, leaving no stub of a rule.
    box_top = 1.0 if box.y1 > 0.95 else box.y1
    axis.add_patch(mpl.patches.Rectangle(
        (box.x0, box.y0), box.width, box_top - box.y0, transform=axis.transAxes,
        facecolor="white", edgecolor="none", zorder=1.5))


def build_autocorr_row(axes):
    """Draw the two autocorrelation panels."""
    floor = 1.0
    for index, (axis, panel) in enumerate(zip(axes, PANELS)):
        transition = cmn_walksim.TRANSITIONS[panel["transition"]]
        fractions = panel["fractions"]
        curves = cmn_walkpanel.curves(
            cmn_walksim.find_cache(transition, WALK_DIR),
            panel["display_steps"], fractions)
        ladders = [(marker["time"], marker_ladder(marker, fractions), marker.get("note"))
                   for marker in panel["markers"]]
        floor = min(floor, cmn_walkpanel.draw(axis, curves, ladders, latent=False))
        last_time = int(curves["times"][-1])
        # A fixed [0, 1] frame: r = 1 is the value every curve starts at and r = 0 is no
        # correlation left, so the row is read against the two ends of the scale rather than
        # against whatever the lowest band happened to reach.  One shared y axis across the
        # row, so it is named and ticked once, on D.
        cmn_walkpanel.finish_axis(
            axis, last_time, title=panel["title"],
            ylabel="Pearson autocorrelation" if index == 0 else None,
            tick_spacing=panel.get("tick_spacing"))
        if index != 0:
            # finish_axis calls set_ticks_position("left"), which undoes the shared axis's
            # label suppression, so the labels have to be switched off again afterwards.
            axis.tick_params(axis="y", labelleft=False)

        for (time, ladder, _), marker in zip(ladders, panel["markers"]):
            if transition.medium == "DM25":
                draw_count_limits(axis, time, ladder, curves)
            if "pair" in marker:
                source = "/".join(marker["pair"])
            else:
                source = f"control {marker['control']} green -> red"
            print(f"{panel['title']} {source} at t={time}: measured "
                  + ", ".join(f"{key}={value:+.3f}" for key, value in ladder.items())
                  + "   simulated observed "
                  + ", ".join(f"{value:+.3f}" for value in curves["observed"][time]))
        print(f"  walks alive at t={last_time}: "
              f"{curves['surviving'][-1]}/{curves['walks']}")

        if panel["legend"]:
            # Re-adding the style key as an artist keeps the second ``legend`` call on the
            # same axes from replacing it.
            axis.add_artist(cmn_walkpanel.style_legend(
                axis, latent=False, loc="lower right", bbox_to_anchor=(0.985, 0.0),
                fontsize=WALK_LEGEND_FONTSIZE, borderpad=0.3, borderaxespad=0.2,
                handlelength=1.8, labelspacing=0.2))
            cmn_walkpanel.cut_legend(axis, fractions, labels=R_LABELS,
                                     fontsize=WALK_CUT_FONTSIZE, handlelength=1.6,
                                     borderpad=0.2, labelspacing=0.25)

        draw_cut_inset(axis, panel)

    # Anything that dips below the frame is therefore cut off, which is worth saying out loud
    # rather than leaving to the eye.
    if floor < 0.0:
        print(f"  note: lowest drawn value is {floor:+.3f}, clipped by the [0, 1] y limits")


# ════════════════════════════════════ Assembly ════════════════════════════════════
def schematic_pdf():
    """Keep the vector PDF faithful to the Inkscape-authored SVG."""
    if (not os.path.exists(SCHEMATIC_PDF)
            or os.path.getmtime(SCHEMATIC_PDF) < os.path.getmtime(SCHEMATIC_SVG)):
        subprocess.run([
            "inkscape", SCHEMATIC_SVG, "--export-type=pdf",
            f"--export-filename={SCHEMATIC_PDF}"], check=True)
    return fitz.open(SCHEMATIC_PDF)


def build(payload, path):
    figure = plt.figure(figsize=(21.0, 15.0))
    grid = figure.add_gridspec(
        2, 5, hspace=0.36, wspace=0, height_ratios=(1.0, 0.98),
        width_ratios=(1.1, 0.22, 1.0, 0.10, 1.0),
        left=0.035, right=0.97, bottom=0.085, top=0.955)
    schematic_axis = figure.add_subplot(grid[:, 0])
    schematic_axis.set_axis_off()
    schematic_axis.set_title("Prediction pipeline", pad=10)
    dfe_axes = [figure.add_subplot(grid[0, 2])]
    dfe_axes.append(figure.add_subplot(grid[0, 4], sharey=dfe_axes[0]))
    walk_axes = [figure.add_subplot(grid[1, 2])]
    walk_axes.append(figure.add_subplot(grid[1, 4], sharey=walk_axes[0]))

    legend, blocks = build_dfe_row(dfe_axes, payload)
    build_autocorr_row(walk_axes)

    # The blocks are positioned relative to an already-drawn legend, so the canvas has to
    # have been laid out once before they can be placed.
    figure.canvas.draw()
    place_parameter_blocks(dfe_axes, legend, blocks)

    # A belongs to the full-height schematic; the plotted panels read B/C above D/E.
    schematic_letter_y = 1 + 0.035 * (
        dfe_axes[0].get_position().height / schematic_axis.get_position().height)
    schematic_axis.text(-0.075, schematic_letter_y, "A",
                        transform=schematic_axis.transAxes,
                        ha="left", va="bottom", fontsize=18, fontweight="heavy")
    for axes, tags in ((dfe_axes, "BC"), (walk_axes, "DE")):
        for axis, tag in zip(axes, tags):
            axis.text(-0.075, 1.035, tag, transform=axis.transAxes, ha="left",
                      va="bottom", fontsize=18, fontweight="heavy")

    # Inkscape renders the SVG faithfully as vector PDF; PyMuPDF places it in the
    # spanning cell.  The fixed page size maps axes bounds directly to PDF points.
    bounds = schematic_axis.get_position()
    plot_pdf = BytesIO()
    figure.savefig(plot_pdf, format="pdf")
    plt.close(figure)
    plot_pdf.seek(0)
    assembled = fitz.open(stream=plot_pdf.read(), filetype="pdf")
    schematic = schematic_pdf()
    page = assembled[0]
    vertical_bleed = 0.015 * bounds.height
    destination = fitz.Rect(
        bounds.x0 * page.rect.width,
        (1 - bounds.y1 - vertical_bleed) * page.rect.height,
        bounds.x1 * page.rect.width,
        (1 - bounds.y0 + vertical_bleed) * page.rect.height)
    page.show_pdf_page(destination, schematic, 0, keep_proportion=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assembled.save(path, garbage=4, deflate=True)
    schematic.close()
    assembled.close()
    print(f"Saved: {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true",
                        help="Recompute the DFE fits instead of using the cached JSON.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    payload = load_or_fit(args.refit)
    build(payload, os.path.join(OUT_DIR, "fig4_autocorrelation.pdf"))


if __name__ == "__main__":
    main()
