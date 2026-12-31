#!/usr/bin/env python3
r"""Table S5: fitted FGM parameters for every background the paper simulates from.

Four DFEs, one row each, all fitted by the same full unbinned maximum likelihood as Figure 4
(``code_figs/fig4_autocorrelation.py``, cached in ``cache/shared/fgm_fits.json``).  Point estimates come
from that cache. Only the dimension intervals may require extra fixed-n fits.  Run ``python code_figs/fig4_autocorrelation.py`` first if the cache is missing an entry.

WHAT THE ROWS ARE, AND WHY THESE FOUR.  Every adaptive walk in the paper starts from a fitted
background, and there are exactly four of them:

  REL606 (Limdi, LB)      the founder of the six Ara-N transitions in TableS1
  REL607 (Limdi, LB)      the founder of the six Ara+N transitions in TableS1
  Couce 0K (REL606, DM25) the early side of 0K -> 2K and 0K -> 15K in TableS2
  Couce 2K (DM25)         the early side of 2K -> 15K in TableS2

The two Limdi ancestors are separate rows rather than one because they are separate strains --
REL607 carries the araA marker -- and because they are fitted independently on their own gene
sets, so nothing forces their parameters to agree.  That they land close together is a result,
not a construction.

    COUCE 2K IS NOT AN ANCESTOR.  It is an evolved background 2,000 generations along the
    ARA+2 lineage, fitted for the same reason the ancestors are: the 2K -> 15K walk has to
    start on the landscape the population was actually on at 2K.  Starting it from the 0K fit
    would ask the model to re-traverse 2,000 generations it has already covered, and would
    predict a decay from the wrong radius.  It is also the only background in either dataset
    that is fitted while ALSO being an endpoint of a fitted transition, which makes the 0K/2K
    pair the one direct test of the picture's central geometric claim -- that the population
    moves toward the peak, so the fitted radius should FALL between them.  It does, in both
    models.  Note this is one comparison on one lineage, not a fitted trend.

TWO MODELS, ON THE SAME SAMPLE.

  canonical     Fisher's Geometric Model with isotropic Gaussian mutations,
                delta ~ N(0, sigma^2 I_n) and s = -x.delta - ||delta||^2 / 2.
                Parameters n, r, sigma.
  heavy-tailed  the same geometry with a beta-prime radial mixture on the mutation length:
                delta = sqrt(q) omega with q = sigma^2 T and T ~ BetaPrime(n/2, mu).
                mu = 1/2 is a radial Cauchy; mu -> infinity at fixed sigma^2 recovers the
                canonical model.  Parameters n, r, sigma, mu.

The Limdi and Couce fits are conditional on ``s >= -0.5`` and ``s >= -0.2`` respectively,
where their assays stop resolving deleterious effects. Both use every retained effect with no tail trimming --
so the two logliks are maximised on the same sample and ``dloglik`` compares them directly.
Neither is convolved with the published measurement errors, which is what makes them the right
input to a walk that RE-ADDS those errors afterwards; using an error-aware fit there would count
the measurement noise twice.

    MU IS BELOW 1 FOR BOTH LIMDI ANCESTORS AND ABOVE IT FOR BOTH COUCE BACKGROUNDS, and that
    is not a cosmetic difference.  ``T ~ BetaPrime(n/2, mu)`` has a finite mean only for
    mu > 1, so at mu ~ 0.34-0.39 the Limdi mutation-size distribution has no mean at all.
    Any quantity defined through a mean squared mutation size -- the radial and angular
    scrambling timescales of the main text among them -- is therefore undefined for those two
    rows and is deliberately not tabulated here.  Read n, r and sigma as the parameters of a
    fitted density, not as a mutation size and a distance in the canonical sense.

WHICH n IS REPORTED.  Both.  ``n_cont`` is the continuous optimum and ``n`` is the better of its
two integer neighbours with the remaining parameters re-maximised at each -- a profile likelihood
in n.  The integer is the one to quote, because n counts phenotypic dimensions and only integers
are realisable, and on all four rows it is also the n the walks are simulated at.  ``r``,
``sigma`` and ``mu`` are always taken from the INTEGER fit, never mixed across the two: at fixed
data the parameters trade off strongly against n, so pairing one fit's n with another's sigma
describes no fitted density.

    n IS WEAKLY IDENTIFIED IN THE HEAVY-TAILED MODEL.  These beta-prime fits have a shallow
    profile in n -- the loglik moves by well under a nat across neighbouring integers -- so the
    integer column should be read as the ridge's location, not as a sharp estimate.

WHAT THE WALKS ACTUALLY SIMULATE AT (``heavy_*_walk``).  These are not recomputed from the fit
file: they are read out of the metadata of the walk cache each background's walks are stored in,
so the column says what is on disk rather than what should be.  Since the merge into
``cmn/cmn_walksim.py`` every walk starts from the integer refit reported beside it, so the two
halves of the table agree exactly and the column is a check rather than a caveat.  It earns its
place because it did not always agree: the pre-merge drivers took the CONTINUOUS optimum and
merely rounded its n, keeping that fit's r, sigma and mu, which differed from the reported
integer refit by up to 1.4%.  A future divergence would show up here instead of silently.
A missing walk cache (cache/shared/fgm_ht) is simulated on first use; ``nan`` means none could
be found or built for that background.

For n, the approximate 95% profile interval includes consecutive integers around the
integer MLE within 1.921 log-likelihood units of its maximum (chi-square, one df).
The cutoff is nominal because n is discrete and the support depends on r.
The approximate 95% confidence intervals for r, sigma and mu are observed-information
(Wald) intervals in log-parameter coordinates, conditional on the reported integer n.
Canonical lower limits are clipped to the support of the observed data. These describe
local likelihood curvature; they do not account for uncertainty in choosing n.

    data/TableS5_fgm_params.csv
    columns: dataset, background, assay, N, s_min, s_max,
             canon_n_cont, canon_n, canon_n_ci_low, canon_n_ci_high, canon_r, canon_r_ci_low, canon_r_ci_high,
             canon_sigma, canon_sigma_ci_low, canon_sigma_ci_high, canon_loglik,
             heavy_n_cont, heavy_n, heavy_n_ci_low, heavy_n_ci_high, heavy_r, heavy_r_ci_low, heavy_r_ci_high,
             heavy_sigma, heavy_sigma_ci_low, heavy_sigma_ci_high,
             heavy_mu, heavy_mu_ci_low, heavy_mu_ci_high, heavy_loglik,
             heavy_n_walk, heavy_r_walk, heavy_sigma_walk, heavy_mu_walk,
             dloglik_heavy_minus_canon

Run:
    python code_figs/TableS5_fgm_params.py
    python code_figs/TableS5_fgm_params.py --latex     # a tabular for the SI
"""
import argparse
import csv
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from scipy.optimize import minimize
from scipy.stats import chi2
import numpy as np  # noqa: E402
from cmn import cmn_walksim  # noqa: E402
from cmn import cmn_exper, cmn_fgm  # noqa: E402
from cmn.cmn_cauchy_fgm import cauchy_fgm_dfe_logpdf, cauchy_fgm_survival  # noqa: E402
from cmn.cmn_exper import DATA_DIR  # noqa: E402

FIT_JSON = cmn_walksim.FIT_JSON
OUT_CSV = os.path.join(DATA_DIR, "TableS5_fgm_params.csv")

COLUMNS = ["dataset", "background", "assay", "N", "s_min", "s_max",
           "canon_n_cont", "canon_n", "canon_n_ci_low", "canon_n_ci_high", "canon_r", "canon_r_ci_low", "canon_r_ci_high",
           "canon_sigma", "canon_sigma_ci_low", "canon_sigma_ci_high", "canon_loglik",
           "heavy_n_cont", "heavy_n", "heavy_n_ci_low", "heavy_n_ci_high", "heavy_r", "heavy_r_ci_low", "heavy_r_ci_high",
           "heavy_sigma", "heavy_sigma_ci_low", "heavy_sigma_ci_high",
           "heavy_mu", "heavy_mu_ci_low", "heavy_mu_ci_high", "heavy_loglik",
           "heavy_n_walk", "heavy_r_walk", "heavy_sigma_walk", "heavy_mu_walk",
           "dloglik_heavy_minus_canon"]

# The assay field uses the paper's LB and DM25 dataset names. Both competitions
# took place in DM25. See data/README_data.md for the starting samples.
ROWS = (
    ("limdi_REL606", "Limdi", "REL606", "LB"),
    ("limdi_REL607", "Limdi", "REL607", "LB"),
    ("couce_0K", "Couce", "REL606 (0K)", "DM25"),
    ("couce_2K", "Couce", "ARA+2 (2K)", "DM25"),
)


def load_fits(path=FIT_JSON):
    """The stored fits, made first (by fig4's fit) if the file is missing."""
    with open(cmn_walksim.ensure_fits(path), encoding="utf-8") as handle:
        stored = json.load(handle)
    entries = stored.get("datasets", {})
    missing = [key for key, *_ in ROWS if key not in entries]
    if missing:
        raise SystemExit(
            f"{path} has no fit for: {', '.join(missing)}.\n"
            "Run  python code_figs/fig4_autocorrelation.py  to add them.")
    return entries


def retained_effects(key, cut):
    """Reload exactly the effects used in the cached Figure 4 fit."""
    if key.startswith("limdi_"):
        effects = cmn_exper.limdi_gene_series(key.removeprefix("limdi_")).to_numpy(float)
    else:
        effects = cmn_exper.load_couce_segment_series(key.removeprefix("couce_")).to_numpy(float)
    return effects[np.isfinite(effects) & (effects >= cut)]


def negative_loglik(effects, cut, n, params, heavy):
    if heavy:
        log_density = cauchy_fgm_dfe_logpdf(
            effects, n=n, r=params["r"], sigma=params["sigma"], mu=params["mu"])
        survival = cauchy_fgm_survival(
            cut, n=n, r=params["r"], sigma=params["sigma"], mu=params["mu"])
    else:
        log_density = cmn_fgm.fgm_dfe_logpdf(
            effects, n=n, r=params["r"], sigma=params["sigma"])
        survival = cmn_fgm.fgm_survival(
            cut, n=n, r=params["r"], sigma=params["sigma"])
    if np.any(~np.isfinite(log_density)) or not np.isfinite(survival) or survival <= 0:
        return np.inf
    return float(-np.sum(log_density) + len(effects) * np.log(survival))


def dimension_interval(effects, cut, result, heavy):
    """Connected integer profile around the MLE using a nominal 95% LR cutoff.

    Reuse Figure 4's neighbours, then warm-start each additional fit from the
    preceding dimension. The chi-square calibration is approximate for discrete n.
    """
    best = result["fit"]
    cutoff = chi2.ppf(0.95, df=1) / 2
    names = ("r", "sigma", "mu") if heavy else ("r", "sigma")
    # Parameterise the radius by its excess over the observed support boundary.
    floor = np.sqrt(max(0, 2 * effects.max()))

    def endpoint(direction):
        previous = best
        n = int(best["n"])
        while 2 <= n + direction <= 500:  # Figure 4's N_BOUNDS
            trial = n + direction
            cached = result["candidates"].get(str(trial))
            if cached:
                fit = cached["fit"]
            else:
                def unpack(theta):
                    params = dict(zip(names, np.exp(theta)))
                    params["r"] += floor
                    return params

                def objective(theta):
                    return negative_loglik(effects, cut, trial, unpack(theta), heavy)

                start = np.array([previous[name] for name in names])
                start[0] -= floor
                opt = minimize(objective, np.log(start), method="Nelder-Mead",
                               options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 1000})
                if not opt.success or not np.isfinite(opt.fun):
                    raise RuntimeError(f"Profile fit failed at n={trial}: {opt.message}")
                fit = dict(unpack(opt.x), loglik=-opt.fun)
            drop = best["loglik"] - fit["loglik"]
            if drop < -1e-3 or not np.isfinite(drop):
                raise ValueError(f"Invalid cached maximum or profile at n={trial}")
            if drop > cutoff:
                break
            n, previous = trial, fit
        return n

    return endpoint(-1), endpoint(1)


def parameter_intervals(effects, cut, fit, heavy):
    """Local 95% Wald intervals from observed information with integer n held fixed.

    Work in log(r, sigma[, mu]) so limits stay positive. The central-difference Hessian
    includes mixed derivatives, and its inverse retains parameter covariances.
    """
    names = ("r", "sigma", "mu") if heavy else ("r", "sigma")
    center = np.log([fit[name] for name in names])
    step = 1.0e-4
    n = fit["n"]

    def objective(theta):
        value = negative_loglik(effects, cut, n, dict(zip(names, np.exp(theta))), heavy)
        if not np.isfinite(value):
            raise ValueError("nonfinite likelihood while calculating confidence intervals")
        return value

    # A stale fit cache would give intervals around the wrong point or sample.
    at_fit = objective(center)
    if abs(at_fit + fit["loglik"]) > 1.0e-3:
        raise ValueError(f"cached fit and current effects disagree: {-at_fit} vs {fit['loglik']}")

    basis = np.eye(len(names)) * step
    hessian = np.empty((len(names), len(names)))
    for i in range(len(names)):
        hessian[i, i] = (objective(center + basis[i]) - 2 * at_fit
                         + objective(center - basis[i])) / step**2
        for j in range(i):
            hessian[i, j] = hessian[j, i] = (
                objective(center + basis[i] + basis[j])
                - objective(center + basis[i] - basis[j])
                - objective(center - basis[i] + basis[j])
                + objective(center - basis[i] - basis[j])) / (4 * step**2)
    eigenvalues = np.linalg.eigvalsh(hessian)
    if eigenvalues[0] <= 0:
        raise ValueError(f"observed information is not positive definite: {eigenvalues}")
    errors = np.sqrt(np.diag(np.linalg.inv(hessian)))
    intervals = {name: tuple(np.exp(center[i] + sign * 1.959963984540054 * errors[i])
                              for sign in (-1, 1)) for i, name in enumerate(names)}
    if not heavy:
        # The canonical density has a parameter-dependent support. A symmetric Wald
        # interval can cross the observed maximum-effect boundary, particularly for r.
        # Report only values where every observed effect has finite likelihood.
        for i, name in enumerate(names):
            lower, upper = intervals[name]
            trial = center.copy()
            trial[i] = np.log(lower)
            try:
                objective(trial)
            except ValueError:
                infeasible, feasible = trial[i], center[i]
                for _ in range(50):
                    trial[i] = (infeasible + feasible) / 2
                    try:
                        objective(trial)
                    except ValueError:
                        infeasible = trial[i]
                    else:
                        feasible = trial[i]
                intervals[name] = (float(np.exp(feasible)), upper)
    return intervals


def walk_parameters(fit_key):
    """The parameters the stored walks for one background were actually simulated at.

    Every transition sharing a fit_key is simulated on the same landscape -- the six clones of
    an ancestor differ only in their observation layer -- so the first cache found answers for
    the background.  A missing cache gives NaN rather than a fallback: quietly substituting the
    fit file's own numbers would make the column agree by construction and check nothing.
    """
    empty = {"n": float("nan"), "r": float("nan"),
             "sigma": float("nan"), "mu": float("nan")}
    matches = [t for t in cmn_walksim.TRANSITIONS.values() if t.fit_key == fit_key]
    if not matches:
        return empty
    try:
        path = cmn_walksim.find_cache(matches[0])
    except (FileNotFoundError, RuntimeError):
        return empty
    with np.load(path, allow_pickle=False) as cached:
        model = json.loads(str(cached["metadata"].item()))["model"]
    return {"n": int(model["n_simulation"]), "r": float(model["radius"]),
            "sigma": float(model["sigma"]), "mu": float(model["mu"])}


def build_rows(entries):
    """One record per background, integer-n parameters throughout.

    ``dloglik`` is taken at the integer fits, which is the pair actually reported, rather than
    at the continuous optima; the two differ by well under a nat here but the reported number
    should be the one the reported parameters produce.
    """
    rows = []
    for key, dataset, background, assay in ROWS:
        entry = entries[key]
        info = entry["dataset"]
        canonical = entry["canonical_integer_n"]["fit"]
        heavy = entry["heavy_tailed_integer_n"]["fit"]
        cut = float(info["observed_lower_cut"])
        effects = retained_effects(key, cut)
        if effects.size != int(info["N"]):
            raise ValueError(f"{key}: cached N={info['N']} differs from current N={effects.size}")
        canon_ci = parameter_intervals(effects, cut, canonical, heavy=False)
        heavy_ci = parameter_intervals(effects, cut, heavy, heavy=True)
        canon_n_ci = dimension_interval(effects, cut, entry["canonical_integer_n"], False)
        heavy_n_ci = dimension_interval(effects, cut, entry["heavy_tailed_integer_n"], True)
        # Read back from the cache the walks are actually stored in, not recomputed from the
        # fit file.  See WHAT THE WALKS ACTUALLY SIMULATE AT in the docstring.
        walk = walk_parameters(key)
        rows.append({
            "key": key,
            "dataset": dataset,
            "background": background,
            "assay": assay,
            "N": int(info["N"]),
            "s_min": float(info["minimum"]),
            "s_max": float(info["maximum"]),
            "canon_n_cont": float(entry["canonical_full_mle"]["fit"]["n"]),
            "canon_n": int(round(canonical["n"])),
            "canon_n_ci_low": canon_n_ci[0],
            "canon_n_ci_high": canon_n_ci[1],
            "canon_r": float(canonical["r"]),
            "canon_r_ci_low": canon_ci["r"][0],
            "canon_r_ci_high": canon_ci["r"][1],
            "canon_sigma": float(canonical["sigma"]),
            "canon_sigma_ci_low": canon_ci["sigma"][0],
            "canon_sigma_ci_high": canon_ci["sigma"][1],
            "canon_loglik": float(canonical["loglik"]),
            "heavy_n_cont": float(entry["heavy_tailed_full_mle"]["fit"]["n"]),
            "heavy_n": int(round(heavy["n"])),
            "heavy_n_ci_low": heavy_n_ci[0],
            "heavy_n_ci_high": heavy_n_ci[1],
            "heavy_r": float(heavy["r"]),
            "heavy_r_ci_low": heavy_ci["r"][0],
            "heavy_r_ci_high": heavy_ci["r"][1],
            "heavy_sigma": float(heavy["sigma"]),
            "heavy_sigma_ci_low": heavy_ci["sigma"][0],
            "heavy_sigma_ci_high": heavy_ci["sigma"][1],
            "heavy_mu": float(heavy["mu"]),
            "heavy_mu_ci_low": heavy_ci["mu"][0],
            "heavy_mu_ci_high": heavy_ci["mu"][1],
            "heavy_loglik": float(heavy["loglik"]),
            "heavy_n_walk": walk["n"],
            "heavy_r_walk": walk["r"],
            "heavy_sigma_walk": walk["sigma"],
            "heavy_mu_walk": walk["mu"],
            "dloglik_heavy_minus_canon": float(heavy["loglik"] - canonical["loglik"]),
        })
    return rows


def write_table(rows, out_csv):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([f"{row[column]:.8g}" if isinstance(row[column], float)
                             else row[column] for column in COLUMNS])


def latex_table(rows):
    """Render the seven-column SI table from the same estimates as the CSV."""
    def estimate(row, prefix, name, digits):
        if name == "mu" and prefix == "canon":
            return "---"
        key = f"{prefix}_{name}"
        return (rf"${row[key]:.{digits}f}\ "
                rf"[{row[key + '_ci_low']:.{digits}f},\,{row[key + '_ci_high']:.{digits}f}]$")

    lines = [
        r"\begin{table}[H]",
        r"    \centering",
        r"    \caption{",
        r"        \textbf{Inferred FGM parameters for the Couce et al.\ datasets.}",
        r"        We fitted the canonical and heavy-tailed models to each background's DFE separately",
        r"        by maximum likelihood (see \emph{Inference of FGM parameters}).",
        r"        Brackets give approximate $95\%$ confidence intervals.",
        r"        For integer $n$, we include values for which twice the drop in profile log-likelihood",
        r"        from its integer maximum is at most $3.84$, the 95th percentile of the $\chi^2_1$ distribution.",
        r"        For $R$, $\sigma$ and $\mu$, we use Wald intervals based on observed Fisher information",
        r"        in log coordinates at the fitted $n$, clipping canonical lower limits to the support of the data.",
        r"        Only the heavy-tailed model has a tail parameter $\mu$.",
        r"    }",
        r"    \label{tab:fgm_params}",
        r"    \small",
        r"    \setlength{\tabcolsep}{3pt}",
        r"    \begin{tabular}{@{}lllllll@{}}",
        r"        \toprule",
        r"        Dataset & Background & Model & $n$ & $R$ & $\sigma$ & $\mu$ \\",
    ]
    for row in rows:
        lines.append(r"        \midrule")
        background = row["background"].replace("ARA+", "Ara+")
        for prefix, label in (("canon", "Canonical"), ("heavy", "Heavy-tailed")):
            lines.append(
                f"        {row['assay']} & {background} & {label} & "
                f"{estimate(row, prefix, 'n', 0)} & "
                f"{estimate(row, prefix, 'r', 4)} & "
                f"{estimate(row, prefix, 'sigma', 3)} & "
                f"{estimate(row, prefix, 'mu', 3)}" + r" \\")
    lines += [r"        \bottomrule", r"    \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT_CSV)
    parser.add_argument("--latex", action="store_true",
                        help="also print a LaTeX tabular for the SI")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rows = build_rows(load_fits())
    write_table(rows, args.out)

    print("\nFGM fits, integer n, assay-specific lower cuts, no error convolution")
    print("parentheses give the continuous-n optimum the integer was profiled around")
    header = (f"{'data':<7}{'background':<14}{'assay':<7}{'N':>7}"
              f"{'canon n':>12}{'r':>8}{'sigma':>9}{'loglik':>11}"
              f"{'heavy n':>12}{'r':>8}{'sigma':>9}{'mu':>8}{'loglik':>11}{'dloglik':>10}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['dataset']:<7}{row['background']:<14}{row['assay']:<7}{row['N']:>7}"
              f"{row['canon_n']:>6} ({row['canon_n_cont']:>4.1f})"
              f"{row['canon_r']:>8.3f}{row['canon_sigma']:>9.5f}{row['canon_loglik']:>11.1f}"
              f"{row['heavy_n']:>6} ({row['heavy_n_cont']:>4.1f})"
              f"{row['heavy_r']:>8.3f}{row['heavy_sigma']:>9.5f}{row['heavy_mu']:>8.3f}"
              f"{row['heavy_loglik']:>11.1f}"
              f"{row['dloglik_heavy_minus_canon']:>+10.1f}")

    print("\nApproximate 95% confidence intervals")
    for row in rows:
        for prefix, label in (("canon", "canonical"), ("heavy", "heavy-tailed")):
            intervals = "  ".join(
                f"{name} [{row[f'{prefix}_{name}_ci_low']:.5g}, "
                f"{row[f'{prefix}_{name}_ci_high']:.5g}]"
                for name in (("n", "r", "sigma", "mu") if prefix == "heavy" else ("n", "r", "sigma")))
            print(f"  {row['background']:<14} {label:<12} {intervals}")
    print("  n uses the integer likelihood profile with a nominal LR cutoff of 3.84 (95th percentile of chi-square with 1 df).")
    print("  Other intervals use observed information conditional on the fitted n.")
    print("  Canonical lower limits are clipped to the observed-data support.")

    # The one comparison in this table that is a claim rather than a description: the same
    # lineage 2,000 generations apart, so the fitted radius should have fallen.
    by_key = {row["key"]: row for row in rows}
    early, late = by_key["couce_0K"], by_key["couce_2K"]
    print("\nCouce ARA+2, 0K -> 2K, the one lineage fitted at two timepoints:")
    for model in ("canon", "heavy"):
        r0, r2 = early[f"{model}_r"], late[f"{model}_r"]
        print(f"  {model:<6} r {r0:.3f} -> {r2:.3f}  ({100 * (r2 - r0) / r0:+.1f}%)"
              f"   n {early[f'{model}_n']} -> {late[f'{model}_n']}")
    print("  The population moves toward the optimum, so a falling r is the expected sign.")
    print("  One lineage, one interval -- a consistency check, not a fitted trend.")

    # The reported integer refit against what the walks were actually run at, so the gap is
    # on the record rather than something a reader has to discover by opening a cache.
    print("\nreported integer fit vs the parameters the stored walks were simulated at:")
    hdr = (f"  {'background':<14}{'n':>4}{'n_walk':>8}{'r':>9}{'r_walk':>9}{'d%':>7}"
           f"{'sigma':>10}{'sigma_walk':>12}{'d%':>7}{'mu':>8}{'mu_walk':>9}{'d%':>7}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for row in rows:
        def gap(key):
            reported, walked = row[f"heavy_{key}"], row[f"heavy_{key}_walk"]
            return 100.0 * (walked - reported) / reported if reported else float("nan")
        print(f"  {row['background']:<14}{row['heavy_n']:>4}{row['heavy_n_walk']:>8}"
              f"{row['heavy_r']:>9.4f}{row['heavy_r_walk']:>9.4f}{gap('r'):>+7.2f}"
              f"{row['heavy_sigma']:>10.5f}{row['heavy_sigma_walk']:>12.5f}"
              f"{gap('sigma'):>+7.2f}"
              f"{row['heavy_mu']:>8.4f}{row['heavy_mu_walk']:>9.4f}{gap('mu'):>+7.2f}")

    print("\nn       = phenotypic dimension: the better integer neighbour of the continuous")
    print("          optimum, with r, sigma and mu re-maximised at that n.  The heavy-tailed")
    print("          profile in n is shallow, so read it as the ridge, not a sharp estimate")
    print("r       = distance to the fitness optimum; sigma = mutation scale")
    print("mu      = beta-prime shape.  BELOW 1 for both Limdi ancestors, so their mutation-size")
    print("          distribution has no finite mean and no timescale built on one is defined")
    print("*_walk  = the parameters read back from the stored walk caches themselves")
    print("          simulate; the reported columns re-maximise r, sigma and mu at the")
    print("          pinned integer n instead.  Quote the reported ones")
    print("dloglik = heavy-tailed minus canonical, both maximised on the same sample")
    print(f"\nSaved {args.out}")

    if args.latex:
        print("\n" + latex_table(rows))


if __name__ == "__main__":
    main()
