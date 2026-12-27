#!/usr/bin/env python3
r"""Table S2: DFE autocorrelation along the Couce Ara+2 lineage.

The Couce analog of TableS1.  For every transition ``early -> late`` we ask how well a
knockout's fitness effect measured in the EARLIER background predicts its effect in the LATER
one, over the segments assayed in both. We report Pearson r for all matched segments
and for the bulk defined by the early measurement. Data: Couce et al., three sequenced
timepoints of the LTEE Ara+2 lineage (data/data_couce), per-SEGMENT transposon-insertion
effects.  Effects are log-fitness selection coefficients, so no conversion is needed.

WHAT THE ROWS ARE.

  3 TRANSITIONS -- the whole lineage, every ordered pair of the three timepoints:

        0K -> 2K     2,000 generations
        0K -> 15K   15,000 generations
        2K -> 15K   13,000 generations

      0K is the REL607 ancestor.  The three libraries were mutagenised INDEPENDENTLY, so a
      matched pair is two separate experiments on two genomes and the pairing is exact only
      because it is keyed on ``alle`` = "<ORF>-<segment 1..5>", the sub-genic unit the authors'
      own scripts match on.  ``site`` is one representative coordinate out of the ``abn``
      insertions pooled into a segment and differs between timepoints for 40% of shared
      segments, so matching on it would be wrong; see the block comment in ``cmn/cmn_exper.py``.

  3 FIT-VARIANT ROWS, one per timepoint -- "<timepoint> fit1 -> fit2".

      READ THESE AS AN UPPER BOUND ON THE CEILING, NOT AS A TECHNICAL CONTROL.  The release
      publishes no independent replicate of a Couce timepoint.  What it does publish is three
      fits of the same five read-count timepoints per segment -- ``fitted`` / ``fitted1`` /
      ``fitted2`` -- and these rows correlate the second against the first.

      ``fitted`` is the plain log-frequency slope (regressing log(count / library total) on the
      timepoint index reproduces it at r = 0.9999, scale 0.150 = 1/6.644, which identifies the
      units as per-generation at log2(100) generations per daily 1:100 transfer).  ``fitted1``
      -- the one the authors use and the one every figure and table in this repo is built on --
      and ``fitted2`` are undocumented variants of that same regression, and no subset of the
      five timepoints reproduces either better than the full set does.

      Because both read the SAME counts their errors are strongly correlated, and the numbers
      say so: if they were independent, ``fitted1 - fitted2`` would have spread
      sqrt(sterr1^2 + sterr2^2), and it is 0.42 / 0.45 / 0.37 times that at 0K / 2K / 15K.  The
      genuinely independent Limdi green/red channels score 1.5-1.8 on the same test.  So these
      rows understate the assay's noise and their r (0.97-0.98 at full range) is a ceiling the
      true reproducibility cannot exceed -- useful because every transition sits far below it,
      but not a substitute for a replicate.

    THE COUCE DFE HAS NO LETHAL TAIL, which is why this table exists separately from TableS1
    rather than as extra rows in it.  Across all three timepoints exactly one segment of 38,882
    falls below s = -0.3, and it never enters a matched pair.  The knockouts that are lethal in
    DM25 are absent from the library rather than filtered out of the analysis.  A percentile of
    the Couce ancestor therefore lands at s ~ -0.03 where the same percentile of a Limdi
    ancestor lands at s ~ -0.25, and on shared genes of the same strain s_Limdi ~ 1.4 s_Couce,
    so no row here is commensurate with a row there.  Compare within this table only.

ALL AND BULK. Each row reports Pearson r for all matched pairs (r_100) and for
the bulk (r_98). Figures 2F, 4E and S15 use the same 2% cut.

The bulk excludes the largest floor(0.02 × n) absolute effects on the early side
(fitted1 for fit-variant rows). Stable sorting preserves the input order for ties.
The smallest excluded |s| is cut_98. The later measurement does not enter the ranking.

MEASUREMENT NOISE.  The unweighted correlations report the observed segment effects
directly. The fit-variant rows compare two estimates from the same read counts.

FIXED BACKGROUND MUTATIONS (``n_fixed_mut``).  Mutations fixed DURING the interval: roughly 8
between 0K and 2K and 22 between 2K and 15K~\cite{ltee_muts}, as quoted in the main text, hence
30 cumulative over 0K -> 15K. The three fit-variant rows carry 0 because each compares
two fits of the same library. ``delta_gen`` gives the elapsed generations.

THE WEIGHTED COLUMN, ``r_100_w``.  Exactly the pairs of ``r_100`` -- no segment filtered, by
effect size or by error -- but each weighted by w = 1/(sterr_early^2 + sterr_late^2).  This is
NOT disattenuation: it does not divide the noise out, it changes which segments dominate the
sum, demoting the badly measured ones instead of trusting them equally.

    data/TableS2_couce_autocorr.csv
    columns: dataset, transition, kind, delta_gen, n_fixed_mut,
             n_100, r_100, r_100_w, n_98, cut_98, r_98

Run:
    python code_figs/TableS2_couce_autocorr.py
"""
import argparse
import csv
import os
import sys

import numpy as np
try:
    from scipy.stats import pearsonr as scipy_pearsonr
except ImportError:  # The table itself needs only NumPy; p-values below are optional diagnostics.
    scipy_pearsonr = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from cmn import cmn_exper  # noqa: E402
from cmn.cmn_exper import DATA_DIR  # noqa: E402

OUT_CSV = os.path.join(DATA_DIR, "TableS2_couce_autocorr.csv")
COLUMNS = ["dataset", "transition", "kind", "delta_gen", "n_fixed_mut",
           "n_100", "r_100", "r_100_w",
           "n_98", "cut_98", "r_98"]

# Same Couce cut as Figures 2F, 4E and S15.
TAIL_EXCLUSIONS = (0.0, 0.02)


def kept_indices(values, fraction):
    """Indices surviving a ``fraction`` cut of the largest-|value| entries."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(np.abs(values), kind="stable")
    return order[: values.size - int(np.floor(fraction * values.size))]


def magnitude_cut(values, fraction):
    """The |value| threshold at or above which entries were dropped; inf when none were."""
    values = np.asarray(values, dtype=float)
    removed = int(np.floor(fraction * values.size))
    if removed == 0:
        return np.inf
    order = np.argsort(np.abs(values), kind="stable")
    return float(np.abs(values[order[values.size - removed]]))

# Sequenced timepoints of the Ara+2 lineage, and the elapsed generations of each ordered pair.
COUCE_TIMEPOINTS = ("0K", "2K", "15K")
GENERATIONS = {"0K": 0, "2K": 2000, "15K": 15000}
COUCE_TRANSITIONS = (("0K", "2K"), ("0K", "15K"), ("2K", "15K"))
# Mutations fixed DURING each interval, from ltee_muts as quoted in the main text: roughly 8
# over 0K -> 2K and 22 over 2K -> 15K, hence 30 cumulative.  Not derivable in this repo -- the
# local LTEE table carries the 50K timepoint only -- so these are literals, exactly as TableS1's
# N_FIXED_MUT is.
N_FIXED_MUT = {("0K", "2K"): 8, ("0K", "15K"): 30, ("2K", "15K"): 22}


def pearson(a, b):
    """Pearson r over the entries finite in both a and b, plus the pair count."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    n = int(mask.sum())
    if n < 3 or np.std(a[mask]) == 0.0 or np.std(b[mask]) == 0.0:
        return np.nan, n
    x, y = a[mask], b[mask]
    dx, dy = x - np.mean(x), y - np.mean(y)
    denominator = np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))
    return (float(np.sum(dx * dy) / denominator) if denominator > 0.0 else np.nan), n


def inverse_variance_pearson(a, a_err, b, b_err):
    """Pearson r with every segment weighted by w = 1/(sterr_early^2 + sterr_late^2).

    Same pairs as ``r_100`` -- nothing is filtered, by effect size or by error -- only counted
    differently.  A pair is dropped only where a sterr is missing or non-positive, which does
    not happen anywhere in the three Couce timepoints; the count used is returned so the caller
    can flag any shortfall.
    """
    m = (np.isfinite(a) & np.isfinite(b) & np.isfinite(a_err) & np.isfinite(b_err)
         & (a_err > 0) & (b_err > 0))
    n = int(m.sum())
    if n < 3:
        return np.nan, n
    x, y = a[m], b[m]
    w = 1.0 / (a_err[m] ** 2 + b_err[m] ** 2)
    w = w / w.sum()
    dx, dy = x - (w * x).sum(), y - (w * y).sum()
    denom = np.sqrt((w * dx * dx).sum() * (w * dy * dy).sum())
    return (float((w * dx * dy).sum() / denom) if denom > 0 else np.nan), n


def early_exclusion_ladder(a, b):
    """Pearson r over finite pairs and the 98% bulk ranked by |a|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    ladder = []
    for frac in TAIL_EXCLUSIONS:
        kept = kept_indices(a, frac)
        r, n = pearson(a[kept], b[kept])
        ladder.append({
            "frac": frac,
            "pct": int(round(100 * (1.0 - frac))),
            "n": n,
            "r": r,
            "cut": magnitude_cut(a, frac),
        })
    return ladder


def make_row(dataset, transition, pairs, kind, delta_gen, interval=None):
    """One output row for a matched pair of measurements.

    ``interval`` is the ``(early, late)`` timepoint pair for a transition row and ``None`` for
    a fit-variant row comparing two estimates from the same timepoint.
    """
    a, a_err, b, b_err = (np.asarray(v, float) for v in pairs)
    r_w, n_w = inverse_variance_pearson(a, a_err, b, b_err)
    row = {
        "dataset": dataset,
        "transition": transition,
        "kind": kind,
        "delta_gen": delta_gen,
        "n_fixed_mut": N_FIXED_MUT[interval] if interval else 0,
        "r_100_w": r_w,
        "n_100_w": n_w,
    }
    steps = early_exclusion_ladder(a, b)
    for step in steps:
        row[f"r_{step['pct']}"] = step["r"]
        row[f"n_{step['pct']}"] = step["n"]
        row[f"cut_{step['pct']}"] = step["cut"]
    return row


# ══════════════════════════════════════════════════════════════════════════════
# Couce et al. -- three timepoints of the Ara+2 lineage, matched on ``alle``
# ══════════════════════════════════════════════════════════════════════════════
def timepoint_pair(early, late, fit=1):
    """Matched ``(a, a_err, b, b_err)`` for two timepoints, on the segments assayed in both."""
    a_eff = cmn_exper.load_couce_segment_series(early, fit=fit)
    a_err = cmn_exper.load_couce_segment_errors(early, fit=fit)
    b_eff = cmn_exper.load_couce_segment_series(late, fit=fit)
    b_err = cmn_exper.load_couce_segment_errors(late, fit=fit)
    idx = a_eff.index.intersection(b_eff.index)
    return (a_eff[idx].to_numpy(float), a_err[idx].to_numpy(float),
            b_eff[idx].to_numpy(float), b_err[idx].to_numpy(float))


def fit_variant_pair(timepoint):
    """The two published fits of one timepoint, ``fitted1`` against ``fitted2``.

    Same segments and same index for both -- they are columns of one cleaned frame.  This is
    NOT an independent replicate pair; see the FIT-VARIANT ROWS block in the docstring for the
    diagnostic that shows their errors are shared, and for how far to trust the number.
    """
    a_eff = cmn_exper.load_couce_segment_series(timepoint, fit=1)
    a_err = cmn_exper.load_couce_segment_errors(timepoint, fit=1)
    b_eff = cmn_exper.load_couce_segment_series(timepoint, fit=2)
    b_err = cmn_exper.load_couce_segment_errors(timepoint, fit=2)
    return (a_eff.to_numpy(float), a_err.to_numpy(float),
            b_eff.to_numpy(float), b_err.to_numpy(float))


def shared_error_ratio(timepoint):
    """``sd(fitted1 - fitted2) / median sqrt(sterr1^2 + sterr2^2)`` for one timepoint.

    1 if the two fits were independent measurements of the same truth.  Well below 1 means
    their errors are shared, which is what disqualifies the fit-variant rows as controls.
    """
    a, a_err, b, b_err = fit_variant_pair(timepoint)
    expected = np.sqrt(a_err ** 2 + b_err ** 2)
    return float(np.std(a - b) / np.median(expected))


def build_rows():
    """A fit-variant row per timepoint, then the three transitions in increasing span."""
    rows = [make_row(f"Couce {tp}", f"{tp} fit1 -> fit2", fit_variant_pair(tp),
                     kind="fit variant", delta_gen=0)
            for tp in COUCE_TIMEPOINTS]
    for early, late in COUCE_TRANSITIONS:
        rows.append(make_row(f"Couce {early}->{late}", f"{early} -> {late}",
                             timepoint_pair(early, late), kind="evolved",
                             delta_gen=GENERATIONS[late] - GENERATIONS[early],
                             interval=(early, late)))
    return rows


def _number(value):
    """Format a float for the CSV, leaving missing values blank."""
    return "" if value is None or not np.isfinite(value) else f"{value:.4g}"


def write_table(rows, out_csv):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for row in rows:
            record = [row["dataset"], row["transition"], row["kind"], row["delta_gen"],
                      row["n_fixed_mut"],
                      row["n_100"], _number(row["r_100"]), _number(row["r_100_w"]),
                      row["n_98"], _number(row["cut_98"]), _number(row["r_98"])]
            writer.writerow(record)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT_CSV)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rows = build_rows()
    write_table(rows, args.out)

    print("Bulk excludes the largest 2% of |early effect|.")
    print("rows: 3 fit-variant rows (fitted1 vs fitted2 of one timepoint -- an UPPER BOUND on the")
    print("      assay ceiling, not a replicate control), then the 3 transitions")

    def cell(value, width=8):
        return f"{value:>{width}.3f}" if np.isfinite(value) else f"{'-':>{width}}"

    header = (f"{'dataset':<16}{'transition':<18}{'kind':<13}{'dgen':>7}{'nfix':>6}"
              f"{'n_100':>7}{'r_100':>8}{'r_100_w':>9}"
              f"{'n_98':>7}{'cut_98':>8}{'r_98':>8}")
    print(header)
    print("-" * len(header))
    for row in rows:
        line = (f"{row['dataset']:<16}{row['transition']:<18}{row['kind']:<13}"
                f"{row['delta_gen']:>7}{row['n_fixed_mut']:>6}"
                f"{row['n_100']:>7}{cell(row['r_100'])}{cell(row['r_100_w'], 9)}"
                f"{row['n_98']:>7}{cell(row['cut_98'])}{cell(row['r_98'])}")
        print(line)

    short = [r for r in rows if r["n_100_w"] < r["n_100"]]
    if short:
        print("\nr_100_w dropped pairs with a missing/non-positive sterr:")
        for r in short:
            print(f"  {r['transition']}: {r['n_100'] - r['n_100_w']} of {r['n_100']}")

    # The diagnostic that decides how the fit-variant rows may be read.  1.0 is what an
    # independent replicate pair scores; the Limdi green/red channels give 1.5-1.8.
    print("\nfit-variant independence check, sd(fitted1 - fitted2) / median sqrt(sterr1^2+sterr2^2):")
    for tp in COUCE_TIMEPOINTS:
        print(f"  {tp:>4}: {shared_error_ratio(tp):.3f}")
    print("  (1.0 = independent.  All well below, so the two fits share their read counts and")
    print("   their r overstates the reproducibility of a Couce timepoint.)")

    # Does the autocorrelation decay with the span?  Three points is not a fit, but the ordering
    # is the check that matters for both the full set and the bulk.
    evolved = [r for r in rows if r["kind"] == "evolved"]
    print("\ndecay with elapsed generations (3 transitions -- an ordering check, not a fit):")
    for key in ("r_100", "r_100_w", "r_98"):
        values = "  ".join(f"{r['transition']}={r[key]:+.3f}" for r in evolved)
        if scipy_pearsonr is None:
            rr, _ = pearson([r["delta_gen"] for r in evolved], [r[key] for r in evolved])
        else:
            rr = scipy_pearsonr([r["delta_gen"] for r in evolved],
                                [r[key] for r in evolved]).statistic
        print(f"  {key:<8} {values}   r(delta_gen) = {rr:+.3f}")

    print("\nr_100          = Pearson r over every matched pair")
    print("r_100_w        = the same pairs as r_100 -- NO segments filtered out -- but weighted")
    print("                 by w = 1/(sterr_early^2 + sterr_late^2).  Not disattenuation")
    print("r_98           = unweighted Pearson r for the bulk")
    print("cut_98         = smallest excluded |s| in the first measurement")
    print("kind           = 'fit variant' (two fits of one timepoint) or 'evolved' (a transition)")
    print("delta_gen      = elapsed generations")
    print("n_fixed_mut    = mutations fixed during the interval, from ltee_muts (8 / 22 / 30)")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
