#!/usr/bin/env python3
r"""Table S1: DFE autocorrelation across the Limdi LTEE TnSeq panel.

For every transition ``early -> late`` we ask how well a mutation's fitness effect measured
in the EARLIER background predicts its effect in the LATER one, over the mutations assayed in
both. The DFE autocorrelation is the Pearson ``r`` of those matched experimental measurements.
Effects are log-fitness selection coefficients, so no conversion is needed.

Rows, all from the Limdi LTEE TnSeq panel (data/data_limdi).  Per-GENE effects, averaged over
the TA sites in the gene and (except in the replicate rows) over both technical replicates.
Genes are matched on the metadata row index of the .npy fitness matrices.

  12 EVOLVED transitions -- each 50K clone against its own founder: REL606 -> Ara-N and
      REL607 -> Ara+N, twelve independent 0 -> 50K comparisons.

  TECHNICAL CONTROLS, ONE PER LIBRARY -- 14 rows, "<pop> green -> red".  The two barcode channels of a
      single library, unaveraged: same strain, same mutagenesis, same assay, correlated against
      each other.  Nothing separates the two numbers but measurement noise, so each is the
      reproducibility of that one measurement and the hardest ceiling there is.  Both ancestors
      have one (these are the rows the poster figure showed as its control panel,
      ``code_tmp/poster_fig1.py`` panel C, since removed; it is in git history) and so does
      every 50K clone, printed directly above its own transition.

      The console compares each evolved bulk correlation with the green/red controls
      for its own clone and founder. These controls measure reproducibility within a library.

  All 14 control rows carry ``n_fixed_mut = 0`` because a green -> red pair is one library
  against itself, so on the scrambling axis they are the origin.  REL606 -> REL607 is deliberately
  not included as a control because the araA marker may itself affect fitness.

    A NOTE ON MATCHING (this is what the previous version of this table got wrong).  The
    Limdi pairs used to be matched on the ``Genes`` column of ``dfe_data_pandas.csv``.  That
    column is mislabelled upstream by a pandas index-alignment slip -- see the block comment
    in ``cmn/cmn_exper.py`` -- so matching on it pairs genes by row *position*, which are the
    same real gene for only ~0.3-6.5% of rows.  It reported r ~ 0.008-0.18 for the Limdi
    transitions, i.e. essentially uncorrelated noise, which also contradicted the source
    paper's central finding that the landscape is largely conserved.  Matching on the row
    index of the .npy matrices is exact and gives r ~ 0.85-0.9.

ALL AND BULK. Figures S10 and S11 report Pearson r over all matched pairs (r_100) and
over the bulk (r_89). The bulk excludes the largest floor(p* × n) absolute effects
in the first measurement, using the ancestor for transitions and green for controls.
The pooled p* from Table S5 is 11.25%, so 88.75% retained rounds to 89 in the column names.
The same fraction applies to all rows. The smallest excluded |s| (cut_89) varies by row.
Stable sorting preserves the input order for ties. The second measurement has no role
in the ranking.

EXCLUDED POPULATIONS (``excluded``).  Limdi et al. themselves drop Ara-2 and Ara+4 -- "we
excluded two populations derived from evolved clones from further analyses because their
fitness measurements were unreliable for technical reasons, and therefore not comparable to
the ancestor" -- on grounds stated before any cross-background comparison, so this is their
criterion and not a post-hoc convenience.  Both rows are KEPT here and merely flagged, so the
reader can see what is being set aside.  Both claims were verified directly against the two
technical replicates. See ``LIMDI_EXCLUDED`` for the details.

FIXED BACKGROUND MUTATIONS (``n_fixed_mut``).  Mutations fixed DURING that transition: the full
0 -> 50K complement for an evolved row, and 0 for every technical control.

MEASUREMENT NOISE. Both unweighted correlations report the observed effects directly.
Each green/red control measures the reproducibility of its own library. Compare each evolved
row with the control for that clone to assess the contribution of measurement noise.

THE WEIGHTED COLUMN, ``r_100_w``. Each matched pair with valid published errors receives
weight w = 1/(sigma_early^2 + sigma_late^2) from ``errors_genes_inv.npy``. Weighting reduces
the influence of imprecise measurements without correcting r for attenuation. Tables S2
and S3 use the same weighting rule.

What it does here is the same in direction and sharper in the two places that matter.  The
green/red controls barely move (0.939-0.981 raw against 0.953-0.982 weighted) because for those
rows noise is the ONLY thing in play and it is already small, while every evolved row falls
(Ara-1 0.869 -> 0.780, Ara+6 0.820 -> 0.659), because weighting demotes the badly-measured
deleterious genes whose leverage was holding r_100 up.  The two flagged libraries are where it
speaks loudest.  Ara-2's technical control goes 0.879 -> 0.982, the best in the panel, while its
transition goes 0.532 -> 0.179: with the noisy genes demoted, that library reproduces essentially
perfectly and still fails to predict itself across 50K generations, which is systematic bias
stated about as plainly as the data can state it.  Ara+4, excluded for poor technical replicates,
likewise recovers to 0.958.

Read ``r_100_w`` against the controls in this table only, since the weights vary by row.

    data/TableS1_limdi_autocorr.csv
    columns: dataset, transition, kind, n_fixed_mut, n_100, r_100, r_100_w,
             n_89, cut_89, r_89, excluded

TAIL DECORRELATION.  The complementary question -- does the conserved tail *also* scramble? --
was a separate table (code_tmp/Table_tail_autocorr.py, since removed; it is in git history, and
its last output is still committed as data/Table_tail_autocorr.csv), because it must be
conditioned differently:
on the ANCESTOR tail only (genes with ancestral s < -0.3), with the evolved effect left free.
Conditioning on both sides would discard the initially-essential knockouts that became
dispensable after evolution, which are precisely the tail's strongest decorrelation.  Done that
way, ~4.5% of essential knockouts revert to near-neutral.  So the tail is *mostly* conserved but not perfectly -- even large knockout costs shift
over 50K generations -- while the near-neutral bulk is where the bulk of the scrambling lives.

Run:
    python code_figs/TableS1_limdi_autocorr.py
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
from cmn.cmn_exper import (  # noqa: E402
    DATA_DIR, LIMDI_ANCESTORS, LIMDI_EVOLVED, LIMDI_PANEL,
)

OUT_CSV = os.path.join(DATA_DIR, "TableS1_limdi_autocorr.csv")
# Panel D of fig4 and the Limdi panels of fig2 cut at p*, the pooled half-max edge.  The CSV is
# made by figS7_separating_bulk.py --write-table.
HALF_MAX_TABLE = os.path.join(DATA_DIR, "TableS5_limdi_half_max.csv")


def limdi_half_max_cut():
    """The pooled half-max edge p* from Table S5, as a fraction.

    Duplicated from fig4_autocorrelation.py rather than imported: figure and table scripts in
    this repo do not import one another.
    """
    with open(HALF_MAX_TABLE, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["lineage"] == "pooled":
                return float(row["p_star"]) / 100
    raise SystemExit(f"{HALF_MAX_TABLE} has no pooled row")


# Same partition as Figures S10 and S11. The rounded percentage is only a column label.
TAIL_EXCLUSIONS = (0.0, limdi_half_max_cut())


def retained_pct(fraction):
    """Return the rounded percentage of pairs retained for the column label."""
    return int(round(100 * (1.0 - fraction)))


BULK_PCT = retained_pct(TAIL_EXCLUSIONS[1])
BULK_R = f"r_{BULK_PCT}"

COLUMNS = ["dataset", "transition", "kind", "n_fixed_mut", "n_100", "r_100", "r_100_w",
           f"n_{BULK_PCT}", f"cut_{BULK_PCT}", BULK_R, "excluded"]


def kept_indices(values, fraction):
    """Indices surviving a ``fraction`` cut of the largest-|value| entries.

    Stable sorting breaks ties at the threshold by original order.
    """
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

# Mutations fixed during each transition, keyed by the (unique) transition label: the full
# 0 -> 50K complement of each population.  Every control row sits at 0, the origin of the
# scrambling axis -- the araA marker separating REL606 from REL607 is a single neutral point
# mutation, and a green -> red row is one library against itself.
N_FIXED_MUT = {
    "REL606 -> Ara-1": 1100, "REL606 -> Ara-2": 1000, "REL606 -> Ara-3": 800,
    "REL606 -> Ara-4": 1300, "REL606 -> Ara-5": 90,   "REL606 -> Ara-6": 90,
    "REL607 -> Ara+1": 125,  "REL607 -> Ara+2": 70,   "REL607 -> Ara+3": 1800,
    "REL607 -> Ara+4": 70,   "REL607 -> Ara+5": 80,   "REL607 -> Ara+6": 2600,
}
# One green -> red technical control per library -- the two ancestors AND all twelve 50K clones.
# Zero evolution separates the two channels of a single measurement, whichever library it is.
N_FIXED_MUT.update({f"{pop} green -> red": 0 for pop in LIMDI_PANEL})

# Populations Limdi et al. themselves exclude, on measurement-quality grounds stated before any
# cross-background comparison -- so dropping them here is their criterion, not ours.  Flagged
# rather than deleted: the rows stay in the CSV, and ``excluded`` marks them.  Both claims were
# checked directly against the two technical replicates in fitness_corrected_genes.npy.
LIMDI_EXCLUDED = {
    # "the within-gene measurement variability for fitness was extremely high, and the
    # correlation between technical replicates was poor".  Verified: replicate-replicate
    # r = 0.69 against 0.83-0.96 for every other population, median |green - red| = 0.017
    # against 0.005-0.009, median published error 0.019 against 0.005-0.009.
    "Ara+4": "poor technical replicates",
    # "a few insertion mutations increased rapidly, outcompeting other mutations ... which made
    # the measurements unreliable and systematically biased".  Verified: one gene reaches
    # s = 0.44 when no other population exceeds 0.125, and 76 genes exceed s = 0.05 against
    # 0-15 elsewhere.  Its replicate agreement is normal (0.88) precisely because both
    # replicates track the same sweep, so replicate concordance cannot see the problem.
    "Ara-2": "sweeping mutants bias assay",
}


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
    """Pearson r with every gene weighted by w = 1/(sigma_early^2 + sigma_late^2).

    Same pairs as ``r_100`` -- nothing is filtered, by effect size or by error -- only counted
    differently.  ``sigma`` is the panel's published per-gene measurement error
    (``errors_genes_inv.npy``).  A pair is dropped only where a sigma is missing or non-positive,
    which is one gene in REL607 and nowhere else in the 14 libraries; the count used is returned
    so the caller can flag any shortfall.  Duplicated from TableS3_ascensao_autocorr.py rather
    than imported: table scripts in this repo do not import one another.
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


def ancestor_exclusion_ladder(a, b):
    """Return counts, thresholds and Pearson r for all pairs and the Figure S10/S11 bulk.

    Rank finite pairs by |a|, using the founder or green channel as the first measurement.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    ladder = []
    for frac in TAIL_EXCLUSIONS:
        kept = kept_indices(a, frac)
        r, n = pearson(a[kept], b[kept])
        ladder.append({
            "frac": frac,
            "pct": retained_pct(frac),
            "n": n,
            "r": r,
            "cut": magnitude_cut(a, frac),
        })
    return ladder


def make_row(dataset, transition, pairs, population, kind):
    """One output row for a matched pair of backgrounds.

    ``population`` is the library the row is ABOUT -- the late background of a transition, or the
    single library of a green -> red control.  It is passed explicitly rather than parsed back out
    of ``transition`` so that a control row carries the same quality flag as its evolved row: for
    "Ara+4 green -> red" the old string-splitting would have looked up "red" and found nothing,
    silently un-flagging the one row that is the direct evidence for the exclusion.

    Both unweighted correlations use measured effects, with one bulk cut as in Figures S10–S11.
    """
    a, a_err, b, b_err = (np.asarray(v, float) for v in pairs)
    r_w, n_w = inverse_variance_pearson(a, a_err, b, b_err)
    row = {
        "dataset": dataset,
        "transition": transition,
        "kind": kind,
        "n_fixed_mut": N_FIXED_MUT[transition],
        "excluded": LIMDI_EXCLUDED.get(population, ""),
        "r_100_w": r_w,
        "n_100_w": n_w,
    }
    steps = ancestor_exclusion_ladder(a, b)
    for step in steps:
        row[f"r_{step['pct']}"] = step["r"]
        row[f"n_{step['pct']}"] = step["n"]
        row[f"cut_{step['pct']}"] = step["cut"]
    return row


# ══════════════════════════════════════════════════════════════════════════════
# Limdi et al. -- each 50K clone against its own founder, matched on gene row index
# ══════════════════════════════════════════════════════════════════════════════
def limdi_pair(early, late):
    """Matched ``(a, a_err, b, b_err)`` for two Limdi populations, on the genes measured in both."""
    a_eff, a_err = cmn_exper.limdi_gene_series(early, errors=True)
    b_eff, b_err = cmn_exper.limdi_gene_series(late, errors=True)
    idx = a_eff.index.intersection(b_eff.index)
    return (a_eff[idx].to_numpy(), a_err[idx].to_numpy(),
            b_eff[idx].to_numpy(), b_err[idx].to_numpy())


def replicate_pair(pop):
    """The Green and Red channels of one library, unaveraged -- the technical control.

    The panel publishes ONE sigma per (gene, library): the inverse-variance weighted SEM over the
    per-TA-site estimates of BOTH channels.  There is no per-channel sigma to be had, so the same
    array is handed to both sides, which is the statement that the two channels are equally
    precise.  That is the only assumption available and it costs nothing here: if each channel has
    variance 2*sigma^2, then 1/(sigma_green^2 + sigma_red^2) = 1/(4*sigma^2), proportional to
    1/sigma^2 -- and a weighted Pearson is invariant to an overall scaling of the weights, so the
    weighting is exactly what it would be with the true per-channel errors.
    """
    green, red = cmn_exper.limdi_channel_series(pop)
    _, sigma = cmn_exper.limdi_gene_series(pop, errors=True)
    # ``sigma`` is the standard error of the Green/Red average.  With equally precise channels,
    # an individual channel has standard error ``sqrt(2) * sigma``.
    channel_sigma = np.sqrt(2.0) * sigma[green.index].to_numpy()
    return green.to_numpy(), channel_sigma, red.to_numpy(), channel_sigma


def replicate_row(pop):
    """The green -> red technical control row for one library."""
    return make_row("Limdi rep", f"{pop} green -> red", replicate_pair(pop),
                    population=pop, kind="control")


def build_rows():
    """The panel-level controls, then each evolved population preceded by its OWN control.

    The order is deliberate.  First the two ancestors' green -> red rows.  Then, for each 50K
    population, its own green -> red control at
    50K immediately before its transition, so the evolved r is read against the reproducibility of
    that very measurement rather than against a panel average.  That adjacency is the point: the
    twelve 50K clones do NOT measure equally well, and a single shared ceiling hides it.

    As in Figure S11, green defines the bulk for each technical control.
    """
    rows = [replicate_row(pop) for pop in LIMDI_ANCESTORS]
    for anc in LIMDI_ANCESTORS:
        for evo in LIMDI_EVOLVED[anc]:
            rows.append(replicate_row(evo))
            rows.append(make_row(f"Limdi {evo}", f"{anc} -> {evo}", limdi_pair(anc, evo),
                                 population=evo, kind="evolved"))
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
            record = [row["dataset"], row["transition"], row["kind"], row["n_fixed_mut"],
                      row["n_100"], _number(row["r_100"]), _number(row["r_100_w"]),
                      row[f"n_{BULK_PCT}"], _number(row[f"cut_{BULK_PCT}"]),
                      _number(row[BULK_R]), row["excluded"]]
            writer.writerow(record)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT_CSV)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rows = build_rows()
    write_table(rows, args.out)

    pct = BULK_PCT
    print(f"Bulk excludes the largest {100 * TAIL_EXCLUSIONS[1]:g}% of |founder or green effect|.")
    print("rows: 14 green/red technical controls (one per library)")
    print("      + 12 evolved, each printed directly under its own 50K green/red control")

    def cell(value, width=8):
        return f"{value:>{width}.3f}" if np.isfinite(value) else f"{'-':>{width}}"

    header = (f"{'dataset':<15}{'transition':<20}{'kind':<9}{'n_fix':>6}"
              f"{'n_100':>7}{'r_100':>8}{'r_100_w':>9}"
              f"{f'n_{pct}':>7}{f'cut_{pct}':>8}{BULK_R:>8}")
    print(header)
    print("-" * len(header))
    for row in rows:
        line = (f"{row['dataset']:<15}{row['transition']:<20}{row['kind']:<9}"
                f"{row['n_fixed_mut']:>6}"
                f"{row['n_100']:>7}{cell(row['r_100'])}{cell(row['r_100_w'], 9)}")
        line += f"{row[f'n_{pct}']:>7}{cell(row[f'cut_{pct}'])}{cell(row[BULK_R])}"
        print(line + f"   {row['excluded']}")

    short = [r for r in rows if r["n_100_w"] < r["n_100"]]
    if short:
        print("\nr_100_w dropped pairs with a missing/non-positive published sigma:")
        for r in short:
            print(f"  {r['transition']}: {r['n_100'] - r['n_100_w']} of {r['n_100']}")

    # Compare full and bulk correlations with the number of fixed mutations.
    evolved = [r for r in rows if r["n_fixed_mut"] > 0]
    print()
    for key in ("r_100", "r_100_w", BULK_R):
        for tag, sub in (("all 12", evolved),
                         ("10 retained", [r for r in evolved if not r["excluded"]])):
            x = np.log10([r["n_fixed_mut"] for r in sub])
            if scipy_pearsonr is None:
                rr, _ = pearson(x, [r[key] for r in sub])
                pp = np.nan
            else:
                rr, pp = scipy_pearsonr(x, [r[key] for r in sub])
            print(f"decay of {key:<8} with log10(n_fixed_mut), {tag:<12} "
                  f"r = {rr:+.3f}  p = {pp:.3f}")

    # Compare each evolved bulk correlation with both technical controls.
    print(f"\nEvolved {BULK_R} against the clone and founder controls:")
    hdr = f"  {'population':<10}{'own':>9}{'founder':>9}{'evolved':>9}{'r/own':>8}   excluded"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    own = {r["transition"].split(" ")[0]: r for r in rows if r["kind"] == "control"}
    for row in rows:
        if row["kind"] != "evolved":
            continue
        pop = row["transition"].split(" -> ")[1]
        anc = row["transition"].split(" -> ")[0]
        ratio = row[BULK_R] / own[pop][BULK_R] if own[pop][BULK_R] > 0 else np.nan
        print(f"  {pop:<10}{own[pop][BULK_R]:>9.3f}{own[anc][BULK_R]:>9.3f}"
              f"{row[BULK_R]:>9.3f}{ratio:>8.3f}   {row['excluded']}")

    print("\nr_100          = Pearson r over every matched pair (the large-effect tail included)")
    print("r_100_w        = the same pairs as r_100 -- NO genes filtered out -- but weighted by")
    print("                 w = 1/(sigma_early^2 + sigma_late^2) from the published per-gene")
    print("                 errors.  Not disattenuation: it demotes badly measured genes")
    print("                 rather than dividing the noise out.  Controls hold, evolved rows")
    print("                 fall; Ara-2 goes 0.879 -> 0.982 control against 0.532 -> 0.179")
    print(f"{BULK_R}           = unweighted Pearson r for the bulk")
    print(f"cut_{pct}         = smallest excluded |s| in the founder or green channel")
    print("kind           = control (one library against itself) or evolved")
    print("own            = the 50K clone's green/red bulk correlation")
    print("excluded       = non-empty for the two populations Limdi et al. drop as unreliable")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
