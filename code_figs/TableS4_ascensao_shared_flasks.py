#!/usr/bin/env python3
r"""Table S4: S vs L fitness-effect correlations in shared and in separate flasks (Ascensao).

Fitness effects measured in two strains could differ because each strain changes its own medium.
If that caused the scrambling, S and L would correlate as well as replicates do when they share a
flask. This table compares the two cases.

    shared    E_F ("Eco Eq 1"): the S and L libraries grown together in the same flasks, two
              replicate flasks. DM25, 1:100 every 24 h, the same regime as E_SLR.
    separate  the S and L monocultures of E_SLR, E_MNO, E_GHI and E_PQT (see Table S3).

ROWS. The E_F controls compare replicate 1 with replicate 2 of one strain. Every S vs L row uses
the authors' combined two-replicate fits on both sides, as the transitions of Table S3 do. The
replicate controls of the four monoculture experiments are in Table S3.

Gene matching (by ``gene_ID``) and every correlation come from the Table S3 script, so the two
tables are computed identically. The bulk drops the largest floor(0.02 n) absolute effects of the
first-listed strain or replicate, which for S vs L is S.

    data/TableS4_ascensao_shared_flasks.csv
    columns: experiment, media, description, flasks, comparison,
             n_100, r_100, r_100_w, n_98, cut_98, r_98
    (``r_100_w`` is the inverse-variance weighted correlation described in Table S3)

Run:
    python code_figs/TableS4_ascensao_shared_flasks.py
"""
import argparse
import csv
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
for path in (REPO_DIR, SCRIPT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)
from cmn.cmn_exper import (  # noqa: E402
    ASENCAO_MONO, ASENCAO_SHARED, DATA_DIR, asencao_mono_series,
)
from TableS3_ascensao_autocorr import make_row, matched  # noqa: E402

OUT_CSV = os.path.join(DATA_DIR, "TableS4_ascensao_shared_flasks.csv")
COLUMNS = ["experiment", "media", "description", "flasks", "comparison",
           "n_100", "r_100", "r_100_w", "n_98", "cut_98", "r_98"]

SHARED_PAIR = ("FS", "FL")
# The (S, L) letters of each monoculture experiment, in the order of the SI table.
SEPARATE_PAIRS = (("S", "L"), ("M", "N"), ("G", "H"), ("P", "Q"))


def compare(strains, letter_a, letter_b, comparison, kind, flasks, rep_a=None, rep_b=None):
    """One output row; ``strains`` is the cmn_exper dictionary that describes the letters."""
    folder, _, media, description, _ = strains[letter_a]
    pairs = matched(asencao_mono_series(letter_a, rep=rep_a, errors=True),
                    asencao_mono_series(letter_b, rep=rep_b, errors=True))
    row = make_row(folder, media, description, comparison, kind, pairs)
    row["flasks"] = flasks
    return row


def build_rows():
    """The shared-flask experiment with its controls, then S vs L in separate flasks."""
    rows = [compare(ASENCAO_SHARED, letter, letter, f"{ASENCAO_SHARED[letter][1]} rep1 vs rep2",
                    "control", "shared", rep_a=1, rep_b=2)
            for letter in SHARED_PAIR]
    rows.append(compare(ASENCAO_SHARED, *SHARED_PAIR, "S vs L", "evolved", "shared"))
    rows.extend(compare(ASENCAO_MONO, s, l, "S vs L", "evolved", "separate")
                for s, l in SEPARATE_PAIRS)
    return rows


def write_table(rows, out_csv):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([f"{row[c]:.4g}" if isinstance(row[c], float) else row[c]
                             for c in COLUMNS])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=OUT_CSV)
    args = parser.parse_args(argv)
    rows = build_rows()
    write_table(rows, args.out)

    print(f"{'exp':<6}{'flasks':<10}{'comparison':<16}{'n_100':>7}{'n_98':>7}"
          f"{'r_100':>8}{'r_98':>8}")
    for row in rows:
        print(f"{row['experiment']:<6}{row['flasks']:<10}{row['comparison']:<16}"
              f"{row['n_100']:>7}{row['n_98']:>7}{row['r_100']:>8.3f}{row['r_98']:>8.3f}")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
