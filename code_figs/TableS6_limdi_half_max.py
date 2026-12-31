#!/usr/bin/env python3
r"""Table S6: the tail/bulk edge p* of each Limdi lineage, by the half-max rule.

r(p) is the Pearson r of the matched (ancestor, 50K) pairs after the largest fraction p of
|s_anc| is removed -- the exclusion of ``cmn_scatter`` and TableS1, ranked on the ancestor side
only.  Removing the tail makes r fall steeply and removing bulk makes it fall slowly, so the
slope -dr/dp peaks inside the tail, and the edge is where it has dropped to half that peak:

    s(p) = -[r(p + 1%) - r(p - 1%)] / 2%
    p*   = first p after argmax s with s(p) < max(s) / 2

The 95% CI resamples genes within the lineage.  The ``pooled`` row is the edge of the mean r(p)
over the ten retained lineages; Figure 2 (D and E) is cut there.  Ara-2 and Ara+4 are flagged
and left out of the pool, as in TableS1.

Run from anywhere:  python code_figs/TableS6_limdi_half_max.py
Output:             data/TableS6_limdi_half_max.csv
"""
import csv
import os
import sys

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from cmn import cmn_exper  # noqa: E402
from cmn.cmn_exper import DATA_DIR, LIMDI_EVOLVED  # noqa: E402

OUT_CSV = os.path.join(DATA_DIR, "TableS6_limdi_half_max.csv")
COLUMNS = ["lineage", "n_genes", "p_star", "p_star_lo", "p_star_hi", "excluded"]

# ─────────────────────────────────── Parameters ──────────────────────────────────
EXCLUDED = ("Ara-2", "Ara+4")       # dropped by Limdi et al.; see TableS1_limdi_autocorr.py
P_MAX = 0.30                        # r(p) is computed out to 30% removed
DP = 0.0005                         # grid step, 0.05%
GRID = np.arange(0.0, P_MAX + 1e-9, DP)
H = 20                              # smoothing half-width in grid steps: +-1%
N_BOOT = 1000
SEED = 20260924


def r_curve(x, y):
    """r(p) on GRID, from the exact r after removing each k largest-|x| pairs (prefix sums)."""
    order = np.argsort(np.abs(x), kind="stable")
    xs, ys = x[order] - x.mean(), y[order] - y.mean()
    m = np.arange(1, x.size + 1, dtype=float)
    sx, sy = np.cumsum(xs), np.cumsum(ys)
    cxx = np.cumsum(xs * xs) - sx * sx / m
    cyy = np.cumsum(ys * ys) - sy * sy / m
    cxy = np.cumsum(xs * ys) - sx * sy / m
    k = np.arange(int(np.floor(P_MAX * x.size)) + 1)
    kept = x.size - k - 1
    return np.interp(GRID, k / x.size, cxy[kept] / np.sqrt(cxx[kept] * cyy[kept]))


def half_max_edge(r):
    """p* in percent for a gridded r(p)."""
    i = np.arange(H, GRID.size - H)
    slope = -(r[i + H] - r[i - H]) / (2 * H * DP)
    k = int(np.argmax(slope))
    j = k + int(np.argmax(slope[k:] < 0.5 * slope[k]))
    return round(100 * GRID[i[j]], 2)


def build_rows():
    rng = np.random.default_rng(SEED)
    rows, curves, boots = [], {}, {}
    for ancestor, evolved in LIMDI_EVOLVED.items():
        anc = cmn_exper.limdi_gene_series(ancestor)
        for pop in evolved:
            evo = cmn_exper.limdi_gene_series(pop)
            shared = anc.index.intersection(evo.index)
            x, y = anc.loc[shared].to_numpy(float), evo.loc[shared].to_numpy(float)
            curves[pop] = r_curve(x, y)
            boots[pop] = np.array([r_curve(x[idx], y[idx])
                                   for idx in rng.integers(0, x.size, (N_BOOT, x.size))])
            rows.append({"lineage": pop, "n_genes": x.size,
                         "excluded": "yes" if pop in EXCLUDED else ""})

    retained = [pop for pop in curves if pop not in EXCLUDED]
    rows.append({"lineage": "pooled", "n_genes": "", "excluded": ""})
    curves["pooled"] = np.mean([curves[p] for p in retained], axis=0)
    boots["pooled"] = np.mean([boots[p] for p in retained], axis=0)

    for row in rows:
        row["p_star"] = half_max_edge(curves[row["lineage"]])
        row["p_star_lo"], row["p_star_hi"] = np.round(np.percentile(
            [half_max_edge(b) for b in boots[row["lineage"]]], [2.5, 97.5]), 2)
    return rows


def main():
    rows = build_rows()
    with open(OUT_CSV, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'lineage':<8}{'n':>6}{'p* (%)':>8}{'95% CI':>15}")
    for row in rows:
        print(f"{row['lineage']:<8}{row['n_genes']:>6}{row['p_star']:>8.1f}"
              f"   [{row['p_star_lo']:4.1f}, {row['p_star_hi']:4.1f}]"
              f"{'  excluded' if row['excluded'] else ''}")
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
