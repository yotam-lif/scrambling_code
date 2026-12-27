#!/usr/bin/env python3
r"""Cache the Ascensao MONOCULTURE fitness tables -- combined AND per-replicate -- from the
authors' data release, for the per-experiment replicate control Table S3 needs.

The local ``{GHI,MNO,PQT,SLR}/{R,L,S}.npy`` arrays are the authors' COMBINED per-experiment fits
and carry no replicate structure, so there is no way to ask "how well does this assay reproduce
itself" from them.  The release publishes, for every strain,

    E_<folder>/data/fitness/<letter>1_fitness.csv   replicate 1, fit on its own
    E_<folder>/data/fitness/<letter>2_fitness.csv   replicate 2, fit on its own
    E_<folder>/data/fitness/<letter>_fitness.csv    the combined fit  ( == our local .npy )

``fitness_pipeline/s_inference.py`` fits each biological replicate separately; ``s_inference_combo.py``
re-fits jointly over both replicates' barcode counts (so the combined value is a re-fit, not a mean
of the two).  Replicate 1 vs replicate 2 of ONE strain in ONE experiment is therefore a pure
technical control -- same genotype, same library, same condition, nothing between the two numbers
but assay noise -- which is what Table S3 uses as its per-experiment ceiling.

WHICH EXPERIMENTS.  Every MONOCULTURE experiment in ``BarSeq_meta.csv``, i.e. one barcoded library
growing alone.  That is the four three-strain environments plus the standalone REL606 repeat:

    E_SLR  S / L / R   DM25,           1:100 every 24 h    ("Mono", the LTEE regime)
    E_MNO  M / N / O   DM27.8,         1:10  every 24 h    ("1:10 dil", long stationary phase)
    E_PQT  P / Q / T   DM25,           1:100 every 4.5-8 h ("Glu exp", no stationary phase)
    E_GHI  G / H / I   DM2000-acetate, variable every 24 h  ("Ac exp",  no stationary phase)
    E_U    U           DM25,           1:100 every 24 h    ("Mono 2", 8 days, 4 replicates)

All five are serial dilutions; they differ only in the dilution factor and the transfer interval,
and hence in whether the carbon is exhausted inside a cycle.  See the regime block in
``cmn/cmn_exper.py`` above ``ASENCAO_MONO`` for the details and the source in the paper's Methods.

The co-culture experiments (C, D, F, V, W, X, Y -- one library against a wild-type majority or at
ecological equilibrium) are deliberately NOT cached: their selection coefficients are measured
against a different, changing background, so they are not comparable to the monoculture DFEs.

GENE IDENTITY (this is the part that must not go wrong).  Rows are keyed on ``gene_ID``
(``ECB_#####``), not on ``gene_symbol`` and never on row position.  Verified across the whole
release before anything is written: ``gene_ID`` is unique and non-null in every file, the
``gene_ID -> gene_symbol`` map is identical in every file (0 conflicts), and every row is
``type == 'cds'``.  Gene sets genuinely DIFFER between strains -- E_SLR has 3021 genes for R, 3029
for S but only 2361 for L -- so any comparison must intersect explicitly; caching the identifier
alongside the value is what makes that possible downstream.

The files are Git-LFS objects; they are fetched here through the LFS batch API, so no git-lfs
client is needed.  Output (one tidy CSV per strain-replicate, ``gene_ID, gene_symbol, s, s_std``):

    data/data_ascensao/<letter>.csv    combined fit
    data/data_ascensao/<letter>1.csv   replicate 1
    data/data_ascensao/<letter>2.csv   replicate 2      (U also has 3 and 4)

Strain letters are unique across the whole release, so the flat layout is unambiguous.

VERIFICATION.  Each cached COMBINED table is checked against the effect array already in this
directory (matched by gene_symbol, which build_stds_from_repo.py established as the local key):
the values must agree to 1e-9 or the script aborts.  E_U has no local array -- it is new here --
so it is checked only for internal consistency.

Run (needs network):
    python data/data_ascensao_2/build_monoculture_from_repo.py
"""
import json
import os
import sys
import urllib.request
from io import StringIO

import numpy as np
import pandas as pd

REPO = "joaoascensao/S-L-REL606-BarSeq"
RAW = f"https://raw.githubusercontent.com/{REPO}/master"
BATCH = f"https://github.com/{REPO}.git/info/lfs/objects/batch"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "data_ascensao")

# letter -> (release folder, n_replicates, local array dir or None, local strain name or None)
# The local dir/name are only for the value check: our arrays live under GHI/MNO/PQT/SLR and are
# named by ECOTYPE (R/L/S), while the release names them by experiment letter.
MONOCULTURES = {
    "S": ("SLR", 2, "SLR", "S"), "L": ("SLR", 2, "SLR", "L"), "R": ("SLR", 2, "SLR", "R"),
    "G": ("GHI", 2, "GHI", "S"), "H": ("GHI", 2, "GHI", "L"), "I": ("GHI", 2, "GHI", "R"),
    "M": ("MNO", 2, "MNO", "S"), "N": ("MNO", 2, "MNO", "L"), "O": ("MNO", 2, "MNO", "R"),
    "P": ("PQT", 2, "PQT", "S"), "Q": ("PQT", 2, "PQT", "L"), "T": ("PQT", 2, "PQT", "R"),
    "U": ("U", 4, None, None),   # REL606 monoculture repeat; no local array, new to this repo
}


def _get(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read()


def fetch_fitness_csv(folder, name):
    """Return one fitness table, resolving the Git-LFS pointer if the raw blob is one."""
    path = f"E_{folder}/data/fitness/{name}_fitness.csv"
    raw = _get(f"{RAW}/{path}").decode("utf-8", "replace")
    if "git-lfs" in raw[:200]:
        oid = size = None
        for line in raw.splitlines():
            if line.startswith("oid sha256:"):
                oid = line.split(":", 1)[1].strip()
            elif line.startswith("size "):
                size = int(line.split()[1])
        body = json.dumps({"operation": "download", "transfers": ["basic"],
                           "objects": [{"oid": oid, "size": size}]}).encode()
        meta = json.loads(_get(BATCH, data=body, headers={
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json"}))
        raw = _get(meta["objects"][0]["actions"]["download"]["href"]).decode("utf-8", "replace")
    return pd.read_csv(StringIO(raw))


def tidy(df, tag):
    """Reduce a release fitness table to (gene_ID, gene_symbol, s, s_std), checking the key.

    Aborts rather than silently de-duplicating: a repeated or missing ``gene_ID`` would make every
    downstream intersection wrong in a way that is invisible in the output.
    """
    missing = {"gene_ID", "gene_symbol", "s", "s std"} - set(df.columns)
    if missing:
        raise ValueError(f"{tag}: fitness table is missing columns {sorted(missing)}")
    if df["gene_ID"].isna().any():
        raise ValueError(f"{tag}: {int(df['gene_ID'].isna().sum())} null gene_ID")
    if df["gene_ID"].duplicated().any():
        raise ValueError(f"{tag}: {int(df['gene_ID'].duplicated().sum())} duplicated gene_ID")
    kinds = set(df["type"].astype(str))
    if kinds != {"cds"}:
        raise ValueError(f"{tag}: expected only protein-coding rows, found type(s) {sorted(kinds)}")
    out = df[["gene_ID", "gene_symbol", "s", "s std"]].rename(columns={"s std": "s_std"})
    return out.sort_values("gene_ID").reset_index(drop=True)


def check_symbol_map(tables):
    """Every file must agree on gene_ID -> gene_symbol, or the symbol-keyed local arrays are unsafe."""
    seen, conflicts = {}, 0
    for tag, df in tables.items():
        for gid, sym in zip(df["gene_ID"], df["gene_symbol"]):
            if gid in seen and str(seen[gid][1]) != str(sym):
                conflicts += 1
                if conflicts <= 5:
                    print(f"  CONFLICT {gid}: {seen[gid][0]} says {seen[gid][1]!r}, "
                          f"{tag} says {sym!r}")
            else:
                seen.setdefault(gid, (tag, sym))
    return len(seen), conflicts


def check_against_local(letter, combined):
    """Value-check a cached combined table against the effect array already in this directory."""
    _, _, local_dir, local_name = MONOCULTURES[letter]
    if local_dir is None:
        return "no local array (new)"
    gnames = np.array([str(x) for x in np.load(
        os.path.join(HERE, local_dir, "genes.npy"), allow_pickle=True)])
    local = np.load(os.path.join(HERE, local_dir, f"{local_name}.npy")).astype(float)
    s_map = dict(zip(combined["gene_symbol"].astype(str), combined["s"]))
    aligned = np.array([s_map.get(g, np.nan) for g in gnames])
    both = np.isfinite(local) & np.isfinite(aligned)
    if not both.any():
        raise AssertionError(f"{letter}: no overlap with local {local_dir}/{local_name}.npy")
    max_diff = float(np.max(np.abs(local[both] - aligned[both])))
    if max_diff > 1e-9:
        raise AssertionError(
            f"{letter} vs local {local_dir}/{local_name}.npy: max|diff|={max_diff:.2e} -- "
            "the release file and the local array are not the same quantity")
    n_local = int(np.isfinite(local).sum())
    if both.sum() != n_local:
        raise AssertionError(
            f"{letter}: only {int(both.sum())} of {n_local} local genes found in the release table")
    return f"matches {local_dir}/{local_name}.npy on all {n_local} genes (max|diff|=0)"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tables = {}

    for letter, (folder, n_rep, _, _) in MONOCULTURES.items():
        for name in [letter] + [f"{letter}{r}" for r in range(1, n_rep + 1)]:
            df = tidy(fetch_fitness_csv(folder, name), f"E_{folder}/{name}")
            tables[name] = df
            df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)
            print(f"E_{folder:<4} {name:<3} n={len(df):>5} genes  "
                  f"s median={df['s'].median():+.5f}  err median={df['s_std'].median():.5f}  "
                  f"-> data_ascensao/{name}.csv")

    print("\nchecking gene identity across every cached table ...")
    n_genes, conflicts = check_symbol_map(tables)
    if conflicts:
        raise AssertionError(f"{conflicts} gene_ID -> gene_symbol conflicts; the key is unsafe")
    print(f"  {len(tables)} tables, {n_genes} distinct gene_ID, 0 gene_ID -> gene_symbol conflicts")

    print("\nvalue-checking each combined table against the local effect arrays ...")
    for letter in MONOCULTURES:
        print(f"  {letter}: {check_against_local(letter, tables[letter])}")

    print(f"\ndone -- {len(tables)} tables in {os.path.relpath(OUT_DIR, os.path.dirname(HERE))}; "
          "loaded by cmn_exper.asencao_mono_series, used by code_figs/TableS3_ascensao_autocorr.py")


if __name__ == "__main__":
    sys.exit(main())
