#!/usr/bin/env python3
r"""Build the per-gene error arrays (``{R,L,S}_std.npy``) for the Ascensao DFEs from the authors'
data release, aligned row-for-row to the effect arrays already in this directory.

The local ``{GHI,MNO,PQT,SLR}/{R,L,S}.npy`` effect arrays carry no measurement error.  The
authors publish a per-gene ``s std`` alongside each ``s`` in
    github.com/joaoascensao/S-L-REL606-BarSeq   (E_<exp>/data/fitness/<strain>_fitness.csv)
which the array loader exposes through ``load_asencao_errors``.  This script pulls
those CSVs (they are Git-LFS objects, fetched here via the LFS batch API -- no git-lfs needed),
aligns each to our gene order by ``gene_symbol``, and writes ``<strain>_std.npy``.

STRAIN MAPPING.  Each experiment folder holds three fitness files whose letters are the three
strains in the order (S-ecotype, L-ecotype, R-ancestor): GHI = G/H/I, MNO = M/N/O, PQT = P/Q/T,
SLR = S/L/R.  The mapping below is not trusted blindly -- it is VERIFIED by matching the repo
``s`` column against our local effect array (must be identical: corr 1, max|diff| 0) before the
error column is accepted.

Run (needs network):
    python data/data_ascensao_2/build_stds_from_repo.py
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

REPO = "joaoascensao/S-L-REL606-BarSeq"
RAW = f"https://raw.githubusercontent.com/{REPO}/master"
BATCH = f"https://github.com/{REPO}.git/info/lfs/objects/batch"
HERE = os.path.dirname(os.path.abspath(__file__))

# experiment -> {local strain: repo file letter}; (S, L, R) order, verified by value below.
MAPPING = {
    "GHI": {"S": "G", "L": "H", "R": "I"},
    "MNO": {"S": "M", "L": "N", "R": "O"},
    "PQT": {"S": "P", "L": "Q", "R": "T"},
    "SLR": {"S": "S", "L": "L", "R": "R"},
}


def _get(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read()


def fetch_fitness_csv(exp, letter):
    """Return the fitness DataFrame for one strain, resolving the Git-LFS pointer if needed."""
    path = f"E_{exp}/data/fitness/{letter}_fitness.csv"
    raw = _get(f"{RAW}/{path}").decode("utf-8", "replace")
    if "git-lfs" in raw[:200]:                      # LFS pointer -> resolve via batch API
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
        href = meta["objects"][0]["actions"]["download"]["href"]
        raw = _get(href).decode("utf-8", "replace")
    from io import StringIO
    return pd.read_csv(StringIO(raw))


def main():
    for exp, strain_letter in MAPPING.items():
        gnames = np.array([str(x) for x in
                           np.load(os.path.join(HERE, exp, "genes.npy"), allow_pickle=True)])
        for strain, letter in strain_letter.items():
            df = fetch_fitness_csv(exp, letter)
            sym = df["gene_symbol"].astype(str)
            s_map = dict(zip(sym, df["s"]))
            se_map = dict(zip(sym, df["s std"]))
            s_aligned = np.array([s_map.get(g, np.nan) for g in gnames])
            se_aligned = np.array([se_map.get(g, np.nan) for g in gnames])

            # VERIFY the mapping by value against the local effect array before trusting it.
            local = np.load(os.path.join(HERE, exp, f"{strain}.npy")).astype(float)
            both = np.isfinite(local) & np.isfinite(s_aligned)
            max_diff = float(np.max(np.abs(local[both] - s_aligned[both]))) if both.any() else np.inf
            assert max_diff < 1e-9, (
                f"{exp}:{strain}<-{letter} value mismatch (max|diff|={max_diff:.2e}); mapping wrong")

            out = os.path.join(HERE, exp, f"{strain}_std.npy")
            np.save(out, se_aligned)
            print(f"{exp}:{strain} <- repo '{letter}'  max|diff|={max_diff:.0e}  "
                  f"err_median={np.nanmedian(se_aligned):.4f}  wrote {os.path.relpath(out, HERE)}")
    print("\ndone -- *_std.npy aligned to the effect arrays; used by cmn_exper.load_asencao_errors")


if __name__ == "__main__":
    main()
