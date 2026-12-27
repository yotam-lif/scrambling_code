# evo_paper_code

Code for the figures and supplementary tables of the paper on how the distribution of fitness
effects (DFE) is scrambled along adaptive walks. Each figure and table has one script in
`code_figs/`. The scripts share a library in `cmn/` and write the paper figures to
`figs_paper/`.

## TODO

### On the machine with the Ascensao data

Only figS12, figS13 and Table S3 need `data/data_ascensao/`, which is missing here. Get the
current code onto that machine first, then run from the repo root:

```
python code_figs/figS12_ascensao_evolved.py
python code_figs/figS13_ascensao_controls.py
python code_figs/TableS3_ascensao_autocorr.py
```

- [ ] **figS12, figS13:** in the current PDFs the correlation symbol was changed from r to ρ by
  editing the PDF. The scripts already write ρ, so the new figures should look the same and
  report the same correlations. Copy both to `figs/` in the paper repo.
- [ ] **Table S3:** the CSV should come out unchanged. The table in the paper is typed by hand in
  `sections_si/figs.tex`; its MNO, S rep. 1–rep. 2 row reads 0.954 and 0.817, but figS13D shows
  0.953 and 0.816. The CSV has 0.9535 and 0.8165, so the table was probably rounded twice.
- [ ] **Data:** add `data/data_ascensao/` to git, with the script that builds it
  (`data/data_ascensao_2/build_monoculture_from_repo.py`).
- [ ] **figS1 SVG:** add `code_figs/ext_svg/figS1_nk_blocks.svg` to git. It is also only on the
  other machine; the figure itself doesn't need a rerun.

### On any machine

- [ ] **figS2:** rerun the full figure, including the slow p=3 (N=500) and p=4 (N=300) p-spin
  walks. The committed PDF predates the local simulations.

## Layout

```
cmn/                 shared library: models, simulation cache, data loaders, panels
code_figs/           one script per paper figure or SI table
  ext_svg/           hand-drawn SVG sources of the fig1, fig4 and figS1 schematics
data/                experimental data only, and the SI tables as CSV
figs_paper/          the figure PDFs as used in the paper
cache/               results of local runs: simulations and the FGM fits (not versioned; see below)
```

## Running

Run each script from the repo root, for example:

```
python code_figs/figS9_fgm_vs_sk.py
```

Each figure script writes `figs_paper/<script name>.pdf`. Each table script writes
`data/<script name>.csv`; give `--out` to write the table somewhere else.

**Requirements.** The code was run with Python 3.13 and these packages: numpy, scipy,
matplotlib, pandas, seaborn, cmasher, and PyMuPDF (`fitz`, used by fig4). Inkscape is needed
to export the SVG schematics of fig4 and figS1.

### Simulations and the cache

`data/` holds only experimental data. Everything the scripts compute themselves goes in
`cache/` at the repo root: the simulations and the FGM fits of the ancestral DFEs. That
directory is in `.gitignore`, so a fresh clone starts with it empty.

- **On a run:** if the cache file exists, it is loaded and nothing is simulated. If it doesn't,
  the simulations run, in parallel over all cores, and are saved.
- **Figure caches:** simulations used by one figure go in `cache/<script name>.pkl`.
- **Shared caches:** simulations used by several figures go in `cache/shared/`. These are the
  p-spin and NK walks (`pspin_N…_P…`, `nk_N…_K…`), the heavy-tailed FGM walks
  (`fgm_ht/walk_*.npz`), and `fgm_fits.json`, the FGM fits of the ancestral DFEs.
- **Parameter check:** each cache stores the parameters it was made with. If a script asks for
  different ones, it stops instead of using the old file.
- **Flags:** `--refresh` reruns the simulations and overwrites the cache; `--workers N` sets the
  number of processes.
- **What is stored:** walks are saved with their DFE at every step. Landscapes are never saved;
  they are rebuilt from the seed when a figure needs them.

The first run of a simulation figure can take minutes. figS2 is much slower than the rest: its
p=3 (N=500) and p=4 (N=300) p-spin walks need large interaction tables, and as many run at
once as fit in half the memory.

**FGM fits.** `cache/shared/fgm_fits.json` is made by fig4's fit (`load_or_fit`). The
heavy-tailed walks start from these fits, and Table S4 reports them. A script that needs the
fits and finds the file missing (fig4, figS15, Table S4) runs the fit first
(`cmn_walksim.ensure_fits`), which takes about half an hour (28 min on a laptop; it matched the stored fits to 1e-6). The fit is a multistart search that is not
bit-reproducible across SciPy versions, so a refit can move the fitted values, and with them
Table S4 and the walk caches, slightly. `fig4_autocorrelation.py --refit` redoes it.

### Data that is not in the repo

Some scripts need data that is too large to version, or that is missing:

| Path | Used by | Status |
|---|---|---|
| `data/data_limdi/` | fig2, fig4, figS8, S10, S11, S15, Tables S1 and S4 | The Limdi et al. Tn-seq data release (about 130 MB). Place it here. |
| `data/data_ascensao/` | figS12, figS13, Table S3 | Tidy CSVs of the Ascensao et al. monocultures, on the other machine (see TODO). `TableS3_ascensao_autocorr.csv` is committed. |
| `code_figs/ext_svg/figS1_nk_blocks.svg` | figS1 | On the other machine (see TODO). The committed `figs_paper/figS1_nk_blocks.pdf` is the figure. |

## `code_figs/`: figures and tables

### Main text

| Script | Produces | Inputs |
|---|---|---|
| `fig2_scrambling_exper_res.py` | **Fig. 2.** Row 1 (A–C): Couce Ara+2 0K→2K fate bars and subset DFEs. Row 2 (D–F): paired-effect density scatters for the REL607 isogenic control, REL607→Ara+2 at 50K, and Couce 0K→2K. | `data_couce/`, `data_limdi/`, `TableS5_limdi_half_max.csv` |
| `fig3_scrambling_explanation.py` | **Fig. 3** schematic: a Gaussian landscape with scrambling and contour overlays. Built as an SVG and exported to `figs_paper/fig3_scrambling_explanation.pdf` with Inkscape. | none |
| `fig4_autocorrelation.py` | **Fig. 4:** the prediction-pipeline schematic; two ancestral DFEs (Limdi REL606, Couce 0K) with canonical and heavy-tailed FGM fits; and walk-autocorrelation panels (Ara-1 in LB, Couce 0K→15K in DM25). It fits the DFEs into `cache/shared/fgm_fits.json`; `--refit` redoes the fits. | `data_limdi/`, `data_couce/`, `TableS5_limdi_half_max.csv`, `ext_svg/fig4_prediction_pipeline_schematic.svg` (exported to `figs_paper/fig4_schematic.pdf`), FGM walk caches |

Fig. 1 (`figs_paper/fig1_overview.pdf`) has no script; its source is `code_figs/ext_svg/fig1_overview.svg`.

### Supplementary figures

| Script | Produces | Simulations / inputs |
|---|---|---|
| `figS1_nk_blocks.py` | NK interaction-block schematic: loci on a ring with block B_a for K=4, and the block overlap m_ij. Exports the SVG with Inkscape; `--png` also writes a PNG. | `ext_svg/figS1_nk_blocks.svg` (missing) |
| `figS2_nk_pspin_scramble.py` | Collapse of the log subset-DFE autocorrelation. Top: p-spin with p=2 (N=2000, 1000), p=3 (N=500), p=4 (N=300). Bottom: NK with K=4…64. Anchored at t₀ = 0% and 75%. | shared p-spin and NK walks |
| `figS3_fgm_pearson_validation.py` | Mean simulated and theoretical FGM Pearson correlations versus walk progress (%), for n = 4, 8, 16, 32 (1000 walks each). | `cache/figS3_…pkl` |
| `figS4_fgm_radial_scrambling.py` | FGM radial scrambling: CV² of the radius, its mean decay, the radial scrambling time from frozen-axis walks, and the final radius against the pool size. | `cache/figS4_…pkl` |
| `figS5_fgm_angular_scrambling.py` | FGM angular scrambling: the pure angular time from constant-radius walks, and the total time from free walks. | `cache/figS5_…pkl` |
| `figS6_fgm_dfe_validation.py` | Theoretical FGM DFEs vs one simulated pool of N = 4000 mutations, canonical and heavy-tailed, for five parameter sets each; and the first-order σ/R expansion of the heavy-tailed DFE vs the exact one, in the bulk and in the deleterious tail. | `cache/figS6_fgm_dfe_validation.pkl` |
| `figS7_separating_bulk.py` | The tail/bulk partition of the LB data: ρ and dρ/dP against the excluded percentage, the half-maximum rule that gives P = 11.25%, and the DM25 rate, which has no interior maximum. `--write-table` also rewrites Table S5. | `data_limdi/`, `data_couce/` |
| `figS8_meas_error.py` | Measurement error vs \|s\| with a two-parameter fit, for REL606 and REL607 (LB) and REL607 (DM25, Couce 0K). | `data_limdi/`, `data_couce/` |
| `figS9_fgm_vs_sk.py` | FGM vs SK (2×3): eigenmode weights, DFE variance, the q/V_G split, and the fraction of genotypes near the peak. `--sk-float {32,64}` sets the precision of the SK walks. | shared p-spin walks (N=1500), `cache/figS9_…pkl` (FGM walks, n=4) |
| `figS10_limdi_evolved.py` | Ancestor→50K density scatters: REL607→Ara+5, Ara+6 and REL606→Ara-1, Ara-4. | `data_limdi/`, `TableS5_limdi_half_max.csv` |
| `figS11_limdi_controls.py` | Green-vs-red isogenic controls: REL606, and the 50K clones Ara+2, Ara-3, Ara-6. | `data_limdi/`, `TableS5_limdi_half_max.csv` |
| `figS12_ascensao_evolved.py` | Ascensao REL606 (R) → S/L ecotype scatters in the SLR, MNO and GHI environments. | `data_ascensao/` (missing) |
| `figS13_ascensao_controls.py` | Ascensao replicate-1 vs replicate-2 controls. | `data_ascensao/` (missing) |
| `figS14_scrambling_sim_res.py` | Fig. 2 row 1 for simulations: SK (N=2000), NK (N=2000, K=32) and FGM (n=4). | shared p-spin and NK walks, `cache/figS14_…pkl` |
| `figS15_lineage_autocorr.py` | Fig. 4-style walk-autocorrelation panels for the other lineages: REL606→Ara-3/4/5/6, REL607→Ara+1/2/3/5/6 (LB), and Ara+2 2K→15K (DM25). | FGM walk caches, `data_limdi/`, `TableS5_limdi_half_max.csv` |
| `figS16_dfe_dynamics.py` | DFE waterfalls from 0% to 100% of the walk for p-spin (N=1500), NK (N=2000, K=8), and the canonical and heavy-tailed FGM. | shared p-spin and NK walks, `cache/figS16_…pkl` |

### Supplementary tables (`data/*.csv`)

| Script | Produces | Inputs |
|---|---|---|
| `TableS1_limdi_autocorr.py` | **Table S1:** Limdi LTEE, 12 evolved transitions and 14 green/red controls. All pairs and the 88.75% bulk from the pooled p* cut in Figs. S10–S11. | `data_limdi/`, `TableS5_limdi_half_max.csv` |
| `TableS2_couce_autocorr.py` | **Table S2:** Couce Ara+2, 3 transitions and 3 fit variants. All pairs and the 98% bulk used in Figs. 2F, 4E and S15. | `data_couce/` |
| `TableS3_ascensao_autocorr.py` | **Table S3:** Ascensao replicate controls and R→S/L transitions. All pairs and the 98% bulk used in Figs. S12–S13, with the f98 control ratio. | `data_ascensao/` (missing) |
| `TableS4_fgm_params.py` | **Table S4:** canonical and heavy-tailed FGM fits for Limdi REL606 and REL607 and Couce 0K and 2K, with Wald CIs and the parameters the walks were run at. `--latex` also prints the LaTeX table. | `cache/shared/fgm_fits.json`, walk-cache metadata |

Two more CSVs:
- `TableS5_limdi_half_max.csv` holds the half-max subset edge p\* of the Limdi lineages. It is read by fig2, fig4, figS10, S11, S15 and Table S1. Made by `figS7_separating_bulk.py --write-table`.
- `Table_tail_autocorr.csv` is an older table with no script, kept for reference.

**FGM walk caches.** fig4, figS15 and Table S4 use the heavy-tailed FGM walk
caches in `cache/shared/fgm_ht/`, one per transition (15 in all). A missing cache is simulated
on first use; `cmn_walksim.load_or_run(t) for t in cmn_walksim.select("dataset=limdi")` builds
a set ahead of time.

## `cmn/`: shared library

**Models**

| Module | Contents |
|---|---|
| `cmn_pspin.py` | The pure or mixed p-spin landscape (SK at p=2): `init_J`, `compute_dfe`, and `relax_pspin`, an SSWM walk. `float_dtype` selects float32 (the default) or float64; `record_dfes=True` returns the DFE history. |
| `cmn_nk.py` | The NK landscape with extensive fitness, its contributions drawn lazily: `NK`, `compute_dfe`, `relax_nk`, and `relax_nk_incremental` (the fast walk used by the figures). |
| `cmn_fgm.py` | Fisher's geometric model. `Fisher` is the SSWM walk, where `relax(revert=True)` makes a second hit at a locus revert it. The module also has the analytic Gaussian-FGM DFE (`fgm_dfe_pdf`, `fgm_survival`, …). |
| `cmn_cauchy_fgm.py` | The analytic DFE of the heavy-tailed (shared-buffer Student) FGM, used by fig4 and Table S4. |

**Simulations**

| Module | Contents |
|---|---|
| `cmn_simcache.py` | The cache layer: `load_or_simulate`, plus `run_parallel`, `task_seeds`, `workers_for_memory`, and `add_cache_args`/`set_workers` (`--refresh`, `--workers`). Model-independent. |
| `cmn_sims.py` | Single walks of each model (`pspin_walk`, `nk_walk`, `fgm_walk`), the shared cached sets `pspin_walks` and `nk_walks`, and FGM helpers (`fgm_params`, `fgm_model`, `fgm_walk_set`, `fgm_dfes`). Used by figS2, S9, S14, S16. The p-spin walks are seeded as the old batch generator seeded them, so they reproduce its stored walks. |
| `cmn_walksim.py` | Walks in the fitted heavy-tailed FGM, re-measured with the published measurement errors, one cache per experimental transition (`TRANSITIONS`). It writes the caches (`load_or_run`) and reads them back (`find_cache`, `read_cache`, `ladder`, `require_mode`, `column_for`). |

**Data and plotting**

| Module | Contents |
|---|---|
| `cmn_exper.py` | Loaders for the Couce, Ascensao and Limdi data, and constants describing the datasets. |
| `cmn_plots.py` | Subset-DFE panels (fate bars, forward/backward histograms) for fig2 row 1 and figS14. |
| `cmn_scatter.py` | Paired-effect density panels with ρ_All and ρ_Bulk, for fig2 row 2 and figS10–S13, and the shared style. |
| `cmn_walkpanel.py` | The walk-autocorrelation panel (latent and noisy curves, band, measured stars) of fig4 and figS15. |
| `cmn_pdf.py` | `inline_pdf_colors()`, which makes the PDFs print with the right colours from Windows. |

## `data/`: experimental data

Only experimental data, and the SI tables made from it:

- **`data_couce/`:** Couce et al. fitness effects of the Ara+2 ancestor and of its 2K
  and 15K clones (`*fitted_fil.txt`), their R analysis scripts, and two Python ports of those
  plots (`overlapping_dfes.py`, `segben.py`). The ports are standalone and are run from inside
  that folder.
- **`data_ascensao_2/{GHI,MNO,PQT,SLR}/`:** Ascensao et al. effects per environment,
  as `.npy` arrays: R, S and L backgrounds, plus gene names.
- **`data_limdi/`** and **`data_ascensao/`:** not versioned; see "Data that is not in the repo".
- **`*.csv`:** the SI tables (see above).

## `figs_paper/`

The PDFs of every figure, as included in the paper, plus `fig4_schematic.pdf`, the exported
fig4 schematic.
