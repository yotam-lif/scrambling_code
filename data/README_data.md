# Experimental data and supplementary tables

Start with the comparison you want to make. Each row or array entry describes the
fitness effect of a disruption in a particular genetic background. To measure how the
distribution of fitness effects (DFE) changes, the scripts pair the same disruption
across backgrounds. The identity of that disruption depends on the experiment.

| Comparison | Input under `data/` | Match on | Main consumers |
|---|---|---|---|
| Ancestor to 50,000 generations across the 12 LTEE populations | [data_limdi/](data_limdi/) | Original gene row in REL606 metadata | Figs. 2, 4, S7, S8, S9, S10, S14 and Tables S1, S5, S6 |
| Ancestor, 2,000 and 15,000 generations in the Ara+2 series | [data_couce/](data_couce/) | `alle`, a segment of a locus | Figs. 2, 4, S7, S8, S14 and Tables S2, S5 |
| REL606 and the S and L ecotypes of Ara−2 in the same environment | [data_ascensao/](data_ascensao/) | `gene_ID` within an experiment | Figs. S11, S12 and Tables S3, S4 |
| Combined Ascensao effects and errors in array form | [data_ascensao_2/](data_ascensao_2/) | Position in that experiment's `genes.npy` | Array loaders and validation of the combined fits |

The [root README](../README.md) lists the scripts. [`cmn_exper.py`](../cmn/cmn_exper.py)
defines the paths and loaders. Paths below are relative to `data/` unless stated otherwise.
Run commands and Python examples from the repository root.

## Which papers do the names refer to?

**Couce, Limdi et al. (2024)**, [*Changing fitness effects of mutations through
long-term bacterial evolution*](https://doi.org/10.1126/science.add1417), combines
two originally separate studies of the *E. coli* Long-Term Evolution Experiment (LTEE).
The [Science article](../Theory/Baym24.pdf) and its [supplement](../Theory/Baym_supp.pdf)
cover both. The code retains the first authors' names from the earlier papers.

- **Limdi** means Anurag Limdi et al.'s [50K study](../Theory/limdi.pdf) and the
  [Baym lab UMI-TnSeq release](https://github.com/baymlab/2022_Limdi-TnSeq-LTEE).
- **Couce** in a script or directory means Alejandro Couce et al.'s
  [earlier time series](../Theory/couce.pdf) and the
  [INSeq release](https://github.com/ACouce/LTEE2022). The figure scripts use its
  Ara+2 series. The local archive also includes Ara−1 and an Ara+2 UMI repeat.

**Ascensao et al. (2023)** is a separate study, [*Quantifying the local adaptive
landscape of a nascent bacterial community*](https://doi.org/10.1038/s41467-022-35677-5).
The [BarSeq release](https://github.com/joaoascensao/S-L-REL606-BarSeq) covers
monocultures and communities. This project uses the monocultures.

### Assay labels in the figures

**LB and DM25.** Both studies selected mutant libraries on LB agar and measured
fitness in DM25 ([supplement, pp. 2 and 7–8](../Theory/Baym_supp.pdf#page=2)).
The labels in the figures and Table S5 distinguish the starting samples used in the fits.

- **Limdi (LB)** includes the frozen library made from LB colonies as time zero.
- **Couce (DM25)** omits the LB library sample and fits the five DM25 competition
  samples (`t1`–`t5`) in the Ara+2 series.

**Founder and assayed ancestor.** [REL607 founded Ara+1 through Ara+6](https://pmc.ncbi.nlm.nih.gov/articles/PMC4988878/),
including Ara+2. The Limdi comparisons use the measured REL607 library for Ara+
populations. For Couce, the [INSeq archive](https://zenodo.org/records/7985455)
identifies the measured 0K strain as REL606. Its `R606_table_updated(HiSeq).txt`
matches the Ara+2 `Rtable_updated(fuzz).txt` byte for byte. Figure 1B shows the
Ara+2 founder, REL607. Figures 4C and S8C and Table S5 identify the assayed 0K
sample as REL606.

The [detailed audit of the two studies](../Theory/Baym24_data_guide.md) covers the
source methods and additional upstream analyses. The sections below describe the
specific inputs and filters used by this project's scripts.

## Limdi gene effects at 50K

The loader needs three files from `data_limdi/`. The first two live in
`Analysis/Part_3_TnSeq_analysis/Processed_data_for_plotting/`.

| File | Contents |
|---|---|
| `fitness_corrected_genes.npy` | 4,017 genes × 14 libraries × 2 assay replicates. Each entry is a pseudogene-corrected, inverse-variance weighted estimate of the gene effect. |
| `errors_genes_inv.npy` | 4,017 × 14 standard errors, one per gene and library across both replicates. |
| `Metadata/all_metadata_REL606.txt` | Tab-separated annotation in the same 4,017-row order, including names, locus tags, coordinates and products. The first data row has index 0. |

The library axis starts with `REL606` and `REL607`, followed by `Ara-1` through `Ara-6`,
then `Ara+1` through `Ara+6`. Use `LIMDI_LIBRARIES` for indexing. `LIMDI_PANEL`
groups strains by founder for display and has a different order.

The final axis holds green and red assays from the same library. A value of `-1`
marks a missing estimate in both channels. `limdi_gene_series(pop, errors=True)`
removes missing rows and returns the arithmetic mean of the two effects and the
published error. `limdi_channel_series(pop)` keeps the channels separate for controls.
The original row index survives both operations. The upstream `dfe_data_pandas.csv`
has a gene-label alignment issue documented in the loader. Use the indexed arrays
for cross-population comparisons.

Table S1 pairs Ara− clones with REL606 and Ara+ clones with REL607. It reports all
12 transitions and 14 controls. The `excluded` field flags Ara−2 and Ara+4.
Their individual results remain visible, while the pooled Table S6 cutoff uses the
other ten lineages.

The rest of `Analysis/` includes upstream notebooks, structural variation results,
plots and supplementary tables. `Metadata/` includes reference annotations and
expression data. The large trajectory and whole-genome inputs described in
[Data/README.md](data_limdi/Data/README.md) are separate downloads and are unnecessary
for the figure loaders.

## Couce segment effects in the Ara+2 series

Each `*fitted_fil.txt` is a tab-separated R export with row names in the first field.
The counts below distinguish the file contents from the data returned by the loader.

| Label | File | Rows | Nonmissing `fitted1` | Retained segments |
|---|---|---:|---:|---:|
| 0K | `Rfitted_fil.txt` | 16,368 | 13,695 | 13,258 |
| 2K | `2Kfitted_fil.txt` | 16,832 | 13,820 | 13,355 |
| 15K | `15Kfitted_fil.txt` | 15,742 | 12,942 | 12,269 |

A locus (`ORF`, including intergenic regions) is divided into five segments. Each
`alle` combines the locus name and segment number. `abn` counts the insertions pooled
in that segment. `site` is a representative coordinate and can change between
libraries. Use an inner join on `alle`. For example, 0K and 2K share 9,040 retained
segments, fewer than either file contains.

- `t1` through `t5` are counts at five samples *within* the competition. The 0K, 2K
  and 15K labels identify the backgrounds in which those competitions took place.
- `fitted`, `fitted1` and `fitted2` estimate the slope of the log abundance ratio
  against generations. The upstream `fitting.R` uses equal weights, the ratio and
  the squared ratio, respectively. `sterr*` gives the corresponding standard error.
  The default effect and error are `fitted1` and `sterr1`. Table S2 compares two
  fits of the same counts, so those rows cannot measure independent reproducibility.
- The released tables already apply quality filters, including a standard-error
  cutoff of 0.01 for positive effects. `_couce_clean` drops missing `fitted1` values,
  keeps the first occurrence of each distinct `fitted1`, requires `abn > 1` and keeps
  finite `fitted1 > -100`. This removes failed fits. Matching occurs after cleaning.

`data_couce/new_data/` holds nine [processed count tables](https://zenodo.org/records/7985455)
and the [upstream snapshot](data_couce/new_data/ACouce-LTEE2022-02cd98d/).
Its `Ara+2/3. DFE analyses/` tables match all shared columns of the three local
files. The local files add a zero-valued `qlty` column. The UMI repeat and Ara−1
use three segments per locus, so matching their segment numbers to the five-segment
series would mix different intervals. The R scripts, Python plotting ports and PNGs
beside the three inputs are standalone material.

## Ascensao monocultures

`data_ascensao/` contains 41 CSVs with 3,168 distinct gene IDs across the collection.
A bare letter such as `M.csv` holds a joint fit over replicates. A digit selects a
separately fitted replicate, as in `M1.csv` and `M2.csv`. Averaging these two
files would give a different estimator. U has four replicates, all others have two.

| Experiment | REL606 (R) | S | L | Condition |
|---|---|---|---|---|
| SLR | R | S | L | DM25, daily 1:100 transfer, full growth cycle |
| MNO | O | M | N | DM27.8, daily 1:10 transfer, longer stationary phase |
| GHI | I | G | H | Acetate, variable daily dilution, exponential growth |
| PQT | T | P | Q | DM25, transfer at the end of exponential growth |
| U | U | — | — | Separate eight-day DM25 repeat, controls only |
| F | — | FS | FL | DM25, daily 1:100 transfer, S and L libraries together in the same flasks |

Each CSV has four columns. `gene_ID` is the unique locus identifier (`ECB_#####`),
`gene_symbol` the display name, `s` the estimated effect per generation and `s_std`
its reported uncertainty. Match on `gene_ID`. The SLR combined tables, for example,
contain 3,021 genes in R and 2,361 in L, of which 2,329 occur in both. Table S3 uses
the five monoculture experiments, and Table S4 compares S with L in F and in the four
experiments that have both. Figs. S11 and S12 show selected comparisons from SLR, MNO and GHI.

`data_ascensao_2/` stores the same four three-strain experiments in array form.
In each directory, `genes.npy` sets the local symbol order. `R.npy`, `S.npy` and
`L.npy` contain combined effects, with errors alongside in `R_std.npy`, `S_std.npy`
and `L_std.npy`. Missing entries are `NaN`. Here the filenames always denote
**ecotypes**. For instance, `MNO/R.npy` corresponds to `O.csv`. Array lengths vary
by experiment (SLR 3,146, MNO 3,097, GHI 3,071, PQT 3,082). Only compare positions
within one directory. Use the CSVs for replicate comparisons and for U.

### Example of matching two backgrounds

The loaders return indexed pandas Series. This example reproduces the full SLR
ancestor-to-L comparison in Table S3. Using the same join on the Limdi or Couce
Series preserves their respective keys. Keep the three assays separate.

```python
import pandas as pd
from cmn import cmn_exper as data

r = data.asencao_mono_series("R")
l = data.asencao_mono_series("L")
pair = pd.concat([r, l], axis=1, join="inner").dropna()
print(len(pair), round(pair["R"].corr(pair["L"]), 4))  # 2329 0.2902
```

For Limdi, use `limdi_gene_series("REL606")` and `limdi_gene_series("Ara-1")`.
For Couce, use `load_couce_segment_series("0K")` and `load_couce_segment_series("2K")`.
An absent estimate carries no information about whether the disruption is neutral.

## CSVs directly under data

[`LTEE_mut_data_50K.csv`](LTEE_mut_data_50K.csv) records mutations found in clones.
It has 15,853 mutation records with clone A and B represented in each of ten
populations (Ara−2 and Ara+4 are absent). `population`, `strain`, `clone` and `time`
identify the sample. `type`, genomic positions, locus tags and gene annotations
describe the event. Some fields contain HTML for display. A mutation shared by two
clones can appear twice. The file has no accompanying source citation. Table S1
defines `n_fixed_mut` in its script. Table S2 and Figures 4E and S14 share
`COUCE_SUBSTITUTIONS` in `cmn/cmn_exper.py`. These counts are independent of this CSV.

### Reading the supplementary tables

In Tables S1–S4, `n_100` counts matched pairs and `r_100` is their Pearson correlation.
`r_100_w` weights pairs by the inverse sum of the two error variances. For the bulk
columns the scripts rank by absolute effect in the **first** measurement (ancestor,
earlier time, first replicate or first fit). They discard the largest
`floor(fraction × n)` values. `cut_*` gives the smallest excluded magnitude, `n_*`
the remaining count and `r_*` the unweighted correlation of the remaining pairs.

| File | Interpretation |
|---|---|
| [Table S1](TableS1_limdi_autocorr.csv) | Limdi transitions and green/red controls. The suffix `89` rounds the retained 88.75% to a whole percent for the column name. |
| [Table S2](TableS2_couce_autocorr.csv) | Three Couce transitions and three within-background fit comparisons. The suffix `96` indicates a 4% exclusion. |
| [Table S3](TableS3_ascensao_autocorr.csv) | Ascensao transitions and replicate pairs. `f98` divides each `r_98` by the R replicate 1 vs 2 value in that experiment. The ratio can exceed one. |
| [Table S4](TableS4_ascensao_shared_flasks.csv) | S vs L in shared (F) and separate flasks, with the F replicate pairs. The bulk is defined by S, or by replicate 1. |
| [Table S5](TableS5_fgm_params.csv) | Fits of canonical and heavy-tailed Fisher's geometric models. Separate columns record fit intervals and parameters used in simulated walks. See the root README for cache dependencies. |
| [Table S6](TableS6_limdi_half_max.csv) | The exclusion percentage where the decline in correlation slows to half its peak rate, with bootstrap intervals. The pooled `p_star` of 11.25 is a percentage. This table also supplies the cutoff to Table S1 and the figures. |
| [Historical tail table](Table_tail_autocorr.csv) | Older analysis restricted to the ancestral deleterious tail. Its generator is no longer in the working tree. |

## Restoring inputs and checking a checkout

The paper scripts can use the prepared files offline. If a checkout lacks a folder,
check the paths in the first table before running any downloads.

- **Limdi**. Copy `Analysis/` and `Metadata/` from the
  [release](https://github.com/baymlab/2022_Limdi-TnSeq-LTEE) directly into
  `data/data_limdi/`. The three files above suffice for the shared loader.
- **Couce**. The three filtered text files suffice. If needed, recover them from
  `Ara+2/3. DFE analyses/` in [LTEE2022](https://github.com/ACouce/LTEE2022).
  The loader does not use `qlty`.
- **Ascensao**. Keep the existing `genes.npy` and effect arrays. The following
  builders read the authors' GitHub release over the network, resolve Git LFS files
  and overwrite the local CSVs and error arrays, respectively. The first verifies
  the combined estimates against the arrays. The second is optional for Table S3.
  Neither fetches the six F files, which come from `E_F/data/fitness` in the same release.

```sh
python data/data_ascensao_2/build_monoculture_from_repo.py
python data/data_ascensao_2/build_stds_from_repo.py
```

To check all three datasets without overwriting the paper tables, run these with
Table S6 in place. The output files go to a new temporary directory.

```sh
out=$(mktemp -d)
python code_figs/TableS1_limdi_autocorr.py --out "$out/TableS1_limdi_autocorr.csv"
python code_figs/TableS2_couce_autocorr.py --out "$out/TableS2_couce_autocorr.csv"
python code_figs/TableS3_ascensao_autocorr.py --out "$out/TableS3_ascensao_autocorr.csv"
python code_figs/TableS4_ascensao_shared_flasks.py --out "$out/TableS4_ascensao_shared_flasks.csv"
```

To regenerate Table S6, the command used for the saved values is
`python code_figs/figS7_separating_bulk.py --write-table`. It also rewrites Fig. S7.
