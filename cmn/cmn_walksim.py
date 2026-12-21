#!/usr/bin/env python3
r"""SSWM adaptive walks in the fitted heavy-tailed FGM, re-measured with published errors.

One walk cache answers one question: if a population really is climbing the heavy-tailed
FGM that was fitted to its ancestor's DFE, how fast does the correlation between an early
and a late measurement of the SAME mutation decay, and how much of that decay is the assay
rather than the landscape?

The engine here replaces two scripts that had diverged -- ``code_tmp/poster_fig5_limdi_noise.py``
and ``code_tmp/poster_fig5_couce_noise.py`` -- whose only real differences were the two knobs
below.  It reproduces both of them bit-for-bit when handed their own settings, which is what
makes the merge auditable rather than a rewrite.


WHAT ONE REPLICATE DOES
-----------------------
A probe library of ``profile.number`` mutation vectors is drawn once, at the ancestor, and
then measured again after every fixation.  The library is the simulation's stand-in for the
assayed knockout/insertion library, so it is drawn ONCE and never redrawn: the whole point is
to follow the same mutations along the walk.

Adaptation runs on a SEPARATE, unconditioned pool of ``BACKGROUND_MUTATIONS`` vectors.  At each
step one beneficial member of that pool fixes, without replacement, with probability
proportional to its latent effect -- the SSWM weighting.  The probes never fix; the background
never gets measured.

Every effect is Malthusian, on ``F(x) = -|x|^2 / 2``:  s = -x.delta - |delta|^2 / 2.


THE TWO KNOBS
-------------
``probe_rule``   which invented mutations are allowed into the measured library.

    observed_window  keep latent s inside the exact [min, max] of the matched empirical
                     library.  This is the rule the whole registry now uses.
    lower_cut        keep latent s >= OBSERVED_LOWER_CUT, with no upper bound.  Retained
                     ONLY so the pre-merge Limdi caches can be reproduced.

    This is not a cosmetic choice.  The Pearson r over the full library is anchored by its
    most extreme |s| probes, so admitting mutations the assay could never have reported
    moves r_100 hard while leaving the cut subsets alone.  Measured on a paired comparison
    (same mutation pool, same background, same fixation stream, only the rule changed):
    Couce 0K -> 15K at t = 15 gives r_100 = 0.730 under ``lower_cut`` against 0.614 under
    ``observed_window`` -- a 0.117 gap, thirty times the Monte-Carlo noise -- while r_90
    moves by 0.0002.  Limdi shifts the other way and far less, +0.012 on r_100, because its
    measured window bottom (-0.5498) sits just BELOW the -0.5 assay cut and so admits a few
    extra deleterious anchors.

``termination``  what a walk does once no beneficial background mutation is left.

    hold  freeze the genotype and keep measuring.  Every walk then contributes at every step,
          so a fixed-time median is over all of them.
    nan   stop writing.  Past the median walk length a fixed-time median is then taken over a
          shrinking and increasingly atypical set of survivors -- which is why TableS1 reads
          these caches at ``time=None``, each walk at its own last step.

    Kept per-dataset rather than harmonised: the tables and Figure 4 already read the two
    conventions correctly through ``ladder``, and the difference is a deliberate,
    documented one.


THE OBSERVATION LAYER
---------------------
Evolution NEVER sees measurement noise; it always uses latent effects.  The noise is applied
on top, and only to what gets reported:

  * each simulated mutation is assigned the published error of the empirical gene at its own
    effect rank -- exactly, rank for rank, not by binning or interpolation;
  * the ancestral measurement is drawn once per noise replicate and held fixed along the
    curve, because the real experiment measured its ancestor once;
  * the endpoint measurement is redrawn at every step, because each later timepoint is its
    own assay;
  * the retained subsets are defined once from the NOISY ancestral measurement and then held
    fixed, because that is all an experimenter could have ranked on.


SUBSETS
-------
``TAIL_EXCLUSIONS`` are fractions of the library dropped from the ancestral side, ranked on
|s| and dropping the LARGEST -- ``EXCLUSION_MODE = "magnitude"``, the rule ``cmn_scatter``
applies in fig2 row 2 and figs S8-S11.  One ladder is written for every cache, a superset of what TableS1
(100/95/90), TableS2 (100/98/95/90) and Figure 4 (100 + one cut) each read, so a transition
has exactly one cache and consumers select rungs by VALUE through
``column_for``, never by column index.


WRITING A CACHE
---------------
``load_or_run`` simulates one transition (``run``: the replicates in parallel through
``cmn_simcache.run_parallel``) and saves it as ``.npz`` in ``WALK_DIR`` =
``cache/shared/fgm_ht``; it reuses a file only if its whole metadata block matches.
To build a set ahead of time: ``[load_or_run(t) for t in select("dataset=limdi")]``.


READING A CACHE
---------------
The same file also reads the caches back, so the writer and its readers cannot disagree on
the layout.  Tables S1 and S2 call the readers below directly; Figure 4 and figure S13 go
through ``find_cache`` and ``cmn_walkpanel.curves`` (which uses ``read_cache`` and
``column_for``), and Table S4 uses ``find_cache`` only:

    find_cache     the single cache of a transition (simulated first if there is none)
    read_cache     load one cache: latent_correlations (the model's own effects, no
                   measurement error), observed_correlations (the same walks re-measured
                   with rank-matched published errors) and walk_lengths
    ladder         median latent and noisy autocorrelation per retained subset
    require_mode   refuse a cache simulated under another exclusion rule
    column_for     the column of one exclusion fraction, looked up by value

Caches written here hold ``(walks, steps, cuts)``; the pre-merge Limdi caches carried a
leading single-model axis, ``(models, walks, steps, cuts)``.  ``read_cache`` drops that axis
if present so both give the same shape, and checks the axis count instead of assuming it:
indexing ``[:, 0]`` on the 4-D array silently selects walk 0 rather than model 0.

``ladder(time=None)`` reads each walk at its OWN last step, the plateau every walk reached
and the only summary that uses all of them under ``termination="nan"``.  Use a fixed time when
the transition has a known substitution count small enough to be inside the walk, and the
plateau when it does not -- an LTEE clone at 50K carries of order a thousand mutations, and
no SSWM walk reaches that.


PARAMETERS
----------
Every model comes from ``cache/shared/fgm_fits.json`` (``FIT_JSON``; made by ``ensure_fits``
when missing), the same file Figure 4's top row draws its
DFE curves from, at ``heavy_tailed_integer_n.fit``.  The pre-merge caches were built from two
other fit files holding independent runs of the same multistart search; they agreed on the
integer dimension in every case and differed by about 1% in r and sigma, which moved the
simulated ladders by roughly 0.01.  One file, so a walk and the DFE drawn above it cannot
drift apart.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cmn import cmn_exper, cmn_simcache  # noqa: E402

# The walk caches are simulations, so they live with the other shared ones in <repo>/cache.
WALK_DIR = os.path.join(cmn_simcache.SHARED_DIR, "fgm_ht")
# The FGM fits of the ancestral DFEs, made by fig4 (``load_or_fit``) and read here, by fig4
# and by Table S4. A local result like the simulations, so it lives in the shared cache;
# ``ensure_fits`` makes it when it is missing.
FIT_JSON = os.path.join(cmn_simcache.SHARED_DIR, "fgm_fits.json")

# Bumped when the arrays or their meaning change, so a stale cache cannot be read as current.
# 4 is the first version written by the merged engine.
CACHE_VERSION = 4

# 0.112 is the pooled half-max edge p* of the ten retained Limdi lineages (Table S5, row
# ``pooled``), the Limdi cut of Figures 2 and 4; 0.03 is the Couce cut of Figure 2.  Figure 4
# reads p* from Table S5 and ``column_for`` fails if this ladder no longer holds it.
TAIL_EXCLUSIONS = (0.00, 0.02, 0.03, 0.05, 0.10, 0.112)
EXCLUSION_MODE = "magnitude"

DEFAULT_REPLICATES = 500
DEFAULT_NOISE_REPLICATES = 10
DEFAULT_MAX_WALK_STEPS = 60
DEFAULT_ERROR_SCALE = 1.0
BACKGROUND_MUTATIONS = 3500
# Where both assays stop resolving deleterious effects.  Used only by the legacy
# ``lower_cut`` probe rule; ``observed_window`` takes its bounds from the data.
OBSERVED_LOWER_CUT = -0.5

# The two legacy seed roots, kept so that regenerating a pre-merge cache under its own
# settings reproduces it exactly.  Changing either silently reshuffles every published walk.
LIMDI_MASTER_SEED = 260821
COUCE_MASTER_SEED = 260826


# ────────────────────────────────── Fitted model ──────────────────────────────────
@dataclass(frozen=True)
class ModelConfig:
    """One fitted FGM parameter set, with the dimension rounded to a realisable integer."""

    key: str
    title: str
    n_fit: float
    n: int
    radius: float
    sigma: float
    mu: float | None

    def serializable(self) -> dict:
        return {"key": self.key, "title": self.title, "n_fit": self.n_fit,
                "n_simulation": self.n, "radius": self.radius,
                "sigma": self.sigma, "mu": self.mu}


def ensure_fits(fit_json: str = FIT_JSON) -> str:
    """The path of the FGM fit file, fitting the ancestral DFEs first if it is missing.

    The fits are made by ``code_figs/fig4_autocorrelation.py`` (``load_or_fit``), which writes
    them to ``FIT_JSON``; a missing file is made by running that fit, without drawing fig4.
    """
    if os.path.exists(fit_json):
        return fit_json
    if os.path.abspath(fit_json) != os.path.abspath(FIT_JSON):
        raise FileNotFoundError(fit_json)
    print(f"No FGM fits at {os.path.relpath(fit_json, _REPO_ROOT)}; fitting them "
          "(code_figs/fig4_autocorrelation.py).", flush=True)
    import importlib.util
    path = os.path.join(_REPO_ROOT, "code_figs", "fig4_autocorrelation.py")
    spec = importlib.util.spec_from_file_location("fig4_autocorrelation", path)
    fig4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig4)
    fig4.load_or_fit(refit=False)
    return fit_json


def load_model(fit_key: str, fit_json: str = FIT_JSON) -> ModelConfig:
    """The heavy-tailed integer-n MLE stored under ``fit_key``.

    ``heavy_tailed_integer_n`` rather than ``heavy_tailed_full_mle``: n counts phenotypic
    dimensions, so the reported fit is the better of the two integer neighbours with the
    remaining parameters re-maximised there, and that is the point the walk must start from.
    """
    with open(ensure_fits(fit_json), encoding="utf-8") as handle:
        entries = json.load(handle).get("datasets", {})
    if fit_key not in entries:
        raise RuntimeError(f"{os.path.relpath(fit_json, _REPO_ROOT)} has no fit {fit_key!r}; "
                           f"available: {', '.join(sorted(entries))}")
    fit = entries[fit_key]["heavy_tailed_integer_n"]["fit"]
    return ModelConfig(key="heavy_tailed", title="Heavy-tailed",
                       n_fit=float(fit["n"]), n=int(round(float(fit["n"]))),
                       radius=float(fit["r"]), sigma=float(fit["sigma"]),
                       mu=float(fit["mu"]))


# ─────────────────────────────── The empirical profile ────────────────────────────
@dataclass(frozen=True)
class NoiseProfile:
    """One matched ancestor/evolved pair with its published per-gene errors."""

    ancestor: str
    evolved: str
    ancestor_effects: np.ndarray
    ancestor_errors: np.ndarray
    evolved_effects: np.ndarray
    evolved_errors: np.ndarray

    @property
    def number(self) -> int:
        return int(self.ancestor_effects.size)

    @property
    def window(self) -> tuple[float, float]:
        return (float(np.min(self.ancestor_effects)), float(np.max(self.ancestor_effects)))

    @property
    def ancestor_errors_by_rank(self) -> np.ndarray:
        return self.ancestor_errors[np.argsort(self.ancestor_effects, kind="stable")]

    @property
    def evolved_errors_by_rank(self) -> np.ndarray:
        return self.evolved_errors[np.argsort(self.evolved_effects, kind="stable")]

    def serializable(self) -> dict:
        return {
            "ancestor": self.ancestor,
            "evolved": self.evolved,
            "transition": f"{self.ancestor} -> {self.evolved}",
            "matched_genes": self.number,
            "ancestor_effect_range": list(self.window),
            "evolved_effect_range": [float(np.min(self.evolved_effects)),
                                     float(np.max(self.evolved_effects))],
            "ancestor_error_quantiles": np.quantile(
                self.ancestor_errors, (0.0, 0.16, 0.5, 0.84, 1.0)).tolist(),
            "evolved_error_quantiles": np.quantile(
                self.evolved_errors, (0.0, 0.16, 0.5, 0.84, 1.0)).tolist(),
            "profile_hash": profile_hash(self),
        }


def profile_hash(profile: NoiseProfile) -> str:
    """Stable digest of the four empirical arrays the observation layer consumes."""
    digest = hashlib.sha256()
    for array in (profile.ancestor_effects, profile.ancestor_errors,
                  profile.evolved_effects, profile.evolved_errors):
        digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _finite_pair(a, a_error, b, b_error, label):
    """Drop rows without a usable effect and a strictly positive error on BOTH sides."""
    a, a_error, b, b_error = (np.asarray(v, dtype=float) for v in (a, a_error, b, b_error))
    valid = (np.isfinite(a) & np.isfinite(b) & np.isfinite(a_error) & np.isfinite(b_error)
             & (a_error > 0.0) & (b_error > 0.0))
    if int(np.sum(valid)) < 3:
        raise RuntimeError(f"{label} has fewer than three usable measurements")
    return a[valid], a_error[valid], b[valid], b_error[valid]


def noise_profile(transition: "Transition") -> NoiseProfile:
    """The matched empirical pair behind one transition.

    Matching is on the loaders' own index in both datasets -- the Limdi row index of the
    ``.npy`` fitness matrices (NOT the mislabelled ``Genes`` column; see the block comment in
    ``cmn_exper``) and the Couce ``alle`` segment id -- which is the same matching TableS1 and
    TableS2 apply, so a simulated curve and the measured number printed beside it are built on
    the same set of genes.
    """
    label = f"{transition.dataset} {transition.ancestor} -> {transition.evolved}"
    if transition.dataset == "limdi":
        a, a_error = cmn_exper.limdi_gene_series(transition.ancestor, errors=True)
        b, b_error = cmn_exper.limdi_gene_series(transition.evolved, errors=True)
        index = a.index.intersection(b.index)
        arrays = (a[index], a_error[index], b[index], b_error[index])
    elif transition.dataset == "couce":
        a = cmn_exper.load_couce_segment_series(transition.ancestor)
        a_error = cmn_exper.load_couce_segment_errors(transition.ancestor)
        b = cmn_exper.load_couce_segment_series(transition.evolved)
        b_error = cmn_exper.load_couce_segment_errors(transition.evolved)
        index = a.index.intersection(b.index).sort_values()
        arrays = (a.loc[index], a_error.loc[index], b.loc[index], b_error.loc[index])
    else:
        raise ValueError(f"no profile loader for dataset {transition.dataset!r}")
    values = _finite_pair(*(x.to_numpy(float) for x in arrays), label=label)
    return NoiseProfile(transition.ancestor, transition.evolved, *values)


# ──────────────────────────────── The registry ────────────────────────────────────
@dataclass(frozen=True)
class Transition:
    """One ancestor -> evolved pair, and everything needed to simulate and read it.

    ``substitutions`` is the count reported for the interval in the source paper.  It is a
    COUNT, never a step index: an LTEE clone at 50K carries of order a thousand mutations,
    almost all of them hitchhikers no SSWM walk would fix.  ``read_at`` says which of the two
    it is safe to use -- "substitutions" when the count is small enough to sit inside the
    walk, "plateau" when it is not and each walk must be read at its own last step.
    """

    key: str
    dataset: str
    medium: str
    ancestor: str
    evolved: str
    fit_key: str
    label: str
    probe_rule: str = "observed_window"
    termination: str = "hold"
    substitutions: int | None = None
    read_at: str = "plateau"


# The 0 -> 50K complement of each Limdi population, as TableS1 reports it.  Mutator lines carry
# of order a thousand; the non-mutators tens.  Neither is a step count -- see ``read_at``.
_LIMDI_SUBSTITUTIONS = {
    "Ara-1": 1100, "Ara-2": 1000, "Ara-3": 800, "Ara-4": 1300, "Ara-5": 90, "Ara-6": 90,
    "Ara+1": 125, "Ara+2": 70, "Ara+3": 1800, "Ara+4": 70, "Ara+5": 80, "Ara+6": 2600,
}
# Mutations fixed DURING each Couce interval, from ltee_muts as quoted in the main text:
# roughly 8 over 0K -> 2K and 22 over 2K -> 15K, hence 30 cumulative.  Small enough to sit
# inside the walk, so these transitions are read at a fixed step.
_COUCE_SUBSTITUTIONS = {("0K", "2K"): 8, ("0K", "15K"): 30, ("2K", "15K"): 22}


def _build_registry() -> dict[str, Transition]:
    registry: dict[str, Transition] = {}
    # LB.  Both ancestors were assayed in LB and every 50K clone descends from one of them,
    # so the walk model is set by the ancestor and only the observation layer differs between
    # the six clones sharing it.  Walks write NaN past their peak; a 50K clone's substitution
    # count is far outside any SSWM walk, so these are read at the plateau.
    for ancestor, clones in cmn_exper.LIMDI_EVOLVED.items():
        for clone in clones:
            key = f"limdi_{ancestor}_{clone}"
            registry[key] = Transition(
                key=key, dataset="limdi", medium="LB", ancestor=ancestor, evolved=clone,
                fit_key=f"limdi_{ancestor}", label=f"{clone.upper()} (LB)",
                probe_rule="observed_window", termination="nan",
                substitutions=_LIMDI_SUBSTITUTIONS[clone], read_at="plateau")
    # DM25.  One lineage, three sequenced timepoints, so the transitions are the two
    # consecutive intervals plus the whole span.  A walk out of 2K starts on the landscape the
    # population was actually on at 2K, hence its own fit rather than the 0K one.
    for early, late in (("0K", "2K"), ("0K", "15K"), ("2K", "15K")):
        key = f"couce_{early}_{late}"
        registry[key] = Transition(
            key=key, dataset="couce", medium="DM25", ancestor=early, evolved=late,
            fit_key=f"couce_{early}", label=f"ARA+2 {early}→{late} (DM25)",
            probe_rule="observed_window", termination="hold",
            substitutions=_COUCE_SUBSTITUTIONS[(early, late)], read_at="substitutions")
    return registry


TRANSITIONS = _build_registry()


def select(expression: str | None = None) -> list[Transition]:
    """Transitions matching ``field=value`` (e.g. ``medium=DM25``), a key, or everything.

    The point of the field form is that a question like "every DM25 lineage" is answered by
    the registry rather than by a list someone has to keep in step with it.
    """
    values = list(TRANSITIONS.values())
    if not expression or expression == "all":
        return values
    if "=" in expression:
        field, wanted = expression.split("=", 1)
        if field not in Transition.__dataclass_fields__:
            raise SystemExit(f"unknown selector field {field!r}; choose from "
                             f"{', '.join(Transition.__dataclass_fields__)}")
        chosen = [t for t in values if str(getattr(t, field)) == wanted]
    else:
        chosen = [t for t in values if t.key == expression]
    if not chosen:
        raise SystemExit(f"no transition matches {expression!r}")
    return chosen


def safe_label(value: str) -> str:
    """Filesystem-safe population spelling, matching the pre-merge cache stems."""
    return value.replace("+", "_plus_").replace("-", "_minus_")


def cache_path(transition: Transition, profile: NoiseProfile, replicates: int,
               noise_replicates: int, directory: str = WALK_DIR) -> str:
    """Where one transition's cache lives.

    The stem carries the sample size because it is the one number that changes when the
    upstream release does, and a cache built against a different gene set must not be picked
    up silently by a glob written for this one.
    """
    stem = (f"walk_{transition.dataset}_{safe_label(transition.ancestor)}_to_"
            f"{safe_label(transition.evolved)}_w{replicates}_e{noise_replicates}_"
            f"m{profile.number}")
    return os.path.join(directory, f"{stem}.npz")



def cache_glob(transition: Transition) -> str:
    """The filename pattern for one transition, wild over the run size and sample size.

    Figures and tables should not have to know how many genes matched or how many walks were
    run -- both change when the upstream release or the replicate count does -- so they glob
    on the transition alone and ``locate`` refuses an ambiguous match.
    """
    return (f"walk_{transition.dataset}_{safe_label(transition.ancestor)}_to_"
            f"{safe_label(transition.evolved)}_w*_e*_m*.npz")


def find_cache(transition: Transition, directory: str = WALK_DIR) -> str:
    """The single cache on disk for one transition; ambiguity is an error. A transition with
    no cache is simulated first, with the default settings of ``load_or_run``."""
    try:
        return locate(directory, cache_glob(transition))
    except FileNotFoundError:
        print(f"No walk cache for {transition.key}; simulating it.", flush=True)
        return load_or_run(transition, directory=directory)[0]

# ──────────────────────────────── Reading a cache ─────────────────────────────────
def locate(directory: str, pattern: str) -> str:
    """The single cache in ``directory`` matching ``pattern``; ambiguity is an error.

    Cache stems embed the matched-probe count, which differs per transition and is not
    worth recomputing at the call site, so callers glob over it.  Two matches means two
    runs of the same transition are on disk and picking either silently would be wrong.
    """
    matches = sorted(glob.glob(os.path.join(directory, pattern)))
    if not matches:
        raise FileNotFoundError(f"no walk cache matches {pattern!r} in {directory}")
    if len(matches) > 1:
        listed = "\n  ".join(os.path.basename(match) for match in matches)
        raise RuntimeError(f"{pattern!r} matches {len(matches)} caches:\n  {listed}")
    return matches[0]


def read_cache(path: str) -> dict[str, object]:
    """Load one cache, dropping a single-model leading axis if there is one."""
    with np.load(path, allow_pickle=False) as cached:
        latent = np.asarray(cached["latent_correlations"], dtype=float)
        observed = np.asarray(cached["observed_correlations"], dtype=float)
        lengths = np.asarray(cached["walk_lengths"])
        metadata = json.loads(str(cached["metadata"].item()))
    if latent.ndim == 4:
        if latent.shape[0] != 1:
            raise RuntimeError(
                f"{os.path.basename(path)} holds {latent.shape[0]} models; expected one")
        latent, observed, lengths = latent[0], observed[0], lengths[0]
    if latent.ndim != 3 or observed.ndim != 4:
        raise RuntimeError(f"{os.path.basename(path)} has unexpected array ranks")
    if not np.allclose(latent[:, 0, :], 1.0, atol=1.0e-9):
        raise RuntimeError(f"{os.path.basename(path)}: t=0 latent correlations are not 1")
    return {"latent": latent, "observed": observed, "walk_lengths": lengths,
            "metadata": metadata, "path": path}


def ladder(cache: dict[str, object], time: int | None, exclusions=None) -> dict[str, object]:
    """Median latent and noisy autocorrelation per retained subset.

    ``time`` is a step index, or ``None`` to read each walk at its own terminal step.
    The latent median is over walks; the noisy median is over walks x noise replicates
    pooled, which is what Figure 4 plots.

    ``exclusions`` reduces the result to those fractions, in that order, looked up by value
    through ``column_for``.  A cache carries one ladder wide enough for every consumer and no
    two consumers want the same rungs, so a caller states the fractions it reports rather than
    trusting that the cache happens to be ordered the way its own table is.
    """
    latent, observed = cache["latent"], cache["observed"]
    lengths = np.asarray(cache["walk_lengths"], dtype=int)
    columns = (slice(None) if exclusions is None
               else [column_for(cache, fraction) for fraction in exclusions])
    if time is None:
        rows = np.arange(latent.shape[0])
        latent_values = latent[rows, lengths, :]
        observed_values = observed[rows, :, lengths, :]
    else:
        if not 0 <= time < latent.shape[1]:
            raise ValueError(
                f"t={time} is outside the {latent.shape[1] - 1}-step cache "
                f"{os.path.basename(cache['path'])}")
        latent_values = latent[:, time, :]
        observed_values = observed[:, :, time, :]
    observed_values = observed_values.reshape(-1, observed_values.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            "time": time,
            "walks": int(np.isfinite(latent_values[:, 0]).sum()),
            "total_walks": int(latent.shape[0]),
            "retained_fractions": (list(cache["metadata"]["retained_fractions"])
                                   if exclusions is None
                                   else [1.0 - float(f) for f in exclusions]),
            "exclusion_mode": cache["metadata"]["exclusion_mode"],
            "latent": np.nanmedian(latent_values, axis=0)[columns],
            "noisy": np.nanmedian(observed_values, axis=0)[columns],
            "walk_length_median": float(np.median(lengths)),
        }


def require_mode(cache: dict[str, object], mode: str, exclusions) -> None:
    """Fail unless the cache was simulated under the caller's rule and covers its rungs.

    A curve and the measured number printed beside it must mean the same thing.  The
    signed rule (drop the most deleterious fraction) and the magnitude rule (drop the
    largest ``|s|`` fraction) give very different ladders on the same data, and nothing
    downstream can tell which a cache holds except this field.
    """
    metadata = cache["metadata"]
    stored_mode = metadata.get("exclusion_mode")
    if stored_mode != mode:
        raise RuntimeError(
            f"{os.path.basename(cache['path'])} was simulated with exclusion_mode="
            f"{stored_mode!r}, not {mode!r}; regenerate it")
    stored = [float(value) for value in metadata["tail_exclusions"]]
    missing = [value for value in (float(v) for v in exclusions)
               if not any(abs(value - held) <= 1.0e-12 for held in stored)]
    if missing:
        raise RuntimeError(
            f"{os.path.basename(cache['path'])} holds exclusions {stored}, which do not "
            f"cover {missing}; regenerate it")


def column_for(cache: dict[str, object], fraction: float) -> int:
    """The column index holding one exclusion fraction, looked up BY VALUE.

    Caches carry one ladder wide enough for every consumer, and consumers want different
    rungs of it -- TableS1 reads 100/95/90, TableS2 100/98/95/90, Figure 4 the full library
    plus a single cut that is p* (Table S5, 11.2%) for Limdi and 2% for Couce.  Selecting a rung by its column
    number is the one mistake in this pipeline that produces a plausible wrong answer instead
    of an error: an index copied from one cache to another silently draws a different subset
    under the old label.  So callers name the fraction and this finds it.
    """
    stored = [float(value) for value in cache["metadata"]["tail_exclusions"]]
    for column, value in enumerate(stored):
        if abs(value - float(fraction)) <= 1.0e-12:
            return column
    raise RuntimeError(
        f"{os.path.basename(cache['path'])} has no {float(fraction):.0%} cut; "
        f"it holds {stored}")


# ──────────────────────────────── FGM primitives ──────────────────────────────────
def draw_mutations(rng: np.random.Generator, number: int, model: ModelConfig) -> np.ndarray:
    """Isotropic Gaussian vectors, or the beta-prime radial mixture when ``mu`` is set.

    delta = sqrt(q) * omega with q = sigma^2 T and T ~ BetaPrime(n/2, mu), realised as a
    Gaussian divided by sqrt(2 * Gamma(mu)).  mu = 1/2 is a radial Cauchy; the canonical
    Gaussian model is the mu -> infinity limit at fixed sigma^2.
    """
    deltas = rng.normal(loc=0.0, scale=model.sigma, size=(number, model.n))
    if model.mu is not None:
        scale = rng.gamma(shape=model.mu, scale=1.0, size=(number, 1))
        # Underflow is not expected at these library sizes, but a strictly positive
        # denominator keeps the generator well defined regardless.
        deltas /= np.sqrt(2.0 * np.maximum(scale, np.finfo(float).tiny))
    return deltas


def mutation_effects(position: np.ndarray, deltas: np.ndarray,
                     squared_lengths: np.ndarray | None = None) -> np.ndarray:
    """Malthusian FGM effects of a fixed mutation matrix at one position."""
    if squared_lengths is None:
        with np.errstate(over="ignore", invalid="ignore"):
            squared_lengths = np.einsum("ij,ij->i", deltas, deltas, optimize=True)
    with np.errstate(over="ignore", invalid="ignore"):
        return -(deltas @ position) - 0.5 * squared_lengths


def subset_indices(values, exclusions, mode=EXCLUSION_MODE):
    """Kept-index arrays per exclusion fraction, over the last axis of ``values``.

    Works for a single ancestral trace (1-D) and a stack of noisy ancestral measurements
    (2-D, one row per noise replicate) alike.
    """
    if mode not in ("signed", "magnitude"):
        raise ValueError(f"unknown exclusion mode {mode!r}")
    values = np.asarray(values, dtype=float)
    number = values.shape[-1]
    ranked = np.argsort(values if mode == "signed" else np.abs(values),
                        axis=-1, kind="stable")
    kept = []
    for fraction in exclusions:
        dropped = int(np.floor(fraction * number))
        # signed: the dropped effects are the most deleterious, at the head of the order.
        # magnitude: they are the largest in absolute value, at the tail of it.
        kept.append(ranked[..., dropped:] if mode == "signed"
                    else ranked[..., : number - dropped])
    return kept


def assign_errors_by_rank(values: np.ndarray, errors_by_rank: np.ndarray) -> np.ndarray:
    """Give each value the published error at the identical empirical effect rank."""
    values = np.asarray(values, dtype=float)
    errors_by_rank = np.asarray(errors_by_rank, dtype=float)
    if values.ndim != 1 or errors_by_rank.shape != values.shape:
        raise ValueError("values and errors_by_rank must be equal-length 1-D arrays")
    assigned = np.empty_like(errors_by_rank)
    assigned[np.argsort(values, kind="stable")] = errors_by_rank
    return assigned


def pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    da, db = a - np.mean(a), b - np.mean(b)
    denominator = np.sqrt(np.sum(da * da) * np.sum(db * db))
    return float(np.sum(da * db) / denominator) if denominator > 0.0 else np.nan


def pearson_rows_at_indices(a: np.ndarray, b: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Row-wise Pearson after selecting row-specific column indices."""
    sa, sb = np.take_along_axis(a, indices, axis=1), np.take_along_axis(b, indices, axis=1)
    da = sa - np.mean(sa, axis=1, keepdims=True)
    db = sb - np.mean(sb, axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(da * da, axis=1) * np.sum(db * db, axis=1))
    result = np.full(a.shape[0], np.nan, dtype=float)
    np.divide(np.sum(da * db, axis=1), denominator, out=result, where=denominator > 0.0)
    return result



def empirical_ladder(profile: NoiseProfile, exclusions=TAIL_EXCLUSIONS,
                     mode=EXCLUSION_MODE) -> dict[str, float]:
    """The MEASURED r for each retained fraction, ranked on the ancestral |effect|.

    Ranked from the ancestor side alone, so the retained subset is never conditioned on the
    outcome whose correlation is being reported.  Same rule the walks are simulated under and
    the same rule ``cmn_scatter`` applies, which is what lets a measured dot sit on a
    simulated curve and mean the same thing.
    """
    kept = subset_indices(profile.ancestor_effects, exclusions, mode)
    return {cut_key(excluded): pearson_1d(profile.ancestor_effects[keep],
                                          profile.evolved_effects[keep])
            for excluded, keep in zip(exclusions, kept)}


def cut_key(excluded: float) -> str:
    """``r100``/``r98``/``r90``: the retained percentage, not the dropped one."""
    return f"r{int(round(100 * (1.0 - excluded)))}"

# ──────────────────────────────── One replicate ───────────────────────────────────
def draw_probe_library(rng, model, position, number, probe_rule, window):
    """Accept-reject a probe library under the transition's ascertainment rule."""
    if probe_rule == "observed_window":
        lower, upper = window
    elif probe_rule == "lower_cut":
        lower, upper = OBSERVED_LOWER_CUT, np.inf
    else:
        raise ValueError(f"unknown probe rule {probe_rule!r}")
    accepted, have = [], 0
    while have < number:
        batch = draw_mutations(rng, max(4096, 2 * (number - have)), model)
        effects = mutation_effects(position, batch)
        keep = np.isfinite(effects) & (effects >= lower) & (effects <= upper)
        if np.any(keep):
            selected = batch[keep]
            accepted.append(selected)
            have += selected.shape[0]
    probes = np.concatenate(accepted, axis=0)[:number]
    return probes, np.einsum("ij,ij->i", probes, probes, optimize=True)


def simulate_replicate(model, profile, biological_seed, observation_seed, *,
                       probe_rule, termination, exclusions=TAIL_EXCLUSIONS,
                       mode=EXCLUSION_MODE, noise_replicates=DEFAULT_NOISE_REPLICATES,
                       error_scale=DEFAULT_ERROR_SCALE,
                       max_walk_steps=DEFAULT_MAX_WALK_STEPS,
                       background_mutations=BACKGROUND_MUTATIONS):
    """One latent walk and its rank-matched noisy observations.

    Two independent generators, so the observation layer cannot perturb the biology: adding
    or removing noise replicates leaves the walk itself untouched.
    """
    biological = np.random.default_rng(biological_seed)
    observation = np.random.default_rng(observation_seed)

    position = np.zeros(model.n, dtype=float)
    position[0] = model.radius
    probes, probe_q = draw_probe_library(
        biological, model, position, profile.number, probe_rule, profile.window)
    ancestral = mutation_effects(position, probes, probe_q)

    latent_indices = subset_indices(ancestral, exclusions, mode)
    ancestor_sigma = assign_errors_by_rank(ancestral, profile.ancestor_errors_by_rank)
    observed_ancestor = (
        ancestral[np.newaxis, :]
        + error_scale * ancestor_sigma[np.newaxis, :]
        * observation.normal(size=(noise_replicates, profile.number)))
    observed_indices = subset_indices(observed_ancestor, exclusions, mode)

    # The ascertainment window describes the ASSAYED library, not the mutations available to
    # adaptation, so the background pool stays unconditioned whatever the probe rule is.
    background = draw_mutations(biological, background_mutations, model)
    background_q = np.einsum("ij,ij->i", background, background, optimize=True)
    available = np.ones(background_mutations, dtype=bool)

    latent = np.full((max_walk_steps + 1, len(exclusions)), np.nan, dtype=float)
    observed = np.full((noise_replicates, max_walk_steps + 1, len(exclusions)),
                       np.nan, dtype=np.float32)
    steps_fixed, finished = 0, False

    for time in range(max_walk_steps + 1):
        current = mutation_effects(position, probes, probe_q)
        evolved_sigma = assign_errors_by_rank(current, profile.evolved_errors_by_rank)
        observed_current = (
            current[np.newaxis, :]
            + error_scale * evolved_sigma[np.newaxis, :]
            * observation.normal(size=(noise_replicates, profile.number)))
        for cut, (latent_kept, observed_kept) in enumerate(
                zip(latent_indices, observed_indices)):
            latent[time, cut] = pearson_1d(ancestral[latent_kept], current[latent_kept])
            observed[:, time, cut] = pearson_rows_at_indices(
                observed_ancestor, observed_current, observed_kept)

        if time == max_walk_steps:
            if not finished:
                steps_fixed = max_walk_steps
            break
        if finished:
            # The genotype no longer changes, but fresh endpoint noise is still drawn above,
            # which is what exposes the true steady plateau rather than a frozen number.
            continue

        candidate = mutation_effects(position, background, background_q)
        beneficial = np.flatnonzero(
            available & np.isfinite(candidate) & (candidate > 0.0))
        weights = candidate[beneficial]
        total = float(np.sum(weights)) if beneficial.size else 0.0
        if beneficial.size == 0 or not np.isfinite(total) or total <= 0.0:
            steps_fixed, finished = time, True
            if termination == "nan":
                break
            continue
        chosen = int(biological.choice(beneficial, p=weights / total))
        position += background[chosen]
        available[chosen] = False
        steps_fixed = time + 1

    return latent, observed, steps_fixed, float(np.linalg.norm(position))


# ───────────────────────────────── Seed trees ─────────────────────────────────────
def seed_pairs(transition: Transition, replicates: int):
    """``(biological, observation)`` seeds per replicate, on the legacy per-dataset roots.

    These are kept exactly as the two pre-merge scripts built them so that regenerating an
    old cache under its own settings reproduces it bit-for-bit.  The Couce key carries the
    endpoint generation, and the early one too whenever it is not 0K -- without that,
    0K -> 15K and 2K -> 15K would draw the same walks.
    """
    if transition.dataset == "limdi":
        # The legacy driver spawned one sub-sequence per model and ran a single model.
        root = np.random.SeedSequence(LIMDI_MASTER_SEED).spawn(1)[0]
    elif transition.dataset == "couce":
        generations = {"0K": 0, "2K": 2000, "15K": 15000}
        key = [COUCE_MASTER_SEED, generations[transition.evolved] // 1000]
        if transition.ancestor != "0K":
            key.append(generations[transition.ancestor] // 1000)
        root = np.random.SeedSequence(key)
    else:
        raise ValueError(f"no seed rule for dataset {transition.dataset!r}")
    for sequence in root.spawn(replicates):
        biological, observation = sequence.spawn(2)
        yield (int(biological.generate_state(1, dtype=np.uint64)[0]),
               int(observation.generate_state(1, dtype=np.uint64)[0]))


# ─────────────────────────────── Run and cache ────────────────────────────────────
def build_metadata(transition, model, profile, *, replicates, noise_replicates,
                   max_walk_steps, error_scale, exclusions, mode) -> dict:
    """Complete cache identity: everything a reader must check before trusting the arrays."""
    return {
        "cache_version": CACHE_VERSION,
        "transition_key": transition.key,
        "dataset": transition.dataset,
        "medium": transition.medium,
        "label": transition.label,
        "fit_path": os.path.relpath(FIT_JSON, _REPO_ROOT),
        # TableS2 checks this: a 2K -> 15K walk that accidentally started at 0K would
        # otherwise be reported as if it had started on the 2K landscape.
        "fit_dataset": transition.fit_key,
        "model": model.serializable(),
        "profile": profile.serializable(),
        "substitutions": transition.substitutions,
        "read_at": transition.read_at,
        "replicates": replicates,
        "noise_replicates_per_walk": noise_replicates,
        "max_walk_steps": max_walk_steps,
        "retained_fractions": [1.0 - fraction for fraction in exclusions],
        "tail_exclusions": list(exclusions),
        "exclusion_mode": mode,
        "probe_mutations": profile.number,
        "background_mutations": BACKGROUND_MUTATIONS,
        "probe_rule": transition.probe_rule,
        "probe_ancestral_effect_window": list(profile.window),
        "probe_ascertainment": (
            "latent ancestral s inside the exact [min, max] of the matched empirical library"
            if transition.probe_rule == "observed_window"
            else f"latent ancestral s >= {OBSERVED_LOWER_CUT}"),
        "termination": transition.termination,
        "background_ascertainment": "unconditioned",
        "background_protocol": (
            "independent finite mutation pool; beneficial mutations fixed without "
            "replacement with probability proportional to latent s"),
        "fitness_convention": "F(x)=-|x|^2/2",
        "effect_convention": "s=-x.delta-|delta|^2/2",
        "error_scale": error_scale,
        "measurement_noise": (
            "independent Gaussian with the published per-gene error assigned by exact "
            "effect rank"),
        "ancestor_measurement": "drawn once per noise replicate and held fixed along the curve",
        "endpoint_measurement": "fresh draw at every walk step",
        "ancestor_error_assignment": "exact empirical ancestor-effect rank",
        "endpoint_error_assignment": "exact empirical current-effect rank",
        "observed_subset_definition": "ranked once from the noisy ancestor and held fixed",
        "evolution_uses_measurement_noise": False,
    }


def _replicate_task(task):
    """``simulate_replicate`` for one task tuple, as a worker of ``run``."""
    model, profile, biological_seed, observation_seed, options = task
    return simulate_replicate(model, profile, biological_seed, observation_seed, **options)


def run(transition, model, profile, *, replicates=DEFAULT_REPLICATES,
        noise_replicates=DEFAULT_NOISE_REPLICATES, max_walk_steps=DEFAULT_MAX_WALK_STEPS,
        error_scale=DEFAULT_ERROR_SCALE, exclusions=TAIL_EXCLUSIONS, mode=EXCLUSION_MODE,
        progress=True) -> dict:
    """Every replicate of one transition, as the four arrays a cache holds."""
    latent = np.full((replicates, max_walk_steps + 1, len(exclusions)), np.nan, dtype=float)
    observed = np.full((replicates, noise_replicates, max_walk_steps + 1, len(exclusions)),
                       np.nan, dtype=np.float32)
    walk_lengths = np.zeros(replicates, dtype=np.int16)
    endpoint_radii = np.zeros(replicates, dtype=float)

    if progress:
        print(f"  {replicates} walks x {noise_replicates} observations, "
              f"N={profile.number}, n={model.n}, probes={transition.probe_rule}, "
              f"termination={transition.termination}", flush=True)
    # Every replicate has its own seeds, so running them in parallel changes nothing.
    options = dict(probe_rule=transition.probe_rule, termination=transition.termination,
                   exclusions=exclusions, mode=mode, noise_replicates=noise_replicates,
                   error_scale=error_scale, max_walk_steps=max_walk_steps)
    tasks = [(model, profile, biological_seed, observation_seed, options)
             for biological_seed, observation_seed in seed_pairs(transition, replicates)]
    results = cmn_simcache.run_parallel(_replicate_task, tasks, chunksize=10,
                                        label=transition.key if progress else "")
    for replicate, (lat, obs, length, radius) in enumerate(results):
        latent[replicate], observed[replicate] = lat, obs
        walk_lengths[replicate], endpoint_radii[replicate] = length, radius
    return {"latent_correlations": latent, "observed_correlations": observed,
            "walk_lengths": walk_lengths, "endpoint_radii": endpoint_radii}


def validate(arrays, *, replicates, noise_replicates, max_walk_steps, exclusions,
             error_scale, profile) -> None:
    """Fail on broken shapes, a non-unit t=0 latent correlation, or a dead observation layer."""
    if arrays["latent_correlations"].shape != (
            replicates, max_walk_steps + 1, len(exclusions)):
        raise RuntimeError("unexpected latent-correlation shape")
    if arrays["observed_correlations"].shape != (
            replicates, noise_replicates, max_walk_steps + 1, len(exclusions)):
        raise RuntimeError("unexpected observed-correlation shape")
    if not np.allclose(arrays["latent_correlations"][:, 0, :], 1.0, atol=2.0e-12):
        raise RuntimeError("latent ancestral correlations are not all one")
    if not np.all(np.isfinite(arrays["observed_correlations"][:, :, 0, :])):
        raise RuntimeError("a noisy ancestral correlation is non-finite")
    if error_scale > 0.0 and np.allclose(
            arrays["observed_correlations"][:, :, 0, :], 1.0, atol=1.0e-6):
        raise RuntimeError("nonzero measurement noise left every t=0 correlation at one")
    # The rank assignment is the one step where an off-by-one would be invisible downstream.
    probe = np.linspace(-1.0, 1.0, profile.number)[::-1]
    assigned = assign_errors_by_rank(probe, profile.ancestor_errors_by_rank)
    if not np.array_equal(assigned[np.argsort(probe, kind="stable")],
                          profile.ancestor_errors_by_rank):
        raise RuntimeError("exact rank assignment failed")


def load_or_run(transition, *, replicates=DEFAULT_REPLICATES,
                noise_replicates=DEFAULT_NOISE_REPLICATES,
                max_walk_steps=DEFAULT_MAX_WALK_STEPS, error_scale=DEFAULT_ERROR_SCALE,
                exclusions=TAIL_EXCLUSIONS, mode=EXCLUSION_MODE, directory=WALK_DIR,
                force=False, progress=True) -> tuple[str, dict, dict]:
    """The cache for one transition, simulated only if it is missing or out of date.

    Identity is the whole metadata block, so any change of parameters, ladder, ascertainment
    or sample size recomputes rather than silently reusing a file that no longer means what
    its name says.
    """
    model = load_model(transition.fit_key)
    profile = noise_profile(transition)
    metadata = build_metadata(
        transition, model, profile, replicates=replicates,
        noise_replicates=noise_replicates, max_walk_steps=max_walk_steps,
        error_scale=error_scale, exclusions=exclusions, mode=mode)
    metadata_text = json.dumps(metadata, sort_keys=True)
    path = cache_path(transition, profile, replicates, noise_replicates, directory)

    if os.path.exists(path) and not force:
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["metadata"].item()) == metadata_text:
                if progress:
                    print(f"  cached: {os.path.basename(path)}", flush=True)
                return path, metadata, {key: np.asarray(cached[key]) for key in (
                    "latent_correlations", "observed_correlations",
                    "walk_lengths", "endpoint_radii")}
        if progress:
            print("  cache metadata differ; recomputing", flush=True)

    arrays = run(transition, model, profile, replicates=replicates,
                 noise_replicates=noise_replicates, max_walk_steps=max_walk_steps,
                 error_scale=error_scale, exclusions=exclusions, mode=mode,
                 progress=progress)
    validate(arrays, replicates=replicates, noise_replicates=noise_replicates,
             max_walk_steps=max_walk_steps, exclusions=exclusions,
             error_scale=error_scale, profile=profile)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, metadata=np.array(metadata_text), **arrays)
    if progress:
        print(f"  saved: {os.path.basename(path)}", flush=True)
    return path, metadata, arrays
