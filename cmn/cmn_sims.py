r"""Adaptive walks of the p-spin, NK and FGM models: one walk per call, and cached sets of them.

Single walks (worker functions for ``cmn_simcache.run_parallel``; each takes one task tuple and
returns a dict of plain arrays, never a landscape):

    pspin_walk((N, P, seed, float_bits))  ->  seed, init_sigma, flip_seq, dfes
    nk_walk((N, K, seed))                 ->  seed, init_sigma, flip_seq, dfes
    fgm_walk((params, seed))              ->  seed, flips, traj, at_peak

``dfes`` is the DFE before every flip and at the end, shape (len(flip_seq) + 1, N), so a figure
reads the DFE at step t as ``dfes[t]`` without rebuilding the landscape. All DFEs are raw
fitness differences; the p-spin and NK ones are extensive (sums over interactions or loci).

Cached sets shared by several figures (``cache/shared/``):

    pspin_walks(N, P, reps)   pure p-spin, seeded as the former batch generator
                              gen_dat_pspin.py was, so the float32 walks are those of the
                              old stored PSPIN pickles
    nk_walks(N, K, reps)      NK, with cmn_nk.relax_nk_incremental

p-spin and NK walks start from ``init_sigma(N)``, a random genotype of N spins drawn from the
global np.random (seeded per walk). Used by figs S2, S7, S12, S14.

Landscapes are never stored: ``pspin_landscape`` and ``fgm_model`` rebuild them from the seed,
and ``fgm_dfes`` recomputes an FGM walk's DFE at any step from its trajectory.
"""

from __future__ import annotations

import math

import numpy as np

from cmn import cmn_nk, cmn_pspin, cmn_simcache
from cmn.cmn_fgm import Fisher

PSPIN_MASTER_SEED = 1          # the default of the former gen_dat_pspin.py
NK_MASTER_SEED = 20261218
FLOAT_DTYPES = {"32": np.float32, "64": np.float64}


def init_sigma(N: int) -> np.ndarray:
    """A random genotype of N spins, each -1 or +1 (drawn from the global np.random)."""
    return np.random.choice([-1, 1], N)


# ───────────────────────────────────── p-spin ─────────────────────────────────────
def pspin_seeds(reps: int, master_seed: int = PSPIN_MASTER_SEED) -> list[int]:
    """Per-walk seeds: default_rng(master_seed).integers(0, 2**32, reps), as the former
    gen_dat_pspin.py drew them."""
    rng = np.random.default_rng(master_seed)
    return [int(s) for s in rng.integers(0, 2 ** 32, size=reps, dtype=np.uint32)]


def pspin_landscape(N: int, P: int, seed: int, float_bits: str = "32") -> dict:
    """The pure p-spin landscape J of the walk with this seed (cmn_pspin.init_J layout)."""
    return cmn_pspin.init_J(N, P, random_state=seed, pure=True,
                            float_dtype=FLOAT_DTYPES[float_bits])


def pspin_walk(task) -> dict:
    """One SSWM walk of the pure p-spin model: np.random.seed(seed), a random genotype, the
    landscape init_J(random_state=seed), then relax_pspin."""
    N, P, seed, float_bits = task
    np.random.seed(seed)                       # initial genotype and choice of the flips
    sigma0 = init_sigma(N).astype(np.int8)
    J = pspin_landscape(N, P, seed, float_bits)
    flip_seq, dfes = cmn_pspin.relax_pspin(sigma0, J, sswm=True,
                                           float_dtype=FLOAT_DTYPES[float_bits],
                                           record_dfes=True)
    return {"seed": seed, "init_sigma": sigma0, "flip_seq": np.array(flip_seq),
            "dfes": dfes}


def _pspin_bytes(N: int, P: int) -> float:
    """Rough peak memory of one p-spin walk: the interaction table and its site map dominate."""
    return 60.0 * math.comb(N, P) + 2e8


def pspin_walks(N: int, P: int, reps: int, float_bits: str = "32",
                master_seed: int = PSPIN_MASTER_SEED, refresh: bool = False) -> list[dict]:
    """``reps`` pure p-spin walks, cached in cache/shared/. As many run at once as fit in half
    of the memory (one at a time for the large p=3 and p=4 landscapes)."""
    spec = {"model": "pspin", "pure": True, "N": N, "P": P, "reps": reps,
            "float": float_bits, "master_seed": master_seed}
    name = f"pspin_N{N}_P{P}_reps{reps}_float{float_bits}_seed{master_seed}"

    def simulate(spec):
        tasks = [(N, P, s, float_bits) for s in pspin_seeds(reps, master_seed)]
        return cmn_simcache.run_parallel(
            pspin_walk, tasks, workers=cmn_simcache.workers_for_memory(_pspin_bytes(N, P)),
            label=f"p-spin N={N} P={P}")

    return cmn_simcache.load_or_simulate(name, spec, simulate, refresh=refresh, shared=True)


# ─────────────────────────────────────── NK ───────────────────────────────────────
def nk_walk(task) -> dict:
    """One SSWM walk of the NK model (extensive fitness), with relax_nk_incremental."""
    N, K, seed = task
    np.random.seed(seed)                       # genotype, landscape draws and flips
    sigma0 = init_sigma(N).astype(np.int8)
    flip_seq, dfes = cmn_nk.relax_nk_incremental(sigma0, cmn_nk.NK(N, K))
    return {"seed": seed, "init_sigma": sigma0, "flip_seq": np.array(flip_seq),
            "dfes": np.array(dfes, dtype=np.float32)}


def nk_walks(N: int, K: int, reps: int, master_seed: int = NK_MASTER_SEED,
             refresh: bool = False) -> list[dict]:
    """``reps`` NK walks, cached in cache/shared/."""
    spec = {"model": "nk", "N": N, "K": K, "reps": reps, "master_seed": master_seed,
            "relax": "relax_nk_incremental", "fitness": "extensive"}
    name = f"nk_N{N}_K{K}_reps{reps}_seed{master_seed}"

    def simulate(spec):
        tasks = [(N, K, s) for s in cmn_simcache.task_seeds([master_seed, N, K], reps)]
        return cmn_simcache.run_parallel(nk_walk, tasks, label=f"NK N={N} K={K}")

    return cmn_simcache.load_or_simulate(name, spec, simulate, refresh=refresh, shared=True)


# ─────────────────────────────────────── FGM ──────────────────────────────────────
FGM_DEFAULTS = {"n": 4, "sigma": 0.05, "m": 4000, "revert": False,
                "mutation_distribution": "gaussian", "mu": 0.5, "initial_radius": None,
                "max_steps": 10 ** 4}


def fgm_params(**params) -> dict:
    """A full FGM parameter dict: ``FGM_DEFAULTS`` updated with ``params``."""
    unknown = set(params) - set(FGM_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown FGM parameters: {sorted(unknown)}")
    return {**FGM_DEFAULTS, **params}


def fgm_model(params: dict, seed: int) -> Fisher:
    """The Fisher model of the walk with this seed, before the walk (mutation pool, r_0)."""
    return Fisher(n=params["n"], sigma=params["sigma"], m=params["m"], random_state=seed,
                  mutation_distribution=params["mutation_distribution"], mu=params["mu"],
                  initial_radius=params["initial_radius"])


def fgm_walk(task) -> dict:
    """One SSWM walk of Fisher.relax. The DFE history is not returned (m values a step);
    ``fgm_dfes`` recomputes it where needed."""
    params, seed = task
    flips, traj, dfes = fgm_model(params, seed).relax(max_steps=params["max_steps"],
                                                     revert=params["revert"])
    return {"seed": seed, "flips": np.array(flips, dtype=int), "traj": np.array(traj),
            "at_peak": len(dfes) == len(flips) + 1}


def fgm_walk_set(params: dict, seeds, label: str = "") -> list[dict]:
    """FGM walks for these seeds, in parallel (not cached: the caller caches them)."""
    return cmn_simcache.run_parallel(fgm_walk, [(params, int(s)) for s in seeds],
                                     label=label or f"FGM n={params['n']}", chunksize=4)


def fgm_dfes(walk: dict, params: dict, steps) -> list[np.ndarray]:
    """The DFE of ``walk`` at each step in ``steps`` (0 = start), exactly as Fisher.relax
    computed it: with revert=True a locus mutated an odd number of times contributes -delta."""
    model = fgm_model(params, walk["seed"])
    flips, traj = walk["flips"], walk["traj"]
    out = []
    for t in steps:
        steps_t = model.deltas
        if params["revert"]:
            parity = np.bincount(flips[:t], minlength=params["m"]) % 2
            steps_t = model.deltas * (1 - 2 * parity)[:, None]
        out.append(model.compute_dfe(traj[t], steps_t))
    return out
