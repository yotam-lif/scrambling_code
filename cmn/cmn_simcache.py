r"""Run simulations once, cache them in <repo>/cache, and run them in parallel.

Every figure script that needs simulations follows the same rule:

    the cache file exists  ->  load it; nothing is simulated
    it does not            ->  run the simulations and save them there

A figure's own simulations go in ``cache/<script name>.pkl``. Simulations that several scripts
read (for example the p-spin and NK walks of ``cmn_sims``) go in ``cache/shared/<name>.pkl``,
so they are run once for all of them.

Each file stores the ``spec`` it was made with: a dict of plain values (numbers, strings,
lists, dicts) that names everything the simulations depend on. A cache whose spec differs
from the one asked for is not used silently: ``load_or_simulate`` stops and asks for a
refresh. Pass ``refresh=True`` (the ``--refresh`` flag of ``add_cache_args``) to rerun and
overwrite.

Typical use in a figure script:

    from cmn import cmn_simcache as simcache

    SPEC = {"N": 1500, "reps": 10, "seed": 1}

    def simulate(spec):
        tasks = [(spec["N"], s) for s in simcache.task_seeds(spec["seed"], spec["reps"])]
        return {"walks": simcache.run_parallel(one_walk, tasks, label="walks")}

    def main(refresh=False):
        sims = simcache.load_or_simulate(__file__, SPEC, simulate, refresh=refresh)

Worker functions given to ``run_parallel`` must be importable (defined at module level), and
a script that calls it must keep its top-level code under ``if __name__ == "__main__":``,
because the worker processes import the script.
"""

from __future__ import annotations

import datetime
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(REPO_ROOT, "cache")
SHARED_DIR = os.path.join(CACHE_DIR, "shared")


class CacheMismatch(RuntimeError):
    """A cache file exists but was made with a different spec."""


# ───────────────────────────────────── Paths ─────────────────────────────────────
def cache_path(name: str, shared: bool = False) -> str:
    """Path of a cache file, creating its directory.

    ``name`` is a script path (``__file__``; its stem is used) or a plain name. Figure caches
    are ``cache/<name>.pkl``, shared ones ``cache/shared/<name>.pkl``.
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    directory = SHARED_DIR if shared else CACHE_DIR
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, stem + ".pkl")


# ───────────────────────────────────── Cache ─────────────────────────────────────
def _canonical(spec) -> str:
    """The spec as canonical JSON, so that tuples and lists, or key order, do not matter."""
    return json.dumps(spec, sort_keys=True, default=str)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def load_or_simulate(name: str, spec: dict, simulate, refresh: bool = False,
                     shared: bool = False):
    """The simulations named ``name`` with this ``spec``: loaded if cached, else run and saved.

    ``simulate(spec)`` returns any picklable object. On a cache hit its stored spec must equal
    ``spec``; otherwise ``CacheMismatch`` is raised, with the path and how to refresh.
    """
    path = cache_path(name, shared=shared)
    wanted = _canonical(spec)
    if os.path.exists(path) and not refresh:
        with open(path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("spec") != wanted:
            raise CacheMismatch(
                f"{path} was made with spec\n  {blob.get('spec')}\nnot\n  {wanted}\n"
                f"Pass --refresh (refresh=True) to rerun the simulations, or delete the file.")
        print(f"Loading simulations from {_relative(path)}", flush=True)
        return blob["data"]

    print(f"Running simulations for {_relative(path)}...", flush=True)
    start = time.time()
    data = simulate(spec)
    blob = {"spec": wanted, "data": data, "seconds": round(time.time() - start, 1),
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit()}
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)          # never leave a half-written cache behind
    print(f"Saved simulations to {_relative(path)} ({blob['seconds']:.0f} s)", flush=True)
    return data


def _relative(path: str) -> str:
    return os.path.relpath(path, REPO_ROOT)


# ─────────────────────────────────── Parallel runs ───────────────────────────────────
_DEFAULT_WORKERS = None          # set by set_workers (the --workers flag)


def available_workers() -> int:
    """Default number of worker processes: --workers if given, else all cores."""
    return _DEFAULT_WORKERS or os.cpu_count() or 1


def workers_for_memory(bytes_per_task: float, fraction: float = 0.5) -> int:
    """How many tasks of ``bytes_per_task`` fit in ``fraction`` of the physical memory (>= 1)."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 1
    return int(max(1, min(available_workers(), fraction * total // max(bytes_per_task, 1))))


def run_parallel(fn, tasks, workers: int | None = None, label: str = "", chunksize: int = 1):
    """``[fn(t) for t in tasks]``, run in worker processes; results in task order.

    ``workers`` defaults to all cores; ``workers=1``, a single task, or an environment that
    forbids subprocesses run it in this process instead.
    """
    tasks = list(tasks)
    workers = available_workers() if workers is None else max(1, int(workers))
    workers = min(workers, len(tasks)) if tasks else 1
    if label:
        print(f"  {label}: {len(tasks)} tasks on {workers} worker{'s' * (workers > 1)}",
              flush=True)
    if workers == 1:
        return [fn(t) for t in tasks]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, tasks, chunksize=chunksize))
    except PermissionError:
        return [fn(t) for t in tasks]


def task_seeds(master_seed, n: int) -> list[int]:
    """``n`` independent seeds in [0, 2^32) derived from ``master_seed`` (an int or a list of
    ints, e.g. [seed, N, K] to give every parameter set its own stream)."""
    children = np.random.SeedSequence(master_seed).spawn(n)
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in children]


# ───────────────────────────────────── CLI ─────────────────────────────────────
def add_cache_args(parser):
    """Add ``--refresh`` and ``--workers`` to an argparse parser."""
    parser.add_argument("--refresh", action="store_true",
                        help="rerun the simulations and overwrite the cache")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes for the simulations (default: all cores)")
    return parser


def set_workers(workers: int | None):
    """Make ``workers`` the default of every later ``run_parallel`` call in this process."""
    global _DEFAULT_WORKERS
    _DEFAULT_WORKERS = None if workers is None else max(1, int(workers))


if __name__ == "__main__":
    sys.exit("cmn_simcache is a library; see its docstring.")
