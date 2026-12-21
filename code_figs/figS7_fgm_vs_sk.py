r"""Why the DFE narrows along adaptive walks in FGM but not in the SK model.

A 2x3 figure. Panels A-D are built from adaptive walks simulated here, panels E-F from random
genotypes drawn here.

  A  SK. Weight of the genotype on the eigenmodes of J, per eigenvalue bin, at the start and at
     the end of the walk. p_a = (u_a . S)^2 / N; the bins sum to 1.
  B  FGM. The same for x = tau - tau_0 on the eigenmodes of -E = -D^T D, with
     p_a = (v_a . x)^2 / |x|^2. The N - n zero eigenvalues all fall in the bin centred on 0.
  C  DFE variance along the walk, normalised to its initial value, for both models. For FGM
     also the background-dependent part alone, Var_i[r . delta^i].
  D  SK, end of the walk. For G the fraction Phi of the eigenmodes with the largest eigenvalues:
     the weight q outside G and the variance V_G of the eigenvalues in G under the weights.
     Star: FGM (Phi = 1 - n/N, where V_G = 0 and q is about 2e-7).
  E  FGM. Fraction of all genotypes whose phenotype lies within |r| <= sigma of the optimum,
     against N, for a few n. Lines: N^(-n/2) / Gamma(n/2 + 1), no fitted parameter.
  F  SK. Fraction of all genotypes with fitness per locus W/N >= w_0, against N, for a few w_0.
     Lines: 0.5 erfc(w_0 N / sqrt(N - 1)), the tail of a Gaussian with the variance
     (N - 1) / (2 N^2) of W/N, no fitted parameter. It decays as exp(-N w_0^2) up to a
     prefactor of about 1 / (2 w_0 sqrt(pi N)).

Conventions
-----------
SK. The walks are ``cmn_sims.pspin_walks`` (pure p = 2, with ``cmn_pspin``): ``init_J`` draws
the couplings, with variance 2/N for i<j, and ``relax_pspin`` runs the SSWM walk from a random
genotype until no flip is beneficial, each walk seeded from master seed 1. The
precision of the couplings and of the walk is float32 by default, float64 with --sk-float 64.
The landscape of each walk is rebuilt here from its seed.
In the analysis the dense symmetric matrix is divided by sqrt(2), so that its spectrum is the
semicircle on [-2, 2] as in the SI text. The weights and the normalised DFE variance do not
depend on this scale; V_G is in these units.

FGM. The walks are ``Fisher.relax(revert=False)`` (seed = replicate index): they start at
tau = 0, r_0 = (sqrt(n), 0, ..., 0), and take beneficial mutations with probability
proportional to their effect on the fitness exp(-|r|^2). A mutation is never reverted: a locus
hit again adds its delta again, so tau_i counts how many times locus i fixed. tau_0 is the solution of D tau_0 = -r_0 of smallest norm.
With this choice the part of x in the null space of E is the part of tau in it, which vanishes
at the start of the walk, so the start curve in panel B is exactly zero on the zero eigenvalues.
The DFE of panel C is -r . delta^i - |delta^i|^2 / 2 for every locus i (half the log-fitness
effect of adding delta^i; the factor drops out of the normalised variance), which is the
walk's own DFE, since every locus always offers +delta^i.

Simulations and cache (``cmn_simcache``)
----------------------------------------
Every simulation is run on the first call and cached in <repo root>/cache; later calls load
it. --refresh reruns them, --workers sets the number of processes.
  cache/shared/pspin_N1500_P2_reps10_float<bits>_seed1.pkl
             SK, 10 walks: seed, initial genotype, flip sequence and DFE at every step
             (shared with figS14); with --sk-float 64 a separate float64 set;
  cache/figS7_fgm_vs_sk.pkl
             FGM, n = 4, N = 4000, sigma = 0.05, 100 walks: flips and trajectory, and the
             counts of genotypes near the peak for panels E and F.
A few minutes on several cores in all.

Output: figs_paper/figS7_fgm_vs_sk.pdf

Panels E and F: each point is an average over independent landscapes, with random genotypes
drawn in each (see ``_sk_fraction_task`` and ``_fgm_fraction_task``). In FGM the genotype
tau = 0 sits at the optimum, r_0 = 0, so that sigma is the only scale; an offset r_0 multiplies
the fraction by exp(-|r_0|^2 / (N sigma^2)). The SK landscapes of panel F are drawn directly
(couplings of variance 1/N), not with ``cmn_pspin``.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from scipy.spatial import cKDTree
from scipy.special import erfc, gammaln

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cmn import cmn_pdf, cmn_simcache, cmn_sims

cmn_pdf.inline_pdf_colors()   # markers print in colour from Windows

# ───────────────────────────────────── Style ─────────────────────────────────────
plt.rcParams["font.family"] = "sans-serif"
mpl.rcParams.update({
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
})

CMR_COLORS = sns.color_palette("CMRmap", 4)
SK_COLOR = "#8C510A"           # panel C, brown
FGM_COLOR = "#E6A710"          # panel C, gold
Q_COLOR = "#009E73"            # panel D, green
VG_COLOR = "#AA3377"           # panel D, wine
STAR_COLOR = CMR_COLORS[2]     # panel D, orange
START_COLOR = "0.55"
END_COLOR = CMR_COLORS[0]      # panels A and B, both models

# ───────────────────────────────── Configuration ─────────────────────────────────
SK_N = 1500
SK_REPS = 10            # SK walks, one coupling matrix each
SK_PEAK_TOL = {"32": 1e-4, "64": 1e-9}   # largest DFE allowed at the end of the replayed walk
FGM_N_DIM, FGM_N_LOCI, FGM_SIGMA = 4, 4000, 0.05
FGM_REPS = 100          # FGM walks; the seed of walk k is k
FGM_PARAMS = cmn_sims.fgm_params(n=FGM_N_DIM, sigma=FGM_SIGMA, m=FGM_N_LOCI, revert=False)
OUT_PATH = os.path.join(_REPO_ROOT, "figs_paper", "figS7_fgm_vs_sk.pdf")

PHI_GRID = np.linspace(0.01, 1.0, 100)       # panel D
WALK_GRID = np.linspace(0.0, 100.0, 101)     # panel C, percent of the walk

# Panels E and F: fraction of genotypes near the peak.
FRAC_SEED = 20261204
FRAC_MIN_HITS = 20                      # points with fewer genotypes found are not drawn
FRAC_COLORS = CMR_COLORS[:3]
SK_W = (0.3, 0.4, 0.5)                  # thresholds on the fitness per locus W/N
SK_FRAC_N = tuple(range(10, 131, 10))
SK_FRAC_COUPLINGS = 50                  # coupling matrices per N
SK_FRAC_SAMPLES = 2_000_000             # random genotypes per coupling matrix
FGM_FRAC_DIMS = (2, 4, 6)
FGM_FRAC_N = (50, 100, 200, 400, 800, 1600, 3200)
FGM_FRAC_RADIUS = 1.0                   # in units of sigma
FGM_FRAC_LANDSCAPES = 100               # sets of mutation vectors per (n, N)
FGM_FRAC_HALF = {2: 20_000, 4: 100_000, 6: 200_000}   # half-genotypes drawn per landscape


def apply_axis_style(ax, label):
    """Bold panel letter plus the spine/tick geometry shared with the other
    figures: only the left and bottom spines, both pushed outward."""
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=18, fontweight="bold",
            va="bottom", ha="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 10))
    ax.spines["left"].set_position(("outward", 10))
    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(width=1.5, length=6, which="major")
    ax.tick_params(width=1.5, length=3, which="minor")
    ax.grid(False)


# ─────────────────────────────────────── SK ──────────────────────────────────────
def _dense_sk_matrix(couplings, N):
    """Dense symmetric interaction matrix with the semicircle on [-2, 2], from the p=2 couplings
    of ``cmn_pspin.init_J``, listed in the lexicographic order of the pairs i<j (that of
    np.triu_indices)."""
    M = np.zeros((N, N))
    M[np.triu_indices(N, 1)] = couplings
    return (M + M.T) / np.sqrt(2.0)


def _split_curves(p, lam):
    """q(Phi) and V_G(Phi) for weights ``p`` on eigenvalues ``lam`` sorted from the largest."""
    N = len(lam)
    q, vg = [], []
    for phi in PHI_GRID:
        k = max(int(round(phi * N)), 1)
        w = p[:k].sum()
        mean = p[:k] @ lam[:k] / w
        q.append(1.0 - w)
        vg.append(p[:k] @ (lam[:k] - mean) ** 2 / w)
    return np.array(q), np.array(vg)


def compute_sk(walks, sk_float):
    out = {"lam": [], "p_start": [], "p_end": [], "var": [], "q": [], "vg": [], "lam_bar": []}
    for rep, entry in enumerate(walks):
        N = len(entry["init_sigma"])
        J = cmn_sims.pspin_landscape(N, 2, entry["seed"], sk_float)
        M = _dense_sk_matrix(J["sectors"][0]["couplings"], N)
        lam, U = np.linalg.eigh(M)
        lam, U = lam[::-1], U[:, ::-1]                    # largest eigenvalue first
        out["lam"].append(lam)
        S = np.asarray(entry["init_sigma"], dtype=float).copy()
        out["p_start"].append((U.T @ S) ** 2 / N)
        h = M @ S
        var = [np.var(-2.0 * S * h)]
        for k in entry["flip_seq"]:
            h -= 2.0 * S[k] * M[k]
            S[k] = -S[k]
            var.append(np.var(-2.0 * S * h))
        assert np.all(-2.0 * S * h <= SK_PEAK_TOL[sk_float]), "replayed walk does not end at a peak"
        var = np.array(var) / var[0]
        out["var"].append(np.interp(WALK_GRID, np.linspace(0, 100, len(var)), var))
        p_end = (U.T @ S) ** 2 / N
        out["p_end"].append(p_end)
        q, vg = _split_curves(p_end, lam)
        out["q"].append(q)
        out["vg"].append(vg)
        out["lam_bar"].append(p_end @ lam)
        print(f"  SK walk {rep}: {len(entry['flip_seq'])} steps, lambda_bar {out['lam_bar'][-1]:.3f},"
              f" variance ratio {var[-1]:.3f}", flush=True)
    return {k: np.array(v) for k, v in out.items()}


# ─────────────────────────────────────── FGM ─────────────────────────────────────
def compute_fgm(walks):
    n, N, sig = FGM_N_DIM, FGM_N_LOCI, FGM_SIGMA
    out = {"eig": [], "strip_start": [], "strip_end": [], "null_start": [], "null_end": [],
           "var": [], "var_bg": [], "q_end": []}
    for rep, walk in enumerate(walks):
        assert walk["at_peak"], f"FGM walk {rep} did not reach a peak"
        deltas = cmn_sims.fgm_model(FGM_PARAMS, walk["seed"]).deltas      # (N, n)
        traj = np.asarray(walk["traj"])
        flips = np.asarray(walk["flips"])
        D = deltas.T                                                      # n x N
        # D = W diag(s) V^T; the eigenvalues of E are s^2 and its non-null eigenvectors are V.
        W, s, _ = np.linalg.svd(D, full_matrices=False)
        order = np.argsort(s)                 # eigenvalues of -E in descending order
        W, s = W[:, order], s[order]
        out["eig"].append(-s ** 2)            # non-zero eigenvalues of -E, largest first
        r0 = traj[0]
        tau0 = -np.linalg.pinv(D) @ r0        # smallest-norm solution of D tau_0 = -r_0
        # No reverts: tau_i counts the fixations at locus i, so D tau = r - r_0.
        tau_end = np.bincount(flips, minlength=N).astype(float)
        for name, tau, r in (("start", np.zeros(N), r0), ("end", tau_end, traj[-1])):
            x = tau - tau0
            assert np.allclose(D @ x, r)
            proj = (W.T @ r / s) ** 2          # (v_a . x)^2 on the non-null modes
            norm = x @ x
            out[f"strip_{name}"].append(N * proj / norm)
            out[f"null_{name}"].append(N * max(norm - proj.sum(), 0.0) / norm / (N - n))
            if name == "end":
                out["q_end"].append(proj.sum() / norm)
        bg = traj @ D                                                     # r . delta^i
        dfe = -bg - 0.5 * np.sum(deltas ** 2, axis=1)[None, :]
        var, var_bg = dfe.var(axis=1), bg.var(axis=1)
        grid = np.linspace(0, 100, len(var))
        out["var"].append(np.interp(WALK_GRID, grid, var / var[0]))
        out["var_bg"].append(np.interp(WALK_GRID, grid, var_bg / var[0]))
        print(f"  FGM walk {rep}: {len(flips)} steps, |r|^2 {r0 @ r0:.2f} -> {traj[-1] @ traj[-1]:.4f},"
              f" variance ratio {var[-1] / var[0]:.2e}, weight outside the null space"
              f" {out['q_end'][-1]:.2e}", flush=True)
    return {k: np.array(v) for k, v in out.items()}


def simulate(spec):
    """The simulations cached in cache/figS7_fgm_vs_sk.pkl."""
    return {"fgm_walks": cmn_sims.fgm_walk_set(FGM_PARAMS, range(FGM_REPS), label="FGM walks"),
            "fractions": compute_fractions()}


SPEC = {"fgm": FGM_PARAMS, "fgm_reps": FGM_REPS, "frac_seed": FRAC_SEED,
        "sk_w": SK_W, "sk_frac_n": SK_FRAC_N, "sk_frac_couplings": SK_FRAC_COUPLINGS,
        "sk_frac_samples": SK_FRAC_SAMPLES, "fgm_frac_dims": FGM_FRAC_DIMS,
        "fgm_frac_n": FGM_FRAC_N, "fgm_frac_radius": FGM_FRAC_RADIUS,
        "fgm_frac_landscapes": FGM_FRAC_LANDSCAPES, "fgm_frac_half": FGM_FRAC_HALF}


# ───────────────────────── Fraction of genotypes near the peak ────────────────────
def _sk_fraction_task(task):
    """Number of random genotypes with W/N >= w, for each w in SK_W, in one SK landscape with
    W = S^T J S / 2 and couplings of variance 1/N (semicircle on [-2, 2])."""
    N, samples, seed = task
    rng = np.random.default_rng(seed)
    J = np.triu(rng.normal(0.0, 1.0 / np.sqrt(N), (N, N)), 1)
    J = (J + J.T).astype(np.float32)
    counts = np.zeros(len(SK_W))
    batch = 100_000
    for start in range(0, samples, batch):
        k = min(batch, samples - start)
        S = (2 * rng.integers(0, 2, size=(k, N), dtype=np.int8) - 1).astype(np.float32)
        w = 0.5 * np.einsum("ij,ij->i", S @ J, S) / N
        counts += [(w >= thr).sum() for thr in SK_W]
    return counts


def _half_phenotypes(deltas, count, rng, chunk=20_000):
    """Phenotypes sum_i tau_i delta^i of ``count`` random genotypes on the loci of ``deltas``."""
    d = deltas.astype(np.float32)
    out = np.empty((count, d.shape[1]))
    for start in range(0, count, chunk):
        k = min(chunk, count - start)
        tau = rng.integers(0, 2, size=(k, len(d)), dtype=np.int8)
        out[start:start + k] = tau.astype(np.float32) @ d
    return out


def _fgm_fraction_task(task):
    """Number of genotypes with |r| <= FGM_FRAC_RADIUS in one FGM landscape with r_0 = 0 and
    sigma = 1. The loci are split in two halves and ``half`` random half-genotypes are drawn on
    each; every pair of them is a random genotype, with r the sum of the two half phenotypes.
    This gives half^2 genotypes, and the pairs within the radius are counted with k-d trees."""
    n, N, half, seed = task
    rng = np.random.default_rng(seed)
    deltas = rng.normal(0.0, 1.0, (N, n))
    a = _half_phenotypes(deltas[:N // 2], half, rng)
    b = _half_phenotypes(deltas[N // 2:], half, rng)
    return float(cKDTree(a).count_neighbors(cKDTree(-b), FGM_FRAC_RADIUS))


def compute_fractions():
    sk_tasks = [(N, SK_FRAC_SAMPLES, [FRAC_SEED, 0, N, rep])
                for N in SK_FRAC_N for rep in range(SK_FRAC_COUPLINGS)]
    fgm_tasks = [(n, N, FGM_FRAC_HALF[n], [FRAC_SEED, n, N, rep])
                 for n in FGM_FRAC_DIMS for N in FGM_FRAC_N for rep in range(FGM_FRAC_LANDSCAPES)]
    sk_counts = np.array(cmn_simcache.run_parallel(
        _sk_fraction_task, sk_tasks, label="SK genotype fractions", chunksize=4))
    fgm_counts = np.array(cmn_simcache.run_parallel(
        _fgm_fraction_task, fgm_tasks, label="FGM genotype fractions", chunksize=4))
    # counts[..., landscape] and the number of genotypes drawn in each landscape
    sk_counts = sk_counts.reshape(len(SK_FRAC_N), SK_FRAC_COUPLINGS, len(SK_W))
    fgm_counts = fgm_counts.reshape(len(FGM_FRAC_DIMS), len(FGM_FRAC_N), FGM_FRAC_LANDSCAPES)
    return {
        "sk": {"N": np.array(SK_FRAC_N), "w": np.array(SK_W), "counts": sk_counts,
               "drawn": SK_FRAC_SAMPLES},
        "fgm": {"N": np.array(FGM_FRAC_N), "n": np.array(FGM_FRAC_DIMS), "counts": fgm_counts,
                "drawn": np.array([FGM_FRAC_HALF[n] ** 2 for n in FGM_FRAC_DIMS])},
    }


def sk_fraction_theory(N, w):
    """Fraction of genotypes with W/N >= w, averaged over the couplings. For a fixed genotype W
    is Gaussian over the couplings, with variance (N - 1) / 2, so this is exact."""
    return 0.5 * erfc(w * N / np.sqrt(N - 1.0))


def fgm_fraction_theory(N, n, radius):
    """Fraction of genotypes within ``radius`` (in units of sigma) of the optimum for r_0 = 0,
    averaged over the mutation vectors, for radius << sqrt(N): the phenotype of a random genotype
    is Gaussian with variance N sigma^2 / 2 per trait."""
    return np.exp(0.5 * n * np.log(radius ** 2 / N) - gammaln(0.5 * n + 1.0))


# ────────────────────────────────────── Panels ───────────────────────────────────
def _weight_per_bin(lam, p, edges):
    """Total weight sum_a p_a of the eigenmodes in each eigenvalue bin, averaged over replicates.
    ``lam`` and ``p`` are (replicates, modes); the weights of each replicate sum to 1, so the
    bins sum to 1."""
    hist, _ = np.histogram(lam.ravel(), bins=edges, weights=p.ravel() / lam.shape[0])
    return hist


def plot_sk_weights(ax, sk):
    N = sk["p_start"].shape[1]
    edges = np.linspace(-2.2, 2.2, 45)
    ax.stairs(_weight_per_bin(sk["lam"], sk["p_start"], edges), edges, color=START_COLOR,
              lw=2.2, baseline=None, label="Start")
    ax.stairs(_weight_per_bin(sk["lam"], sk["p_end"], edges), edges, color=END_COLOR,
              lw=2.2, baseline=None, label="End")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2)
    ax.set_xlim(-2.2, 2.2)
    ax.set_xlabel("Eigenvalue")
    ax.set_ylabel("Weight on eigenmodes")
    ax.set_title(rf"SK, $N={N}$")
    ax.legend(frameon=False, loc="upper left")


def plot_fgm_weights(ax, fgm):
    """All N eigenvalues of -E: the n non-zero ones and the N - n zero ones, which all fall in
    the bin centred on 0."""
    n, N = FGM_N_DIM, FGM_N_LOCI
    R = fgm["eig"].shape[0]
    eig = np.concatenate((np.zeros((R, N - n)), fgm["eig"]), axis=1)
    width = 0.2
    edges = np.arange(width / 2, fgm["eig"].min() - width, -width)[::-1]
    for name, color, label in (("start", START_COLOR, "Start"), ("end", END_COLOR, "End")):
        null = np.repeat(fgm[f"null_{name}"][:, None] / N, N - n, axis=1)
        p = np.concatenate((null, fgm[f"strip_{name}"] / N), axis=1)
        w = np.maximum(_weight_per_bin(eig, p, edges), 1e-12)
        ax.stairs(w, edges, color=color, lw=2.2, baseline=1e-12, label=label)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 2)
    ax.set_xlim(edges[0], 1.0)
    ax.set_xticks([-10, -5, 0])
    ax.set_xlabel("Eigenvalue")
    ax.set_ylabel("Weight on eigenmodes")
    ax.set_title(rf"FGM, $n={n}$, $N={N}$")
    ax.legend(frameon=False, loc="center")


def plot_split(ax, sk):
    ax.plot(PHI_GRID, sk["q"].mean(axis=0), color=Q_COLOR, lw=2.2, label=r"SK, $q$")
    ax.plot(PHI_GRID, sk["vg"].mean(axis=0), color=VG_COLOR, lw=2.2, label=r"SK, $V_G$")
    ax.plot([1.0 - FGM_N_DIM / FGM_N_LOCI], [0.0], marker="*", ms=16, color=STAR_COLOR,
            ls="none", clip_on=False, zorder=5, label=r"FGM, $q \approx V_G \approx 0$")
    ax.legend(frameon=False, loc="upper center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Fraction of largest eigenvalues $\Phi$")
    ax.set_title("End of walk")


def plot_variance(ax, sk, fgm):
    ax.plot(WALK_GRID, sk["var"].mean(axis=0), color=SK_COLOR, lw=2.2, label="SK")
    ax.plot(WALK_GRID, fgm["var"].mean(axis=0), color=FGM_COLOR, lw=2.2, label="FGM")
    ax.plot(WALK_GRID, fgm["var_bg"].mean(axis=0), color=FGM_COLOR, lw=2.0, ls="--",
            label="FGM, background-dependent")
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_ylim(1e-5, 1.5)
    ax.set_xlabel(r"Walk completed (%)")
    ax.set_ylabel("Normalized DFE Variance")
    ax.legend(frameon=False, loc="lower left")


def _plot_fraction(ax, N, counts, drawn, color, label):
    """Mean over landscapes of the fraction of genotypes found, with its standard error. Points
    with fewer than FRAC_MIN_HITS genotypes found in total are left out."""
    frac = counts / drawn                                  # (N values, landscapes)
    keep = counts.sum(axis=1) >= FRAC_MIN_HITS
    mean = frac.mean(axis=1)
    sem = frac.std(axis=1, ddof=1) / np.sqrt(frac.shape[1])
    ax.errorbar(N[keep], mean[keep], yerr=sem[keep], color=color, marker="o", ms=7, ls="none",
                elinewidth=1.5, capsize=0, label=label, zorder=3)
    return keep, mean


def _fraction_legend(ax, line_label, loc, line_loc=None):
    """Legend of the simulated points plus one grey entry that names the lines, in the same
    legend or, if ``line_loc`` is given, in a second one placed there."""
    handles, labels = ax.get_legend_handles_labels()
    line = Line2D([], [], color="0.35", lw=2.2)
    if line_loc is None:
        ax.legend(handles + [line], labels + [line_label], frameon=False, loc=loc,
                  handletextpad=0.4)
        return
    ax.add_artist(ax.legend(handles, labels, frameon=False, loc=loc, handletextpad=0.4))
    ax.legend([line], [line_label], frameon=False, loc=line_loc, handletextpad=0.4,
              handlelength=1.1, borderaxespad=0.1, borderpad=0.2, fontsize=13)


def plot_sk_fraction(ax, frac):
    N_line = np.linspace(4, 150, 300)
    for k, (w, color) in enumerate(zip(frac["w"], FRAC_COLORS)):
        ax.plot(N_line, sk_fraction_theory(N_line, w), color=color, lw=2.2)
        _plot_fraction(ax, frac["N"], frac["counts"][:, :, k], frac["drawn"], color,
                       rf"$w_0={w:g}$")
    ax.set_yscale("log")
    ax.set_xlim(0, 150)
    ax.set_ylim(1e-12, 1)
    ax.set_xlabel(r"Number of loci $N$")
    ax.set_ylabel("Fraction of genotypes")
    ax.set_title(r"SK, fitness per locus $\geq w_0$")
    _fraction_legend(ax, r"$\frac{1}{2}\mathrm{erfc}(w_0 N/\sqrt{N-1})$",
                     loc="upper right", line_loc="lower left")


def plot_fgm_fraction(ax, frac):
    N_line = np.geomspace(40, 4000, 200)
    for k, (n, color) in enumerate(zip(frac["n"], FRAC_COLORS)):
        ax.plot(N_line, fgm_fraction_theory(N_line, n, FGM_FRAC_RADIUS), color=color, lw=2.2)
        _plot_fraction(ax, frac["N"], frac["counts"][k], frac["drawn"][k], color, rf"$n={n}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(40, 4000)
    ax.set_ylim(1e-12, 1)
    ax.set_xlabel(r"Number of loci $N$")
    ax.set_ylabel("Fraction of genotypes")
    ax.set_title(r"FGM, $\|\boldsymbol{r}\| \leq \sigma$")
    _fraction_legend(ax, r"$N^{-n/2}\,/\,\Gamma(n/2+1)$", loc="lower left")


def main(refresh=False, sk_float="32"):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    sk_walks = cmn_sims.pspin_walks(SK_N, 2, SK_REPS, float_bits=sk_float, refresh=refresh)
    sims = cmn_simcache.load_or_simulate(__file__, SPEC, simulate, refresh=refresh)
    print("Replaying the SK walks...")
    sk = compute_sk(sk_walks, sk_float)
    print("Replaying the FGM walks...")
    fgm = compute_fgm(sims["fgm_walks"])
    fractions = sims["fractions"]

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.6))
    fig.subplots_adjust(wspace=0.36, hspace=0.50)
    for ax, label in zip(axes.flat, ("A", "B", "C", "D", "E", "F")):
        apply_axis_style(ax, label)

    plot_sk_weights(axes[0, 0], sk)
    plot_fgm_weights(axes[0, 1], fgm)
    plot_variance(axes[0, 2], sk, fgm)
    plot_split(axes[1, 0], sk)
    plot_fgm_fraction(axes[1, 1], fractions["fgm"])
    plot_sk_fraction(axes[1, 2], fractions["sk"])

    fig.savefig(OUT_PATH, format="pdf", bbox_inches="tight")
    print(f"Saved figure to {OUT_PATH}")

    print(f"SK: lambda_bar {sk['lam_bar'].mean():.3f},"
          f" variance ratio at the end {sk['var'][:, -1].mean():.3f}")
    for phi in (0.05, 0.2, 0.5):
        i = int(np.argmin(np.abs(PHI_GRID - phi)))
        print(f"  Phi = {PHI_GRID[i]:.2f}: q {sk['q'].mean(axis=0)[i]:.3f}, V_G {sk['vg'].mean(axis=0)[i]:.3f}")
    print(f"FGM: variance ratio at the end {fgm['var'][:, -1].mean():.2e}"
          f" (background-dependent part {fgm['var_bg'][:, -1].mean():.2e}),"
          f" weight outside the null space at the end {fgm['q_end'].mean():.2e};"
          f" weight density on zero / non-zero eigenvalues: start {fgm['null_start'].mean():.2e} /"
          f" {fgm['strip_start'].mean():.2f}, end {fgm['null_end'].mean():.3f} / {fgm['strip_end'].mean():.2e}")

    f_sk, f_fgm = fractions["sk"], fractions["fgm"]
    print("Fraction of genotypes near the peak, simulation / theory (genotypes found):")
    for k, w in enumerate(f_sk["w"]):
        c = f_sk["counts"][:, :, k]
        print(f"  SK, w = {w:g}: " + ", ".join(
            f"N={N} {c[i].mean() / f_sk['drawn']:.2e}/{sk_fraction_theory(N, w):.2e} ({c[i].sum():.0f})"
            for i, N in enumerate(f_sk["N"]) if c[i].sum() >= FRAC_MIN_HITS))
    for k, n in enumerate(f_fgm["n"]):
        c = f_fgm["counts"][k]
        print(f"  FGM, n = {n}: " + ", ".join(
            f"N={N} {c[i].mean() / f_fgm['drawn'][k]:.2e}/{fgm_fraction_theory(N, n, FGM_FRAC_RADIUS):.2e}"
            f" ({c[i].sum():.0f})"
            for i, N in enumerate(f_fgm["N"]) if c[i].sum() >= FRAC_MIN_HITS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cmn_simcache.add_cache_args(parser)
    parser.add_argument("--sk-float", choices=sorted(cmn_sims.FLOAT_DTYPES), default="32",
                        help="float precision of the SK couplings and walks (default 32)")
    args = parser.parse_args()
    cmn_simcache.set_workers(args.workers)
    main(refresh=args.refresh, sk_float=args.sk_float)
