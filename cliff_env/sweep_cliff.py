
import json
import os
import time
import numpy as np
from multiprocessing import Pool
from cliff_port import CliffEnv
from learner import FilterLearner

# ============================== settings ==============================
T, P = 50, 0.05
TARGET = 1.0
SEEDS = 20
BUDGET = 400_000
GRID = np.unique(np.geomspace(500, BUDGET, 120).astype(int))
TIE = 0.5            # "clearly better" = mean gap lower by more than this
CHECK_BUDGETS = [20_000, 100_000, 400_000]   # budgets at which the best alpha is reported


import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="2 seeds, to test the setup")
if ap.parse_args().quick:
    SEEDS = 2


def anneal(frac):
    return max(0.0, 1.0 - frac)


ALPHAS = {"0": 0.0, "0.5": 0.5, "1": 1.0, "1→0": anneal}
NAMES = list(ALPHAS)
FIXED = [n for n in NAMES if n != "1→0"]



# ============================== one run ==============================
def on_grid(log, gap_start):
    idx = np.searchsorted(log["interactions"], GRID, side="right") - 1
    return np.where(idx >= 0, log["gap"][np.maximum(idx, 0)], gap_start)


def one_run(job):
    name, seed = job
    env = CliffEnv(T=T, p_tremble=P, seed=seed)
    uniform = np.full((env.nS, env.nA), 1 / env.nA)
    gap_start = env.evaluate(env.expert_policy()) - env.evaluate(uniform)
    log = FilterLearner(env, alpha=ALPHAS[name], seed=seed).run(BUDGET)
    return name, seed, on_grid(log, gap_start)          


# ============================== metrics ==============================
def cost_to_target(g):
    """g: (seeds, grid). Returns (median cost over seeds that reach TAU, share that reach it)."""
    hit = g <= TARGET
    reached = hit.any(axis=1)
    cost = GRID[np.argmax(hit, axis=1)][reached]
    return (np.median(cost) if len(cost) else np.nan), reached.mean()


def switch_budget(mean):
    """mean: (n_alpha, grid) mean gaps. First budget where some fixed alpha < 1 beats alpha = 1 by more than TIE."""
    i1 = NAMES.index("1")
    others = [NAMES.index(n) for n in FIXED if n != "1"]
    better = (mean[others] < mean[i1] - TIE).any(axis=0)
    not_yet = np.where(~better)[0]
    j = not_yet[-1] + 1 if len(not_yet) else 0
    return GRID[j] if j < len(GRID) else np.nan


def best_alpha(mean, b):
    j = np.searchsorted(GRID, b, side="right") - 1
    fixed_idx = [NAMES.index(n) for n in FIXED]
    m = mean[fixed_idx, j]
    tied = [FIXED[i] for i in range(len(FIXED)) if m[i] <= m.min() + TIE]
    return "/".join(tied)


def boot_ci(x, n=2000, seed=0):
    """95% bootstrap CI of the mean over seeds (axis 0)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)

# ============================== main ==============================
if __name__ == "__main__":
    jobs = [(n, seed) for n in NAMES for seed in range(SEEDS)]
    gaps = np.zeros((len(NAMES), SEEDS, len(GRID)))
    t0 = time.time()
    with Pool() as pool:
        for i, (n, seed, g) in enumerate(pool.imap_unordered(one_run, jobs), 1):
            gaps[NAMES.index(n), seed] = g
            print(f"\r{i}/{len(jobs)} runs ({time.time() - t0:.0f} s)", end="", flush=True)
    print()

    os.makedirs("results", exist_ok=True)
    np.savez("results/cliff.npz", gaps=gaps, grid=GRID, alpha_names=np.array(NAMES), T=T, p=P, seeds=SEEDS, budget=BUDGET, target=TARGET)

    # ---------- table ----------
    mean = gaps.mean(axis=1)
    cols = [np.searchsorted(GRID, b, side="right") - 1 for b in CHECK_BUDGETS]
    lines = [f"Cliff: T = {T}, p = {P}, {SEEDS} seeds, budget {BUDGET:,}, "
             f"Absolute gap J(pi_E) - J(pi) (Vmax = 0), target gap <= {TARGET}, tie = {TIE}", ""]
    lines.append(f"{'alpha':<8}" + "".join(f"{'gap@' + str(b // 1000) + 'k':>10}" for b in CHECK_BUDGETS)
                 + f"{'cost to target':>18}")
    for a, n in enumerate(NAMES):
        c, share = cost_to_target(gaps[a])
        txt = "never" if np.isnan(c) else f"{c:,.0f}"
        if 0 < share < 1:
            txt += f" ({share:.0%})"
        lines.append(f"{n:<8}" + "".join(f"{mean[a, j]:>10.2f}" for j in cols) + f"{txt:>18}")
    sw = switch_budget(mean)
    lines += ["", f"floor of alpha = 1: {mean[NAMES.index('1'), -1]:.2f}",
              f"switch budget: {'never' if np.isnan(sw) else f'{sw:,.0f}'}",
              "best alpha at " + ", ".join(f"{b // 1000}k: {best_alpha(mean, b)}" for b in CHECK_BUDGETS)]
    text = "\n".join(lines)
    open("results/cliff_summary.txt", "w").write(text + "\n")
    print(text)

    # ---------- figure (same style as other plots) ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for a, n in enumerate(NAMES):
        lo, hi = boot_ci(gaps[a])
        ls = "--" if n == "1→0" else "-"
        lab = r"$\alpha$: 1 → 0 (annealed)" if n == "1→0" else rf"$\alpha={n}$"
        ax.plot(GRID, mean[a], ls, color=f"C{a}", label=lab)
        ax.fill_between(GRID, lo, hi, color=f"C{a}", alpha=0.15)
    ax.axhline(TARGET, color="k", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("environment interactions")
    ax.set_ylabel(r"gap  $J(\pi_E) - J(\pi)$")
    ax.set_title(f"Cliff (T = {T}, p = {P}): gap vs. interactions")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/fig_cliff.png", dpi=150)
    print("saved results/cliff.npz, results/cliff_summary.txt, results/fig_cliff.png")