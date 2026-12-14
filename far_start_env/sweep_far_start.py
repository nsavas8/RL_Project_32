"""
A2c: which environment favours which alpha?  Vary one knob of the far-start environment at a time.

  knobs:  k          lock length        -> exploration hardness H = |A|^k
          u          depth of OFF states -> cost of a mistake (and how long alpha = 1 needs to recover by chance)
          n_actions  |A|                 -> changes BOTH the lock (|A|^k) and the chance to recover by chance (1/|A|)

For every setting x alpha x seed the FILTER learner (learner A, true reward) is trained and its gap
(J(pi_E) - J(pi)) / Vmax is read off on a common grid of budgets (as in sweep.py).

Per setting we report
  floor of alpha = 1   its gap at the end of the budget
  cost to target       interactions until the gap first reaches TAU * Vmax: median + share of seeds that reach it
  switch budget        first budget at which a fixed alpha < 1 is better than alpha = 1 by more than TIE

Run:  python3 sweep_a2c.py          (test first with SEEDS = 2)
Out:  results/a2c.npz, results/a2c_summary.txt, results/fig_a2c.png
"""
import json
import os
import time
import numpy as np
from multiprocessing import Pool
from far_start_port import FarStartEnv
from learner import FilterLearner

# ============================== settings ==============================
BASE = dict(T=50, k=4, n_actions=3, u=3, p_tremble=0.05)
VARIANTS = {"k": [2, 4, 6], "u": [1, 3, 5], "n_actions": [2, 3, 4]}   # one knob at a time
SEEDS = 20
BUDGET = 400_000
GRID = np.unique(np.geomspace(500, BUDGET, 120).astype(int))
TAU = 0.05            # target gap / Vmax
TIE = 0.02            # "clearly better" = mean gap lower by more than this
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

# unique settings: the base setting appears in every knob, but is run only once
SETTINGS = []
for knob, values in VARIANTS.items():
    for v in values:
        s = {**BASE, knob: v}
        if s not in SETTINGS:
            SETTINGS.append(s)


# ============================== one run ==============================
def on_grid(log, gap_start):
    idx = np.searchsorted(log["interactions"], GRID, side="right") - 1
    return np.where(idx >= 0, log["gap"][np.maximum(idx, 0)], gap_start)


def one_run(job):
    si, name, seed = job
    env = FarStartEnv(**SETTINGS[si], seed=seed)
    uniform = np.full((env.nS, env.nA), 1 / env.nA)
    gap_start = env.evaluate(env.expert_policy()) - env.evaluate(uniform)
    log = FilterLearner(env, alpha=ALPHAS[name], seed=seed).run(BUDGET)
    return si, name, seed, on_grid(log, gap_start) / env.vmax           # normalised gap


# ============================== metrics ==============================
def cost_to_target(g):
    """g: (seeds, grid). Returns (median cost over seeds that reach TAU, share that reach it)."""
    hit = g <= TAU
    reached = hit.any(axis=1)
    cost = GRID[np.argmax(hit, axis=1)][reached]
    return (np.median(cost) if len(cost) else np.nan), reached.mean()


def switch_budget(mean):
    """mean: (n_alpha, grid) mean gaps. First budget where some fixed alpha < 1 beats alpha = 1 by more than TIE."""
    i1 = NAMES.index("1")
    others = [NAMES.index(n) for n in FIXED if n != "1"]
    better = (mean[others] < mean[i1] - TIE).any(axis=0)
    return GRID[np.argmax(better)] if better.any() else np.nan


def best_alpha(mean, b):
    j = np.searchsorted(GRID, b, side="right") - 1
    fixed_idx = [NAMES.index(n) for n in FIXED]
    m = mean[fixed_idx, j]
    tied = [FIXED[i] for i in range(len(FIXED)) if m[i] <= m.min() + TIE]
    return "/".join(tied)


def label(s):
    return ", ".join(f"{k}={s[k]}" for k in VARIANTS) + f"  (H={s['n_actions'] ** s['k']})"


# ============================== main ==============================
if __name__ == "__main__":
    jobs = [(si, n, seed) for si in range(len(SETTINGS)) for n in NAMES for seed in range(SEEDS)]
    gaps = np.zeros((len(SETTINGS), len(NAMES), SEEDS, len(GRID)))
    t0 = time.time()
    with Pool() as pool:
        for i, (si, n, seed, g) in enumerate(pool.imap_unordered(one_run, jobs), 1):
            gaps[si, NAMES.index(n), seed] = g
            print(f"\r{i}/{len(jobs)} runs ({time.time() - t0:.0f} s)", end="", flush=True)
    print()

    os.makedirs("results", exist_ok=True)
    np.savez("results/a2c.npz", gaps=gaps, grid=GRID, alpha_names=np.array(NAMES),
             settings=json.dumps(SETTINGS), seeds=SEEDS, budget=BUDGET, tau=TAU)

    # ---------- table ----------
    lines = [f"A2c: {SEEDS} seeds, budget {BUDGET:,}, target gap <= {TAU} Vmax, tie = {TIE} Vmax", ""]
    head = (f"{'setting':<36}{'floor a=1':>10}"
            + "".join(f"{'cost a=' + n:>18}" for n in NAMES)
            + f"{'switch':>10}" + "".join(f"{'best@' + str(b // 1000) + 'k':>12}" for b in CHECK_BUDGETS))
    lines.append(head)
    summary = []
    for si, s in enumerate(SETTINGS):
        mean = gaps[si].mean(axis=1)                                   # (n_alpha, grid)
        floor1 = mean[NAMES.index("1"), -1]
        costs = [cost_to_target(gaps[si, a]) for a in range(len(NAMES))]
        sw = switch_budget(mean)
        row = f"{label(s):<36}{floor1:>10.3f}"
        for c, share in costs:
            txt = "never" if np.isnan(c) else f"{c:,.0f}"
            if 0 < share < 1:
                txt += f" ({share:.0%})"
            row += f"{txt:>18}"
        row += f"{'never' if np.isnan(sw) else f'{sw:,.0f}':>10}"
        row += "".join(f"{best_alpha(mean, b):>12}" for b in CHECK_BUDGETS)
        lines.append(row)
        summary.append(dict(setting=s, floor1=floor1, costs=costs, switch=sw))
    text = "\n".join(lines)
    open("results/a2c_summary.txt", "w").write(text + "\n")
    print(text)

    # ---------- figure (same style as Jana's plots) ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(VARIANTS), figsize=(12.5, 4.2), sharey=True)
    never_y = BUDGET * 2
    for p, (knob, values) in enumerate(VARIANTS.items()):
        idx = [SETTINGS.index({**BASE, knob: v}) for v in values]
        for a, n in enumerate(NAMES):
            c = np.array([summary[i]["costs"][a][0] for i in idx])
            share = np.array([summary[i]["costs"][a][1] for i in idx])
            y = np.where(np.isnan(c), never_y, c)
            ls = "--" if n == "1→0" else "-"
            lab = r"$\alpha$: 1 → 0" if n == "1→0" else rf"$\alpha={n}$"
            ax[p].plot(values, y, ls, color=f"C{a}", marker="o", label=lab)
            for x, yy, sh in zip(values, y, share):          # hollow marker: not all seeds reached the target
                if sh < 1:
                    ax[p].plot(x, yy, "o", ms=10, mfc="white", mec=f"C{a}", zorder=3)
        ax[p].axhline(never_y, color="k", ls=":", lw=0.8)
        ax[p].set_yscale("log")
        ax[p].set_xticks(values)
        ax[p].set_xlabel({"k": "lock length k", "u": "depth of OFF states u", "n_actions": "actions |A|"}[knob])
        ax[p].set_title(f"varying {knob} (others as base)")
    ax[0].set_ylabel(rf"interactions to gap $\leq {TAU}\,V_{{max}}$")
    for a_ in ax:
        a_.text(0.98, never_y / 1.12, "never reached", transform=a_.get_yaxis_transform(),
                ha="right", va="top", fontsize=8)
    ax[0].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig("results/fig_a2c.png", dpi=150)
    print("saved results/a2c.npz, results/a2c_summary.txt, results/fig_a2c.png")