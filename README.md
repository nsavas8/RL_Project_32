# [Re] Inverse Reinforcement Learning without Reinforcement Learning

Reproducibility study of Swamy et al. (2023), *Inverse Reinforcement Learning without Reinforcement Learning* (ICML).
University of Zurich, Reinforcement Learning, Autumn Semester 2026, Project 32 (TA: Elias Müller).

**Authors:** Manasi Agarwal, Nina Jael Savas, Hannah Beuther, Jana Graf

**Question:** Can IRL be cheaper if the learner restarts in expert states?
We test two claims of the paper:

- **A1:** Expert resets make IRL exponentially cheaper in the horizon T.
- **A2:** The reset probability α trades efficiency against compounding errors.

## Repository structure

Every environment folder is self-contained and has its own copy of the shared FILTER learner (`learner.py`).

| Folder | Environment / purpose | Main files |
|---|---|---|
| `tree_env/` | Tree: cost vs. horizon, sampled MMDP (Fig. 2, 5 of the report) | `tree_port.py` |
| `crossover/` | Theoretical bounds and crossover horizon T\* = 36 (Fig. 4) | `crossover.py` |
| `dante_env/` | DANTE: error vs. horizon, BC vs. MMDP, learner B | `dante_port.py`, `dante_sweep.py`, `disc_learner.py` |
| `cliff_env/` | Cliff: sampled sweep, tightness of Thm. 3.3, exact games | `cliff_port.py`, `sweep_cliff.py`, `mmdp_tabular.py` |
| `far_start_env/` | Far-start MDP: α trade-off, best α vs. budget | `far_start_port.py`, `sweep.py`, `sweep_far_start.py`, `plots.py` |

## Setup

```bash
git clone https://github.com/nsavas8/RL_Project_32.git
cd RL_Project_32
pip install -r requirements.txt
```

Python 3.10 or newer is recommended. `cvxpy` is only needed for the exact games (`cliff_env/mmdp_tabular.py`).

## Running the experiments

Run each script from inside its own folder, because it imports `learner.py` from that folder.
Most sweeps have a `--quick` option (a few seeds) to test the setup first. Each sweep writes its raw runs, a summary table and the figure into its own results folder (`results*/`).

```bash
# Tree: cost vs. horizon (20 seeds, writes results_port/)
cd tree_env && python tree_port.py --quick
cd tree_env && python tree_port.py

# Theoretical bounds: lower bound, upper bound, crossover T* (prints T* = 36)
cd crossover && python crossover.py

# DANTE: error vs. horizon for alpha in {0, 0.5, 1}, MMDP reference (writes results_dante/)
cd dante_env && python dante_sweep.py --quick
cd dante_env && python dante_sweep.py

# Cliff: sampled sweep over T and alpha (writes results/)
cd cliff_env && python sweep_cliff.py

# Cliff and DANTE: exact games, BC vs. MMDP (needs cvxpy)
cd cliff_env && python mmdp_tabular.py

# Far-start: alpha sweep, controlled tests and plots (writes results/)
cd far_start_env && python sweep.py
cd far_start_env && python sweep_far_start.py
cd far_start_env && python plots.py
```

## Method in short

- **Interaction** = one call to `env.step`. Resets, expert resets, exact evaluation, reward queries and demonstrations are free.
- **FILTER learner** (`learner.py`): with probability α a rollout starts in a state from the expert's state distribution, otherwise at s0. One stationary policy is trained. α = 0 is standard IRL, α = 1 always resets.
- **MMDP:** one policy per time step, learned backwards in time. Its cost is M·T(T+1)/2 interactions.
- **Metric:** gap to the optimal value J\*, computed by dynamic programming and divided by V_max (absolute gap on Cliff, where V_max = 0).
- **Statistics:** 20 seeds (0 to 19). Geometric mean with a bootstrap 95% interval on the tree, means with intervals plus medians and failed seeds elsewhere.

## Main findings

- **A1 (partially supported):** The proofs hold. On the tree, standard IRL needs about 2·10⁶ interactions at T = 16, and expert resets need about 850× fewer. The theory only guarantees a speedup beyond T\* = 36, but we see it much earlier. The sample bound is very loose (M\* ≤ 8 samples per step in practice).
- **A2 (partially supported):** Resets help when exploration is hard and mistakes are recoverable. The best α depends on the interaction budget. α = 1 learns fastest but stops at an error floor.
- **Beyond the paper:** On Cliff the T² error bound is tight. On DANTE, MMDP beats behavioral cloning only if the reward class is not closed under negation.

## Reference

Swamy, G., Wu, D., Choudhury, S., Bagnell, J. A., Wu, Z. S. (2023).
*Inverse Reinforcement Learning without Reinforcement Learning.* ICML.

## AI use

Parts of the code and of the report text were written or reformulated with Claude (Anthropic). All results and figures come from running the code in this repository.
