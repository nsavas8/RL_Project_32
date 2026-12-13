# [Re] Inverse Reinforcement Learning without Reinforcement Learning

Reproducibility study of Swamy et al. (2023), *Inverse Reinforcement Learning without Reinforcement Learning* (ICML).
University of Zurich, Reinforcement Learning, Autumn Semester 2026, Project 32 (TA: Elias Müller).

**Authors:** Manasi Agarwal, Nina Jael Savas, Hannah Beuther, Jana Graf

**Question:** Can IRL be cheaper if the learner restarts in expert states?
We test two claims of the paper:

- **A1:** Expert resets make IRL exponentially cheaper in the horizon T.
- **A2:** The reset probability α trades efficiency against compounding errors.

## Setup

```bash
git clone https://github.com/nsavas8/RL_Project_32.git
cd RL_Project_32
pip install numpy scipy pandas matplotlib cvxpy   # check: see requirements.txt
```

Python 3.10+ is recommended. `cvxpy` is only needed for the exact tabular games (`mmdp_tabular.py`).

## Running the experiments

Run each script from inside its own folder (not with `python -I`).
The commands below use the script names from our code. <!-- check: file names -->

```bash
# Tree: cost vs. horizon, bounds, crossover T*
cd tree_env      && python tree_port.py
cd crossover     && python tree_port.py            # prints T* = 36

# DANTE: error vs. horizon (20 seeds), BC vs. MMDP
cd dante_env     && python dante_sweep.py

# Cliff: sampled sweep and exact games
cd cliff_env     && python cliff_sweep.py          # ~35 s
cd cliff_env     && python mmdp_tabular.py         # exact solutions

# Far-start: controlled test and main sweep
cd far_start_env && python sweep_far_start.py
```

Each sweep uses seeds 0–19 and writes `raw_runs.csv`, `summary.csv` and the plots into a `results_*` folder.

## Method in short

- **Interaction** = one call to `env.step`. Resets, exact evaluation, reward queries and demonstrations are free.
- **FILTER learner** (`learner.py`): with probability α the rollout starts in a state from the expert's state distribution, otherwise at s0. One stationary policy is trained. α=0 is standard IRL, α=1 is always reset.
- **MMDP:** one policy per time step, learned backwards in time. It costs M·T(T+1)/2 interactions.
- **Metric:** the gap to the optimal value J\*, computed by dynamic programming. Statistics: geometric mean with a bootstrap CI (tree), mean and median over 20 seeds (others).
- **Environments:** `envs.py` contains the shared environments, including the far-start MDP.

## Main findings

- **A1 (partially supported):** The proofs hold. On the tree, standard IRL needs about 2×10⁶ interactions at T=16, and expert resets need about 850× fewer. The theory only guarantees a speedup beyond T\* = 36, but we see it much earlier. The sample bound is very loose (M\* ≤ 8 samples per step in practice).
- **A2 (partially supported):** Resets help when exploration is hard and mistakes are recoverable. The best α depends on the interaction budget. α=1 learns fastest but plateaus at a gap floor.
- **Beyond the paper:** On Cliff the T² error bound is tight. On DANTE, MMDP beats behavioral cloning only if the reward class is not closed under negation.

## Reference

Swamy, G., Wu, D., Choudhury, S., Bagnell, J. A., Wu, Z. S. (2023).
*Inverse Reinforcement Learning without Reinforcement Learning.* ICML.

## AI use

Parts of the code were written with Claude (Anthropic). All results and figures come from running the code in this repository.
