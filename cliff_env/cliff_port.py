import numpy as np

class CliffEnv:
    # stores params and numbers of the states
    def __init__(self, T=50, p_tremble=0.05, seed=0):
        assert T >= 2 and 0 <= p_tremble <= 1
        self.T, self.nA, self.p = T, 2, p_tremble
        self.nS = T + 1
        self.SX = T
        self.s0 = 0

        self.nxt = np.zeros((T + 1, 2), int)
        for s in range(T):
            self.nxt[s, 0] = min(s + 1, T - 1) 
            self.nxt[s, 1] = self.SX
        self.nxt[self.SX] = self.SX

        self.r = np.zeros((T + 1, 2))
        self.r[:, 1] -= 1.0
        self.r[self.SX, :] -= 1.0
        
        self.rng = np.random.default_rng(seed)
        self.n_interactions = 0
        self.s, self.t = self.s0, 0 



    # puts you back to s0 and t=0 (normal start, doesn't count as interaction)
    def reset(self):
        self.s, self.t = self.s0, 0
        return self.s

    # jumps to any state at time t -> expert reset (doesn't count as interaction)
    def reset_to(self, s, t):
        self.s, self.t = s, t 
        return self.s

    # replace action by random action (tremble) with probability p
    def step(self, a):
        if self.rng.random() < self.p:
            a = self.rng.integers(self.nA)
        s_next = self.nxt[self.s, a]
        r = self.r[self.s, a]
        self.s, self.t = s_next, self.t + 1
        self.n_interactions += 1
        return s_next, r, self.t >= self.T

    # expert's state at time t
    def expert_state(self, t):
        return t

    def expert_policy(self):
        pi = np.zeros((self.nS, self.nA))
        pi[:, 0] = 1.0
        return pi

    # set of states the expert visits
    def expert_support(self):
        return set(range(self.T))

    def evaluate(self, pi, p_tremble=None):
        p = self.p if p_tremble is None else p_tremble
        eff = (1-p) * pi + p / self.nA
        if not hasattr(self, "_P"):
            self._P = np.zeros((self.nS, self.nA, self.nS))
            for s in range(self.nS):
                for a in range(self.nA):
                    self._P[s, a, self.nxt[s, a]] = 1.0
        P = self._P
        d = np.zeros(self.nS)
        d[self.s0] = 1.0
        J = 0.0
        for _ in range(self.T):
            J += (d[:, None] * eff * self.r).sum()
            d = np.einsum("s,sa,san->n", d, eff, P)
            
        return J

if __name__ == "__main__":
    env = CliffEnv(T=10)
    print(env.evaluate(env.expert_policy()))