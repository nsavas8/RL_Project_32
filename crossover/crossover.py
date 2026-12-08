"""
Crossover between the IRL lower bound and the MMDP upper bound (Section 4.7).

On the worst-case tree (depth T, |A| actions per node, one rewarding leaf):

  IRL  lower bound  L(T) = (1 - delta) * T * |A|^T
       -> IRL needs AT LEAST this many environment interactions

  MMDP upper bound  U(T) = c * 4 * T^6 * |A|^2 * (2T log|A| + log(T/delta))
       -> MMDP needs AT MOST this many environment interactions
       (c = hidden constant of Lemma 3.2, set to 1 by default)

Case A (L > U): MMDP is provably cheaper.
Case B (L <= U): the bounds cannot decide.
The crossover T* is the first horizon where L > U.
"""
import math


def L(T, A, delta):
    """IRL lower bound: (1-delta)|A|^T episodes x T interactions each."""
    return (1 - delta) * T * A**T


def U(T, A, delta, c=1.0):
    """MMDP upper bound with tree values V_max = 1, |Pi| = |F_r| = |A|^T."""
    log_term = 2 * T * math.log(A) + math.log(T / delta)  # log(T|Pi||F_r|/delta)
    return c * 4 * T**6 * A**2 * log_term


def crossover(A, delta, c=1.0, T_max=500):
    """First horizon T with L(T) > U(T)."""
    for T in range(1, T_max + 1):
        if L(T, A, delta) > U(T, A, delta, c):
            return T
    return None


if __name__ == "__main__":
    A, delta = 2, 0.1

    # Walk through the horizons around the crossover
    print(f"|A| = {A}, delta = {delta}, c = 1")
    print(f"{'T':>4} {'L(T) IRL lower':>16} {'U(T) MMDP upper':>17} {'r = L/U':>9}  case")
    for T in [3, 8, 9, 20, 34, 35, 36, 37, 40]:
        l, u = L(T, A, delta), U(T, A, delta)
        case = "A: MMDP provably cheaper" if l > u else "B: bounds cannot decide"
        print(f"{T:>4} {l:>16.3e} {u:>17.3e} {l/u:>9.2e}  {case}")

    T_star = crossover(A, delta)
    print(f"\nCrossover T* = {T_star}")

    # Once r = L/U rises every step it cannot cross back:
    #    r grows whenever (1 + 1/T)^6 < |A|
    T_mono = next(T for T in range(1, 100) if (1 + 1 / T) ** 6 < A)
    print(f"r rises at every step from T = {T_mono} on, so no crossing back")

    # More actions -> earlier crossover
    print("\nT* for other numbers of actions (delta = 0.1):")
    print("  |A|: " + " ".join(f"{a:>3}" for a in range(2, 11)))
    print("  T* : " + " ".join(f"{crossover(a, delta):>3}" for a in range(2, 11)))

    # Robustness to the hidden constant c in Lemma 3.2
    print("\nRobustness to the hidden constant c (|A| = 2):")
    for c in [0.25, 1, 4, 16, 1000]:
        print(f"  c = {c:>6}:  T* = {crossover(A, delta, c)}")

    try:
        import matplotlib.pyplot as plt

        Ts = range(1, 71)
        plt.semilogy(Ts, [L(T, A, delta) for T in Ts], label="IRL lower bound L(T)")
        plt.semilogy(Ts, [U(T, A, delta) for T in Ts], label="MMDP upper bound U(T)")
        plt.axvspan(1, T_star, color="grey", alpha=0.15, label="bounds cannot decide")
        plt.axvline(T_star, ls="--", color="grey")
        plt.text(T_star + 1, 10, f"T* = {T_star}")
        plt.xlabel("horizon T")
        plt.ylabel("environment interactions (log scale)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("\n(install matplotlib to see the plot)")