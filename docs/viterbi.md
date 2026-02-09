# Viterbi Algorithm

## 1. Problem Setting

### 1.1 HMM Recap

An HMM defines a joint distribution over hidden states $z_{1:T}$ and observations $x_{1:T}$ (see [hmm.md](hmm.md) for details):

$$
p(z_{1:T}, x_{1:T}) = \pi_{z_1} \cdot \prod_{t=2}^{T} A_{z_{t-1}, z_t} \cdot \prod_{t=1}^{T} B_{z_t}(x_t)
$$

where $\pi$ is the initial distribution, $A$ is the $K \times K$ transition matrix, and $B_k(x_t) = p(x_t \mid z_t = k)$ is the emission model.

### 1.2 Inference Task

Given observations $x_{1:T}$, we want to find the **most likely** state sequence:

$$z_{1:T}^* = \arg\max_{z_{1:T}} p(z_{1:T} \mid x_{1:T})$$

Since $p(z_{1:T} \mid x_{1:T}) = p(z_{1:T}, x_{1:T}) / p(x_{1:T})$ and $p(x_{1:T})$ does not depend on $z_{1:T}$, this is equivalent to:

$$z_{1:T}^* = \arg\max_{z_{1:T}} p(z_{1:T}, x_{1:T})$$

**Computational Challenge:**

The state sequence $z_{1:T}$ has $K^T$ possible configurations. Direct enumeration is infeasible. The Viterbi algorithm solves this via dynamic programming in $O(TK^2)$ time.

---

## 2. Viterbi Algorithm

### 2.1 Forward Pass (Max-Product)

Define the Viterbi variable $\delta_t(k)$ as the maximum joint probability over all partial state sequences ending in state $k$ at time $t$:

$$\delta_t(k) = \max_{z_{1:t-1}} p(z_{1:t-1}, z_t = k, x_{1:t})$$

**Recursion:**

$$
\begin{align*}
\delta_1(k) &= \pi_k B_k(x_1) \\
\delta_t(k) &= B_k(x_t) \max_{j=1}^{K} \left[ \delta_{t-1}(j) \cdot A_{jk} \right] \quad (t = 2, \ldots, T)
\end{align*}
$$

**Derivation:**

The recursion follows from splitting the maximization over $z_{1:t-1}$ into $z_{t-1}$ and $z_{1:t-2}$:

$$
\begin{align*}
\delta_t(k)
&= \max_{z_{1:t-1}} p(z_{1:t-1}, z_t = k, x_{1:t}) \\
&= \max_{z_{t-1}} \max_{z_{1:t-2}} p(z_{1:t-2}, z_{t-1}, z_t = k, x_{1:t}) \\
&= \max_{z_{t-1}} \max_{z_{1:t-2}} \left[ p(z_{1:t-2}, z_{t-1}, x_{1:t-1}) \cdot p(z_t = k \mid z_{t-1}) \cdot p(x_t \mid z_t = k) \right] \\
&= \max_{z_{t-1}} \left[ \left( \max_{z_{1:t-2}} p(z_{1:t-2}, z_{t-1}, x_{1:t-1}) \right) \cdot A_{z_{t-1}, k} \cdot B_k(x_t) \right] \\
&= B_k(x_t) \max_{j=1}^{K} \left[ \delta_{t-1}(j) \cdot A_{jk} \right]
\end{align*}
$$

The third line uses the conditional independence structure of the HMM:

- $p(z_t = k \mid z_{t-1}) = A_{z_{t-1}, k}$ (Markov property)
- $p(x_t \mid z_t = k) = B_k(x_t)$ (observation depends only on current state)

The fourth line uses the fact that $A_{z_{t-1}, k}$ and $B_k(x_t)$ do not depend on $z_{1:t-2}$, so the inner $\max$ applies only to $p(z_{1:t-2}, z_{t-1}, x_{1:t-1})$, which equals $\delta_{t-1}(z_{t-1})$ by definition.

### 2.2 Backtracking Pointer

To recover the optimal state sequence, we store backtracking pointers:

$$\psi_t(k) = \arg\max_{j=1}^{K} \left[ \delta_{t-1}(j) \cdot A_{jk} \right] \quad (t = 2, \ldots, T)$$

The pointer $\psi_t(k)$ records the state at time $t-1$ that maximizes the path probability when transitioning to state $k$ at time $t$.

### 2.3 Termination and Backtracking

**Termination:** The optimal final state is:

$$z_T^* = \arg\max_{k=1}^{K} \delta_T(k)$$

The maximum joint probability is:

$$p^* = \max_{k=1}^{K} \delta_T(k) = p(z_{1:T}^*, x_{1:T})$$

**Backtracking:** The optimal state sequence is recovered by following the pointers backward:

$$z_t^* = \psi_{t+1}(z_{t+1}^*) \quad (t = T-1, T-2, \ldots, 1)$$

### 2.4 Log-Space Formulation

In practice, $\delta_t(k)$ decays exponentially with $T$, leading to numerical underflow. Working in log-space resolves this.

Define $\bar{\delta}_t(k) = \log \delta_t(k)$:

$$
\begin{align*}
\bar{\delta}_1(k) &= \log \pi_k + \log B_k(x_1) \\
\bar{\delta}_t(k) &= \log B_k(x_t) + \max_{j=1}^{K} \left[ \bar{\delta}_{t-1}(j) + \log A_{jk} \right] \quad (t = 2, \ldots, T)
\end{align*}
$$

The backtracking pointers remain the same:

$$\psi_t(k) = \arg\max_{j=1}^{K} \left[ \bar{\delta}_{t-1}(j) + \log A_{jk} \right]$$

> **Note:** Unlike the forward algorithm used in FFBS, the Viterbi algorithm does **not** require the log-sum-exp trick. The $\max$ operation is numerically stable, making the log-space formulation straightforward.

---

## 3. Complete Algorithm

**Input:**

- Observations $x_{1:T}$
- Initial distribution $\pi$
- Transition matrix $A$
- Emission model $B$

**Output:**

- Optimal state sequence $z_{1:T}^*$
- Log-probability $\log p^*$

**Procedure:**

```
FORWARD PASS (Log-Space):
    # Initialization
    for k = 1 to K:
        δ[1][k] = log(π[k]) + log(B[k](x[1]))

    # Recursion
    for t = 2 to T:
        for k = 1 to K:
            # Find the best predecessor state
            best_val = -∞
            best_j = -1
            for j = 1 to K:
                val = δ[t-1][j] + log(A[j][k])
                if val > best_val:
                    best_val = val
                    best_j = j

            δ[t][k] = log(B[k](x[t])) + best_val
            ψ[t][k] = best_j

BACKTRACKING:
    # Find the best final state
    z*[T] = argmax(δ[T][1], δ[T][2], ..., δ[T][K])
    log_p* = δ[T][z*[T]]

    # Trace back
    for t = T-1 down to 1:
        z*[t] = ψ[t+1][z*[t+1]]

    return z*[1:T], log_p*
```

---

## 4. Computational Complexity

- **Forward Pass:** $O(TK^2)$ time, $O(TK)$ space (for $\delta$ and $\psi$)
- **Backtracking:** $O(T)$ time, $O(T)$ space (for the optimal path)
- **Total:** $O(TK^2)$ time, $O(TK)$ space

The time and space complexity are identical to the forward pass of FFBS. The backtracking step is cheaper than backward sampling since it is deterministic ($O(T)$ vs $O(TK)$).

---

## 5. References

1. Viterbi, A. (1967). Error bounds for convolutional codes and an asymptotically optimum decoding algorithm. _IEEE Transactions on Information Theory_, 13(2), 260-269.

2. Forney, G. D. (1973). The Viterbi algorithm. _Proceedings of the IEEE_, 61(3), 268-278.

3. Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. _Proceedings of the IEEE_, 77(2), 257-286.

4. Bishop, C. M. (2006). _Pattern Recognition and Machine Learning_. Springer. Chapter 13.

5. Murphy, K. P. (2012). _Machine Learning: A Probabilistic Perspective_. MIT Press. Chapter 17.

---

## Appendix: Viterbi vs FFBS

FFBS (see [hmm.md](hmm.md)) and the Viterbi algorithm solve **different inference tasks** on the same HMM, but share an almost identical algorithmic structure. The difference reduces to a single operation: $\sum$ vs $\max$.

**Forward pass comparison:**

Both algorithms define a forward variable that satisfies a recursion over time. The only difference is the aggregation operator over the previous state $j$:

| | FFBS (Forward Filtering) | Viterbi |
|---|---|---|
| **Forward variable** | $\alpha_t(k) = p(x_{1:t}, z_t = k)$ | $\delta_t(k) = \max_{z_{1:t-1}} p(z_{1:t-1}, z_t = k, x_{1:t})$ |
| **Meaning** | Total probability of **all** paths ending in $k$ | Probability of the **best** path ending in $k$ |
| **Recursion** | $\alpha_t(k) = B_k(x_t) \displaystyle\sum_{j=1}^{K} \alpha_{t-1}(j) A_{jk}$ | $\delta_t(k) = B_k(x_t) \displaystyle\max_{j=1}^{K} \left[ \delta_{t-1}(j) \cdot A_{jk} \right]$ |
| **Operator** | $\sum$ (marginalization) | $\max$ (optimization) |

**Why this difference matters:**

- $\sum$ computes the **marginal** probability $p(z_t = k \mid x_{1:t})$ by summing over all possible histories $z_{1:t-1}$. This is needed for sampling, because we need the full distribution over states.
- $\max$ computes the probability of the **single best** history $z_{1:t-1}^*$ leading to $z_t = k$. This is needed for MAP inference, because we only care about the optimal path.

**Backward pass comparison:**

| | FFBS (Backward Sampling) | Viterbi (Backtracking) |
|---|---|---|
| **Task** | Sample $z_t$ from $p(z_t \mid z_{t+1}, x_{1:T})$ | Set $z_t^* = \psi_{t+1}(z_{t+1}^*)$ |
| **Nature** | Stochastic (randomized) | Deterministic |
| **Complexity** | $O(TK)$ | $O(T)$ |

FFBS requires backward **sampling** because $\sum$ distributes probability mass across all predecessors — there is no single winner, so we must sample from the full conditional distribution. Viterbi uses deterministic **backtracking** because $\max$ selects a unique winner at each step, which is recorded in the pointer $\psi_t(k)$.

**When to use which:**

- **Viterbi**: When you need a single best explanation of the observations (e.g., speech recognition decoding, sequence labeling).
- **FFBS**: When you need to characterize uncertainty over state sequences (e.g., Bayesian inference, Gibbs sampling for parameter estimation).

> **Note:** The most likely **sequence** (Viterbi) is not the same as the sequence of most likely **individual states** (marginal MAP). For example, Viterbi may avoid a state sequence that is globally inconsistent with the transition matrix, even if each individual state has high marginal probability.
