# HSMM and FFBS

## 1. Hidden Semi-Markov Model (HSMM)

### 1.1 Generative Process

An HSMM generates a sequence of observations $(x_1, x_2, \ldots, x_T)$ through the following process:

- for $r = 1, 2, \ldots$ (until total duration reaches $T$):
  - $s_r \sim p(s_r \mid s_{r-1})$ where $p(s_1 \mid s_0) := p(s_1)$
  - $d_r \sim p(d_r \mid s_r)$
  - for $\tau = t_r, t_r + 1, \ldots, t_r + d_r - 1$:
    - $x_\tau \sim p(x_\tau \mid s_r)$

where $t_r = \sum_{i=1}^{r-1} d_i + 1$ is the start time of segment $r$, $\sum_{i=1}^{0} := 0$.

The hidden states are never observed; only the observations $x_{1:T}$ are available.

> **Note:** Unlike HMM where self-transitions are allowed, HSMM explicitly models duration through $p(d_r \mid s_r)$.

### 1.2 Model Definition

Let $\{(s_r, d_r)\}_{r=1}^{R}$ denote the sequence of segments where $s_r$ is the state and $d_r$ is the duration of segment $r$, with $\sum_{r=1}^{R} d_r = T$. Let $x_{1:T} = (x_1, x_2, \ldots, x_T)$ denote the sequence of observations.

> **Notation:** The time-indexed state $z_t$ and segment-indexed state $s_r$ are related by: $z_t = s_r$ for $t \in [t_r, t_r + d_r - 1]$. Let $e_r := t_r + d_r - 1$ denote the end time of segment $r$.

An HSMM is defined by the following components:

1. **State Space**: $K$ hidden states indexed by $k = 1, 2, \ldots, K$

2. **Initial Distribution**: $\pi_k = P(s_1 = k)$ where $\sum_{k=1}^{K} \pi_k = 1$

3. **Transition Matrix**: A $K \times K$ matrix $A$ where $A_{jk} = P(s_{r+1} = k \mid s_r = j)$ for $j \neq k$, with $A_{kk} = 0$

4. **Duration Distribution**: $p_k(d) = P(d_r = d \mid s_r = k)$ for $d = 1, 2, \ldots, D_{\max}$

5. **Emission Model**: $B_k(x_t) = P(x_t \mid s_r = k)$, which can be discrete (e.g., categorical) or continuous (e.g., Gaussian)

**Joint Distribution:**

$$
\begin{align*}
P(s_{1:R}, d_{1:R}, x_{1:T})
    &= P(s_1) \cdot p_{s_1}(d_1) \cdot \prod_{\tau=1}^{d_1} B_{s_1}(x_\tau) \cdot \prod_{r=2}^{R} P(s_r \mid s_{r-1}) \cdot p_{s_r}(d_r) \cdot \prod_{\tau=t_r}^{t_r+d_r-1} B_{s_r}(x_\tau) \\
    &= \pi_{s_1} \cdot p_{s_1}(d_1) \cdot B_{s_1}(x_{1:d_1}) \cdot \prod_{r=2}^{R} A_{s_{r-1}, s_r} \cdot p_{s_r}(d_r) \cdot B_{s_r}(x_{t_r:t_r+d_r-1})
\end{align*}
$$

where $B_k(x_{a:b}) = \prod_{\tau=a}^{b} B_k(x_\tau)$ denotes the emission probability for a segment.

---

## 2. Inference Task: Sampling

Given an HSMM and observations $x_{1:T}$, we want to sample from the posterior distribution over segmentations:

$$\{(s_r, d_r)\}_{r=1}^{R} \sim p(s_{1:R}, d_{1:R} \mid x_{1:T})$$

**Computational Challenge:**

The segmentation space grows combinatorially with $T$. For each time step, we must consider all possible segment endings and durations up to $D_{\max}$. Direct enumeration is infeasible.

The Forward-Filtering Backward-Sampling (FFBS) algorithm solves this via dynamic programming in $O(TK^2 D_{\max})$ time.

---

## 3. Forward-Filtering Backward-Sampling (FFBS)

FFBS samples from the posterior $p(s_{1:R}, d_{1:R} \mid x_{1:T})$ in two steps:

1. **Forward filtering**: Compute filtering distributions for all segment endings
2. **Backward sampling**: Sample segments sequentially from $T$ back to $1$

### 3.1 Forward Filtering

The goal of forward filtering is to compute the probability of segment endings at each time. Define the forward variable $\alpha_t(k)$ as the joint probability:

$$\alpha_t(k) = P(x_{1:t}, s_r = k, e_r = t)$$

**Recursion:**

$$
\begin{align*}
\alpha_t(k) &= \pi_k \cdot p_k(t) \cdot B_k(x_{1:t}) \quad \text{for } t \leq D_{\max} \text{ (first segment)} \\
\alpha_t(k) &= \sum_{d=1}^{\min(t, D_{\max})} p_k(d) \cdot B_k(x_{t-d+1:t}) \cdot \sum_{j \neq k} \alpha_{t-d}(j) \cdot A_{jk} \quad (t = 2, \ldots, T)
\end{align*}
$$

**Derivation:**

The recursion follows from considering all possible durations $d$ for a segment ending at $t$ in state $k$:

$$
\begin{align*}
\alpha_t(k) &= P(x_{1:t}, s_r = k, e_r = t) \\
&= \sum_{d=1}^{\min(t, D_{\max})} P(x_{1:t}, s_r = k, d_r = d, e_r = t) \\
&= \sum_{d=1}^{\min(t, D_{\max})} \sum_{j \neq k} P(x_{1:t-d}, s_{r-1} = j, e_{r-1} = t-d) \cdot P(s_r = k \mid s_{r-1} = j) \cdot P(d_r = d \mid s_r = k) \cdot P(x_{t-d+1:t} \mid s_r = k) \\
&= \sum_{d=1}^{\min(t, D_{\max})} \sum_{j \neq k} \alpha_{t-d}(j) \cdot A_{jk} \cdot p_k(d) \cdot B_k(x_{t-d+1:t})
\end{align*}
$$

**Filtering distribution** (by normalizing $\alpha$):

$$P(s_r = k, e_r = t \mid x_{1:t}) = \frac{\alpha_t(k)}{\sum_{j=1}^{K} \alpha_t(j)}$$

### 3.2 Backward Sampling

The posterior factorizes as:

$$p(s_{1:R}, d_{1:R} \mid x_{1:T}) = p(s_R, d_R \mid x_{1:T}) \prod_{r=1}^{R-1} p(s_r, d_r \mid s_{r+1}, d_{r+1}, x_{1:T})$$

**Backward sampling distribution:**

Given that segment $r+1$ starts at time $t+1$ in state $j$, we sample the state $k$ and duration $d$ of segment $r$ ending at time $t$:

$$P(s_r = k, d_r = d \mid s_{r+1} = j, x_{1:T}) \propto \left[ \sum_{k' \neq k} \alpha_{t-d}(k') \cdot A_{k'k} \right] \cdot p_k(d) \cdot B_k(x_{t-d+1:t}) \cdot A_{kj}$$

For the first segment (when $t = d$):

$$P(s_1 = k, d_1 = d \mid s_2 = j, x_{1:T}) \propto \pi_k \cdot p_k(d) \cdot B_k(x_{1:d}) \cdot A_{kj}$$

**Intuition:** Given $s_{r+1} = j$, we weight each $(k, d)$ by:

- The forward probability $P(x_{1:t}, s_r = k, d_r = d, e_r = t)$
- The transition probability $A_{kj}$

### 3.3 Complete Algorithm

**Why Normalize?**

The algorithm normalizes $\alpha$ at each time step for two reasons:

1. **Numerical stability**: Without normalization, $\alpha_t(k)$ decays exponentially as $t$ increases, eventually underflowing to zero.

2. **Obtain filtering distribution**: After normalization, $\alpha_t(k)$ directly represents $P(s_r = k, e_r = t \mid x_{1:t})$, which is exactly what we need for backward sampling.

**Input:**

- Observations $x_{1:T}$
- Initial distribution $\pi$
- Transition matrix $A$
- Duration distribution $p$
- Emission model $B$
- Maximum duration $D_{\max}$

**Output:**

- Sampled segmentation $\{(s_r, d_r)\}_{r=1}^{R}$

**Procedure:**

```
FORWARD FILTERING:
    # Compute cumulative emission probabilities
    for k = 1 to K:
        for t = 1 to T:
            for d = 1 to min(t, D_max):
                B_cum[k][t][d] = product(B[k](x[τ]) for τ = t-d+1 to t)

    # Initialization and recursion
    for t = 1 to T:
        for k = 1 to K:
            α[t][k] = 0
            for d = 1 to min(t, D_max):
                if t == d:
                    # First segment
                    α[t][k] += π[k] * p[k](d) * B_cum[k][t][d]
                else:
                    # Subsequent segments
                    trans_sum = sum(α[t-d][j] * A[j][k] for j ≠ k)
                    α[t][k] += p[k](d) * B_cum[k][t][d] * trans_sum

        # Normalize
        c[t] = sum(α[t])
        for k = 1 to K:
            α[t][k] = α[t][k] / c[t]

BACKWARD SAMPLING:
    segments = []
    t = T

    while t > 0:
        # Compute weights for (state, duration) pairs
        for k = 1 to K:
            for d = 1 to min(t, D_max):
                if t == d:
                    contrib = π[k] * p[k](d) * B_cum[k][t][d]
                else:
                    contrib = sum(α[t-d][j] * A[j][k] for j ≠ k) * p[k](d) * B_cum[k][t][d]

                if segments is empty:
                    w[k][d] = contrib
                else:
                    j_next = segments[0].state
                    w[k][d] = contrib * A[k][j_next]

        # Normalize and sample
        w = w / sum(w)
        (k*, d*) ~ Categorical(w)

        # Record segment
        segments.prepend((k*, d*))
        t = t - d*

    return segments
```

### 3.4 Computational Complexity

- **Forward Filtering:** $O(TK^2 D_{\max})$ time, $O(TK)$ space
- **Backward Sampling:** $O(TK D_{\max})$ time, $O(R)$ space for segments
- **Total:** $O(TK^2 D_{\max})$ time, $O(TK)$ space

---

## 4. References

1. Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. _Proceedings of the IEEE_, 77(2), 257-286.

2. Yu, S. Z. (2010). Hidden semi-Markov models. _Artificial Intelligence_, 174(2), 215-243.

3. Murphy, K. P. (2002). Hidden semi-Markov models (HSMMs). _Technical report_, MIT.

4. Johnson, M. J., & Willsky, A. S. (2013). Bayesian nonparametric hidden semi-Markov models. _Journal of Machine Learning Research_, 14, 673-701.

5. Yu, S. Z., & Kobayashi, H. (2003). An efficient forward-backward algorithm for an explicit-duration hidden Markov model. _IEEE Signal Processing Letters_, 10(1), 11-14.
