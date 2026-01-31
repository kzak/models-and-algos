# HMM and FFBS

## 1. Hidden Markov Model (HMM)

### 1.1 Generative Process

An HMM generates a sequence of observations $(x_1, x_2, \ldots, x_T)$ through the following process:

- for $t = 1, 2, \ldots, T$:
  - $z_t \sim p(z_t \mid z_{t-1})$ where $p(z_1 \mid z_0) := p(z_1)$
  - $x_t \sim p(x_t \mid z_t)$

The hidden states $z_{1:T}$ are never observed; only the observations $x_{1:T}$ are available.

> **Note:** $P(A)$ denotes the probability of event $A$, while $p(x)$ denotes probability density/mass functions.

### 1.2 Model Definition

Let $z_{1:T} = (z_1, z_2, \ldots, z_T)$ denote the sequence of hidden states and $x_{1:T} = (x_1, x_2, \ldots, x_T)$ denote the sequence of observations. An HMM is defined by the following components:

1. **State Space**: $K$ hidden states indexed by $k = 1, 2, \ldots, K$

2. **Initial Distribution**: $\pi_k = p(z_1 = k)$ where $\sum_{k=1}^{K} \pi_k = 1$

3. **Transition Matrix**: A $K \times K$ matrix $A$ where $A_{jk} = p(z_t = k \mid z_{t-1} = j)$ with $\sum_{k=1}^{K} A_{jk} = 1$

4. **Emission Model**: $B_k(x_t) = p(x_t \mid z_t = k)$, which can be discrete (e.g., categorical) or continuous (e.g., Gaussian)

**Joint Distribution:**

$$
\begin{align*}
p(z_{1:T}, x_{1:T})
    &= p(z_1) \prod_{t=2}^{T} p(z_t \mid z_{t-1}) \prod_{t=1}^{T} p(x_t \mid z_t) \\
    &= \pi_{z_1} \cdot \prod_{t=2}^{T} A_{z_{t-1}, z_t} \cdot \prod_{t=1}^{T} B_{z_t}(x_t)
\end{align*}
$$

---

## 2. Inference Task: Sampling

Given an HMM and observations $x_{1:T}$, we want to sample from the posterior distribution over hidden states:

$$z_{1:T} \sim p(z_{1:T} \mid x_{1:T})$$

**Computational Challenge:**

The state sequence $z_{1:T}$ has $K^T$ possible configurations. For $K = 10$ and $T = 100$, this is $10^{100}$ — direct enumeration is infeasible.

The Forward-Filtering Backward-Sampling (FFBS) algorithm solves this via dynamic programming in $O(TK^2)$ time.

---

## 3. Forward-Filtering Backward-Sampling (FFBS)

FFBS samples from the posterior $p(z_{1:T} \mid x_{1:T})$ in two steps:

1. **Forward filtering**: Compute filtering distributions $p(z_t \mid x_{1:t})$ for all $t$
2. **Backward sampling**: Sample $z_T, z_{T-1}, \ldots, z_1$ sequentially

### 3.1 Forward Filtering

The goal of forward filtering is to compute the **filtering distribution** $p(z_t \mid x_{1:t})$ for all $t$. This distribution represents the probability of being in each state given observations up to time $t$.

To compute this efficiently, we define the forward variable $\alpha_t(k)$ as the joint probability:

$$\alpha_t(k) = p(x_{1:t}, z_t = k)$$

**Recursion:**

$$
\begin{align*}
\alpha_1(k) &= \pi_k B_k(x_1) \\
\alpha_t(k) &= B_k(x_t) \sum_{j=1}^{K} \alpha_{t-1}(j) A_{jk} \quad (t = 2, \ldots, T)
\end{align*}
$$

**Derivation:**

The recursion follows from marginalizing over the previous state $z_{t-1}$:

$$
\begin{align*}
\alpha_t(k) &= p(x_{1:t}, z_t = k) \\
&= \sum_{j=1}^{K} p(x_{1:t}, z_{t-1} = j, z_t = k) \\
&= \sum_{j=1}^{K} p(x_{1:t-1}, z_{t-1} = j) \cdot p(z_t = k \mid z_{t-1} = j) \cdot p(x_t \mid z_t = k) \\
&= \sum_{j=1}^{K} \alpha_{t-1}(j) \cdot A_{jk} \cdot B_k(x_t) \\
&= B_k(x_t) \sum_{j=1}^{K} \alpha_{t-1}(j) A_{jk}
\end{align*}
$$

The third line uses the conditional independence structure of the HMM:

- $p(x_{1:t-1}, z_{t-1} = j) = \alpha_{t-1}(j)$ by definition
- $p(z_t = k \mid z_{t-1} = j) = A_{jk}$ (Markov property)
- $p(x_t \mid z_t = k) = B_k(x_t)$ (observation depends only on current state)

**Filtering distribution** (by normalizing $\alpha$):

$$p(z_t = k \mid x_{1:t}) = \frac{\alpha_t(k)}{\sum_{j=1}^{K} \alpha_t(j)}$$

### 3.2 Backward Sampling

The posterior factorizes as:

$$p(z_{1:T} \mid x_{1:T}) = p(z_T \mid x_{1:T}) \prod_{t=1}^{T-1} p(z_t \mid z_{t+1}, x_{1:T})$$

**Backward sampling distribution:**

$$p(z_t = k \mid z_{t+1} = j, x_{1:T}) = \frac{\alpha_t(k) A_{kj}}{\sum_{k'=1}^{K} \alpha_t(k') A_{k'j}}$$

**Derivation:**

Using Bayes' rule and the Markov property:

$$
\begin{align*}
p(z_t = k \mid z_{t+1} = j, x_{1:T})
&= \frac{p(z_t = k, z_{t+1} = j, x_{1:T})}{p(z_{t+1} = j, x_{1:T})} \\
&= \frac{p(z_t = k, z_{t+1} = j, x_{1:t}, x_{t+1:T})}{p(z_{t+1} = j, x_{1:T})}
\end{align*}
$$

The numerator factorizes as:

$$
\begin{align*}
&p(z_t = k, z_{t+1} = j, x_{1:t}, x_{t+1:T}) \\
&= p(x_{1:t}, z_t = k) \cdot p(z_{t+1} = j \mid z_t = k) \cdot p(x_{t+1:T} \mid z_{t+1} = j) \\
&= \alpha_t(k) \cdot A_{kj} \cdot p(x_{t+1:T} \mid z_{t+1} = j)
\end{align*}
$$

The denominator is obtained by summing the numerator over $k$:

$$
\begin{align*}
p(z_{t+1} = j, x_{1:T})
&= \sum_{k'} p(z_t = k', z_{t+1} = j, x_{1:T}) \\
&= \sum_{k'} \alpha_t(k') \cdot A_{k'j} \cdot p(x_{t+1:T} \mid z_{t+1} = j) \\
&= p(x_{t+1:T} \mid z_{t+1} = j) \sum_{k'} \alpha_t(k') A_{k'j}
\end{align*}
$$

Taking the ratio, $p(x_{t+1:T} \mid z_{t+1} = j)$ cancels:

$$p(z_t = k \mid z_{t+1} = j, x_{1:T}) = \frac{\alpha_t(k) \cdot A_{kj} \cdot \cancel{p(x_{t+1:T} \mid z_{t+1} = j)}}{\cancel{p(x_{t+1:T} \mid z_{t+1} = j)} \sum_{k'} \alpha_t(k') A_{k'j}} = \frac{\alpha_t(k) A_{kj}}{\sum_{k'=1}^{K} \alpha_t(k') A_{k'j}}$$

**Intuition:** Given the next state $z_{t+1} = j$, we weight each possible current state $k$ by:

- $\alpha_t(k)$: how likely we are in state $k$ given past observations
- $A_{kj}$: how likely we transition from $k$ to $j$

### 3.3 Complete Algorithm

**Why Normalize?**

The algorithm normalizes $\alpha$ at each time step for two reasons:

1. **Numerical stability**: Without normalization, $\alpha_t(k) = p(x_{1:t}, z_t = k)$ decays exponentially as $t$ increases, eventually underflowing to zero.

2. **Obtain filtering distribution**: After normalization, $\alpha_t(k)$ directly represents $p(z_t = k \mid x_{1:t})$, which is exactly what we need for backward sampling.

The normalization constants $c_t = \sum_k \alpha_t(k) = p(x_t \mid x_{1:t-1})$ are the predictive likelihoods. Their product gives the marginal likelihood: $p(x_{1:T}) = \prod_{t=1}^{T} c_t$.

**Input:**

- Observations $x_{1:T}$
- Initial distribution $\pi$
- Transition matrix $A$
- Emission model $B$

**Output:**

- Sampled state sequence $z_{1:T}$

**Procedure:**

```
FORWARD FILTERING:
    # Initialization
    for k = 1 to K:
        α[1][k] = π[k] * B[k](x[1])

    # Normalize
    c[1] = sum(α[1])
    for k = 1 to K:
        α[1][k] = α[1][k] / c[1]

    # Recursion
    for t = 2 to T:
        for k = 1 to K:
            α[t][k] = B[k](x[t]) * sum(α[t-1][j] * A[j][k] for j = 1 to K)

        # Normalize
        c[t] = sum(α[t])
        for k = 1 to K:
            α[t][k] = α[t][k] / c[t]

BACKWARD SAMPLING:
    # Sample z[T] from filtering distribution at T
    z[T] ~ Categorical(α[T][1], α[T][2], ..., α[T][K])

    # Sample backward
    for t = T-1 down to 1:
        # Compute backward sampling weights
        for k = 1 to K:
            w[k] = α[t][k] * A[k][z[t+1]]

        # Normalize
        w = w / sum(w)

        # Sample
        z[t] ~ Categorical(w[1], w[2], ..., w[K])

    return z[1:T]
```

### 3.4 Computational Complexity

- **Forward Filtering:** $O(TK^2)$ time, $O(TK)$ space
- **Backward Sampling:** $O(TK)$ time, $O(T)$ space for the sample
- **Total:** $O(TK^2)$ time, $O(TK)$ space

---

## 4. Numerical Stability

For long sequences, $\alpha_t(k)$ underflows to zero. Work in **log-space** instead.

### 4.1 Log-Space Forward Recursion

$$\log \alpha_t(k) = \log B_k(x_t) + \log \sum_{j=1}^{K} \exp\bigl(\log \alpha_{t-1}(j) + \log A_{jk}\bigr)$$

### 4.2 The Log-Sum-Exp Trick

Computing $\log \sum_j \exp(a_j)$ naively overflows/underflows. Factor out the maximum $m = \max_j a_j$:

$$\log \sum_{j=1}^{n} \exp(a_j) = m + \log \sum_{j=1}^{n} \exp(a_j - m)$$

This ensures $\exp(a_j - m) \in (0, 1]$, avoiding overflow, and the sum $\geq 1$, avoiding underflow.

---

## 5. References

1. Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. _Proceedings of the IEEE_, 77(2), 257-286.

2. Bishop, C. M. (2006). _Pattern Recognition and Machine Learning_. Springer. Chapter 13.

3. Murphy, K. P. (2012). _Machine Learning: A Probabilistic Perspective_. MIT Press. Chapter 17.

4. Scott, S. L. (2002). Bayesian methods for hidden Markov models: Recursive computing in the 21st century. _Journal of the American Statistical Association_, 97(457), 337-351.

5. Frühwirth-Schnatter, S. (2006). _Finite Mixture and Markov Switching Models_. Springer.
