# Hidden Markov Model (HMM) and FFBS Algorithm

## Table of Contents

1. [Hidden Markov Model (HMM)](#1-hidden-markov-model-hmm)
2. [Forward-Backward Algorithm](#2-forward-backward-algorithm)
3. [Forward-Filtering Backward-Sampling (FFBS)](#3-forward-filtering-backward-sampling-ffbs)
4. [References](#4-references)

---

## 1. Hidden Markov Model (HMM)

### 1.1 Overview

A Hidden Markov Model (HMM) is a statistical model that represents a system which transitions between hidden (unobservable) states over time. The key assumption is that the system follows the Markov property: the future state depends only on the current state, not on the history of past states.

**Applications:**
- Speech recognition
- Natural language processing (POS tagging, named entity recognition)
- Bioinformatics (gene prediction, protein structure)
- Financial time series analysis (regime switching models)
- Signal processing

### 1.2 Model Components

An HMM consists of the following components:

1. **State Space**: A finite set of $K$ hidden states
   $$\mathcal{S} = \{1, 2, \ldots, K\}$$

2. **Initial Distribution**: The probability distribution over initial states
   $$\pi_k = P(z_1 = k), \quad k \in \mathcal{S}$$
   where $\sum_{k=1}^{K} \pi_k = 1$

3. **Transition Probability Matrix**: A $K \times K$ matrix $A$ where
   $$A_{jk} = P(z_t = k \mid z_{t-1} = j)$$
   with the constraint $\sum_{k=1}^{K} A_{jk} = 1$ for all $j$

4. **Emission (Observation) Model**: The probability of observing $x_t$ given state $z_t$
   $$B_k(x_t) = P(x_t \mid z_t = k)$$
   This can be discrete (categorical) or continuous (e.g., Gaussian)

### 1.3 Mathematical Definition

Let $z_{1:T} = (z_1, z_2, \ldots, z_T)$ denote the sequence of hidden states and $x_{1:T} = (x_1, x_2, \ldots, x_T)$ denote the sequence of observations.

**State Transition:**
$$P(z_t \mid z_{t-1}) = A_{z_{t-1}, z_t}$$

**Observation Generation:**
$$P(x_t \mid z_t) = B_{z_t}(x_t)$$

**Joint Distribution:**

The joint probability of states and observations factorizes as:

$$P(z_{1:T}, x_{1:T}) = P(z_1) \prod_{t=2}^{T} P(z_t \mid z_{t-1}) \prod_{t=1}^{T} P(x_t \mid z_t)$$

Expanding this explicitly:

$$P(z_{1:T}, x_{1:T}) = \pi_{z_1} \cdot \prod_{t=2}^{T} A_{z_{t-1}, z_t} \cdot \prod_{t=1}^{T} B_{z_t}(x_t)$$

**Derivation:**

Starting from the chain rule of probability:

$$P(z_{1:T}, x_{1:T}) = P(z_1, x_1, z_2, x_2, \ldots, z_T, x_T)$$

By the chain rule:

$$= P(z_1) P(x_1 \mid z_1) P(z_2 \mid z_1, x_1) P(x_2 \mid z_1, x_1, z_2) \cdots$$

Using the Markov property ($z_t$ depends only on $z_{t-1}$):

$$P(z_t \mid z_1, x_1, \ldots, z_{t-1}, x_{t-1}) = P(z_t \mid z_{t-1})$$

Using the observation independence assumption ($x_t$ depends only on $z_t$):

$$P(x_t \mid z_1, x_1, \ldots, z_t) = P(x_t \mid z_t)$$

This gives us:

$$P(z_{1:T}, x_{1:T}) = P(z_1) P(x_1 \mid z_1) \prod_{t=2}^{T} P(z_t \mid z_{t-1}) P(x_t \mid z_t)$$

Rearranging:

$$= P(z_1) \prod_{t=2}^{T} P(z_t \mid z_{t-1}) \cdot \prod_{t=1}^{T} P(x_t \mid z_t)$$

### 1.4 Graphical Model Representation

The HMM can be represented as a directed acyclic graph (DAG):

```
    z_1 -----> z_2 -----> z_3 -----> ... -----> z_T
     |          |          |                     |
     v          v          v                     v
    x_1        x_2        x_3        ...        x_T
```

- Horizontal arrows: State transitions governed by matrix $A$
- Vertical arrows: Emissions governed by $B$
- The hidden states $z_t$ form a Markov chain
- Each observation $x_t$ is conditionally independent given $z_t$

---

## 2. Forward-Backward Algorithm

The Forward-Backward algorithm efficiently computes posterior probabilities over hidden states given observations.

### 2.1 Forward Algorithm

**Definition:**

The forward variable $\alpha_t(k)$ represents the joint probability of observing the sequence $x_1, \ldots, x_t$ and being in state $k$ at time $t$:

$$\alpha_t(k) = P(x_1, x_2, \ldots, x_t, z_t = k)$$

**Initialization ($t = 1$):**

$$\alpha_1(k) = P(x_1, z_1 = k) = P(z_1 = k) P(x_1 \mid z_1 = k) = \pi_k B_k(x_1)$$

**Recursion ($t = 2, \ldots, T$):**

$$\alpha_t(k) = P(x_{1:t}, z_t = k)$$

To derive the recursion, we marginalize over the previous state $z_{t-1}$:

$$\alpha_t(k) = \sum_{j=1}^{K} P(x_{1:t}, z_{t-1} = j, z_t = k)$$

Using the chain rule:

$$= \sum_{j=1}^{K} P(x_{1:t-1}, z_{t-1} = j) \cdot P(z_t = k \mid z_{t-1} = j) \cdot P(x_t \mid z_t = k)$$

Since $P(x_t \mid z_t = k)$ does not depend on $j$:

$$= P(x_t \mid z_t = k) \sum_{j=1}^{K} P(x_{1:t-1}, z_{t-1} = j) \cdot P(z_t = k \mid z_{t-1} = j)$$

Substituting the definitions:

$$\alpha_t(k) = B_k(x_t) \sum_{j=1}^{K} \alpha_{t-1}(j) A_{jk}$$

**Termination:**

The likelihood of the observed sequence is:

$$P(x_{1:T}) = \sum_{k=1}^{K} \alpha_T(k)$$

**Computational Complexity:**

- Time: $O(TK^2)$
- Space: $O(TK)$ (or $O(K)$ if only the final likelihood is needed)

**Numerical Stability:**

For long sequences, $\alpha_t(k)$ can underflow. Use the log-sum-exp trick:

$$\log \alpha_t(k) = \log B_k(x_t) + \log \sum_{j=1}^{K} \exp\left(\log \alpha_{t-1}(j) + \log A_{jk}\right)$$

Or use scaling factors:

$$\hat{\alpha}_t(k) = \frac{\alpha_t(k)}{c_t}, \quad c_t = \sum_{k=1}^{K} \alpha_t(k)$$

### 2.2 Backward Algorithm

**Definition:**

The backward variable $\beta_t(k)$ represents the probability of observing the future sequence $x_{t+1}, \ldots, x_T$ given that the state at time $t$ is $k$:

$$\beta_t(k) = P(x_{t+1}, x_{t+2}, \ldots, x_T \mid z_t = k)$$

**Initialization ($t = T$):**

$$\beta_T(k) = 1 \quad \text{for all } k$$

(There are no future observations to account for.)

**Recursion ($t = T-1, T-2, \ldots, 1$):**

$$\beta_t(k) = P(x_{t+1:T} \mid z_t = k)$$

To derive the recursion, we marginalize over the next state $z_{t+1}$:

$$\beta_t(k) = \sum_{j=1}^{K} P(x_{t+1:T}, z_{t+1} = j \mid z_t = k)$$

Using the chain rule:

$$= \sum_{j=1}^{K} P(z_{t+1} = j \mid z_t = k) \cdot P(x_{t+1} \mid z_{t+1} = j) \cdot P(x_{t+2:T} \mid z_{t+1} = j)$$

Substituting the definitions:

$$\beta_t(k) = \sum_{j=1}^{K} A_{kj} B_j(x_{t+1}) \beta_{t+1}(j)$$

### 2.3 Posterior Probability Computation

#### 2.3.1 Filtering Distribution

The filtering distribution is the posterior probability of the current state given observations up to the current time:

$$P(z_t = k \mid x_{1:t}) = \frac{P(x_{1:t}, z_t = k)}{P(x_{1:t})} = \frac{\alpha_t(k)}{\sum_{j=1}^{K} \alpha_t(j)}$$

**Derivation:**

By Bayes' theorem:

$$P(z_t = k \mid x_{1:t}) = \frac{P(x_{1:t}, z_t = k)}{P(x_{1:t})}$$

The numerator is $\alpha_t(k)$ by definition.

The denominator is obtained by marginalizing:

$$P(x_{1:t}) = \sum_{k=1}^{K} P(x_{1:t}, z_t = k) = \sum_{k=1}^{K} \alpha_t(k)$$

#### 2.3.2 Smoothing Distribution

The smoothing distribution is the posterior probability of the state at time $t$ given all observations:

$$P(z_t = k \mid x_{1:T}) = \frac{P(z_t = k, x_{1:T})}{P(x_{1:T})}$$

**Derivation:**

We need to express $P(z_t = k, x_{1:T})$ in terms of forward and backward variables.

$$P(z_t = k, x_{1:T}) = P(x_{1:t}, z_t = k) \cdot P(x_{t+1:T} \mid z_t = k, x_{1:t})$$

By the Markov property, $x_{t+1:T}$ is conditionally independent of $x_{1:t}$ given $z_t$:

$$= P(x_{1:t}, z_t = k) \cdot P(x_{t+1:T} \mid z_t = k)$$

$$= \alpha_t(k) \cdot \beta_t(k)$$

Therefore:

$$P(z_t = k \mid x_{1:T}) = \frac{\alpha_t(k) \beta_t(k)}{\sum_{j=1}^{K} \alpha_t(j) \beta_t(j)}$$

Note that $\sum_{j=1}^{K} \alpha_t(j) \beta_t(j) = P(x_{1:T})$ for any $t$.

#### 2.3.3 Two-Slice Marginal

The joint posterior of consecutive states:

$$P(z_{t-1} = j, z_t = k \mid x_{1:T}) = \frac{\alpha_{t-1}(j) A_{jk} B_k(x_t) \beta_t(k)}{P(x_{1:T})}$$

**Derivation:**

$$P(z_{t-1} = j, z_t = k, x_{1:T})$$
$$= P(x_{1:t-1}, z_{t-1} = j) \cdot P(z_t = k \mid z_{t-1} = j) \cdot P(x_t \mid z_t = k) \cdot P(x_{t+1:T} \mid z_t = k)$$
$$= \alpha_{t-1}(j) \cdot A_{jk} \cdot B_k(x_t) \cdot \beta_t(k)$$

Dividing by $P(x_{1:T})$ gives the result.

---

## 3. Forward-Filtering Backward-Sampling (FFBS)

### 3.1 Algorithm Overview

**Objective:**

Sample a complete state sequence from the posterior distribution:

$$z_{1:T} \sim P(z_{1:T} \mid x_{1:T})$$

**Motivation:**

- The Viterbi algorithm finds the most likely state sequence (MAP estimate)
- FFBS generates samples from the full posterior distribution
- Useful for:
  - Uncertainty quantification
  - Bayesian inference (as part of Gibbs sampling for parameter estimation)
  - Monte Carlo approximations of posterior expectations

### 3.2 Forward-Filtering Step

The forward-filtering step computes the filtering distributions for all time steps using the forward algorithm.

**Procedure:**

For $t = 1, 2, \ldots, T$:

1. Compute $\alpha_t(k)$ for all states $k$
2. Normalize to obtain the filtering distribution:
   $$P(z_t = k \mid x_{1:t}) = \frac{\alpha_t(k)}{\sum_{j=1}^{K} \alpha_t(j)}$$

Store all filtering distributions $P(z_t \mid x_{1:t})$ for $t = 1, \ldots, T$.

### 3.3 Backward-Sampling Step

The backward-sampling step draws samples from the posterior by working backward from $t = T$ to $t = 1$.

**Key Insight:**

The posterior over the full state sequence can be factorized as:

$$P(z_{1:T} \mid x_{1:T}) = P(z_T \mid x_{1:T}) \prod_{t=1}^{T-1} P(z_t \mid z_{t+1}, x_{1:T})$$

**Derivation of Backward Sampling Distribution:**

We need to compute $P(z_t \mid z_{t+1}, x_{1:T})$.

By Bayes' theorem:

$$P(z_t = k \mid z_{t+1} = j, x_{1:T}) = \frac{P(z_t = k, z_{t+1} = j, x_{1:T})}{P(z_{t+1} = j, x_{1:T})}$$

The numerator can be decomposed as:

$$P(z_t = k, z_{t+1} = j, x_{1:T})$$

We split the observations: $x_{1:T} = (x_{1:t}, x_{t+1:T})$

$$= P(x_{1:t}, z_t = k) \cdot P(z_{t+1} = j \mid z_t = k) \cdot P(x_{t+1:T} \mid z_{t+1} = j)$$

Step by step:
1. $P(x_{1:t}, z_t = k) = \alpha_t(k)$ (forward variable)
2. $P(z_{t+1} = j \mid z_t = k) = A_{kj}$ (transition probability)
3. $P(x_{t+1:T} \mid z_{t+1} = j) = B_j(x_{t+1}) \cdot \beta_{t+1}(j)$

Wait, let's be more careful. We have:

$$P(z_t = k, z_{t+1} = j, x_{1:T})$$
$$= P(x_{1:t}, z_t = k) \cdot P(z_{t+1} = j \mid z_t = k) \cdot P(x_{t+1} \mid z_{t+1} = j) \cdot P(x_{t+2:T} \mid z_{t+1} = j)$$
$$= \alpha_t(k) \cdot A_{kj} \cdot B_j(x_{t+1}) \cdot \beta_{t+1}(j)$$

The denominator is:

$$P(z_{t+1} = j, x_{1:T}) = \sum_{k=1}^{K} P(z_t = k, z_{t+1} = j, x_{1:T})$$
$$= \sum_{k=1}^{K} \alpha_t(k) \cdot A_{kj} \cdot B_j(x_{t+1}) \cdot \beta_{t+1}(j)$$
$$= B_j(x_{t+1}) \cdot \beta_{t+1}(j) \sum_{k=1}^{K} \alpha_t(k) A_{kj}$$

Note that $B_j(x_{t+1}) \cdot \beta_{t+1}(j) \sum_{k=1}^{K} \alpha_t(k) A_{kj} = \alpha_{t+1}(j) \cdot \beta_{t+1}(j)$.

So:

$$P(z_t = k \mid z_{t+1} = j, x_{1:T}) = \frac{\alpha_t(k) \cdot A_{kj} \cdot B_j(x_{t+1}) \cdot \beta_{t+1}(j)}{\alpha_{t+1}(j) \cdot \beta_{t+1}(j)}$$

$$= \frac{\alpha_t(k) \cdot A_{kj}}{\sum_{k'=1}^{K} \alpha_t(k') \cdot A_{k'j}}$$

**Simplified Form:**

$$P(z_t = k \mid z_{t+1} = j, x_{1:T}) \propto P(z_t = k \mid x_{1:t}) \cdot P(z_{t+1} = j \mid z_t = k)$$

$$\propto \frac{\alpha_t(k)}{\sum_{k'} \alpha_t(k')} \cdot A_{kj}$$

Or equivalently:

$$P(z_t = k \mid z_{t+1} = j, x_{1:T}) = \frac{\alpha_t(k) A_{kj}}{\sum_{k'=1}^{K} \alpha_t(k') A_{k'j}}$$

This is a key result: the backward sampling probability depends only on the filtering distribution and the transition to the already-sampled next state.

### 3.4 Complete FFBS Algorithm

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

### 3.5 Computational Complexity

- **Forward Filtering:** $O(TK^2)$ time, $O(TK)$ space
- **Backward Sampling:** $O(TK)$ time, $O(T)$ space for the sample
- **Total:** $O(TK^2)$ time, $O(TK)$ space

### 3.6 Applications

#### 3.6.1 Gibbs Sampling for HMM Parameter Estimation

In Bayesian HMM inference, we want to sample from the joint posterior:

$$P(\theta, z_{1:T} \mid x_{1:T})$$

where $\theta = (\pi, A, B)$ are the model parameters.

Gibbs sampling alternates between:

1. **Sample states given parameters:** $z_{1:T} \sim P(z_{1:T} \mid x_{1:T}, \theta)$ using FFBS
2. **Sample parameters given states:** $\theta \sim P(\theta \mid z_{1:T}, x_{1:T})$
   - With conjugate priors (Dirichlet for $\pi$, $A$; appropriate prior for $B$), this has a closed form

#### 3.6.2 Particle Gibbs

FFBS can be used within Particle Gibbs (PG) algorithms for more complex state-space models where the state space is continuous or high-dimensional.

#### 3.6.3 Multiple Imputation

When some observations are missing, FFBS can sample plausible state sequences to impute the missing data.

---

## 4. References

1. Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257-286.

2. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 13.

3. Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press. Chapter 17.

4. Scott, S. L. (2002). Bayesian methods for hidden Markov models: Recursive computing in the 21st century. *Journal of the American Statistical Association*, 97(457), 337-351.

5. Frühwirth-Schnatter, S. (2006). *Finite Mixture and Markov Switching Models*. Springer.
