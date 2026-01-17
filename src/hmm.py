import numpy as np
from numpy.random import Generator
from tqdm import tqdm


def gaussian_emission_prob(x: float, mean: float, std: float) -> float:
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def compute_emission_matrix(
    x: np.ndarray, means: np.ndarray, stds: np.ndarray
) -> np.ndarray:
    T = len(x)
    K = len(means)
    B = np.zeros((T, K))
    for t in range(T):
        for k in range(K):
            B[t, k] = gaussian_emission_prob(x[t], means[k], stds[k])
    return B


def forward(
    x: np.ndarray,
    pi: np.ndarray,
    A: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    T = len(x)
    K = len(pi)
    B = compute_emission_matrix(x, means, stds)

    alpha = np.zeros((T, K))
    scale = np.zeros(T)

    # Initialization
    alpha[0] = pi * B[0]
    scale[0] = alpha[0].sum()
    alpha[0] /= scale[0]

    # Recursion
    for t in range(1, T):
        alpha[t] = B[t] * (alpha[t - 1] @ A)
        scale[t] = alpha[t].sum()
        alpha[t] /= scale[t]

    return alpha, scale


def backward(
    x: np.ndarray,
    A: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    T = len(x)
    K = A.shape[0]
    B = compute_emission_matrix(x, means, stds)

    beta = np.zeros((T, K))

    # Initialization
    beta[T - 1] = 1.0

    # Recursion
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[t + 1] * beta[t + 1])
        beta[t] /= scale[t + 1]

    return beta


def ffbs(
    x: np.ndarray,
    pi: np.ndarray,
    A: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    rng: Generator,
) -> np.ndarray:
    T = len(x)
    K = len(pi)

    # Forward filtering
    alpha, _ = forward(x, pi, A, means, stds)

    # Backward sampling
    states = np.zeros(T, dtype=int)

    # Sample z_T from filtering distribution at T
    states[T - 1] = rng.choice(K, p=alpha[T - 1])

    # Sample backward
    for t in range(T - 2, -1, -1):
        weights = alpha[t] * A[:, states[t + 1]]
        weights /= weights.sum()
        states[t] = rng.choice(K, p=weights)

    return states


def smoothing_distribution(
    x: np.ndarray,
    pi: np.ndarray,
    A: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    alpha, scale = forward(x, pi, A, means, stds)
    beta = backward(x, A, means, stds, scale)

    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)

    return gamma


def sample_hmm(
    T: int,
    pi: np.ndarray,
    A: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    rng: Generator,
) -> tuple[np.ndarray, np.ndarray]:
    K = len(pi)
    states = np.zeros(T, dtype=int)
    observations = np.zeros(T)

    # Sample initial state
    states[0] = rng.choice(K, p=pi)
    observations[0] = rng.normal(means[states[0]], stds[states[0]])

    # Sample subsequent states and observations
    for t in range(1, T):
        states[t] = rng.choice(K, p=A[states[t - 1]])
        observations[t] = rng.normal(means[states[t]], stds[states[t]])

    return states, observations


def log_likelihood(
    x: np.ndarray,
    pi: np.ndarray,
    A: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> float:
    _, scale = forward(x, pi, A, means, stds)
    return np.sum(np.log(scale))


# --- Gibbs Sampling ---


def sample_initial_distribution(
    states: np.ndarray, K: int, alpha_prior: np.ndarray, rng: Generator
) -> np.ndarray:
    counts = np.zeros(K)
    counts[states[0]] = 1
    alpha_post = alpha_prior + counts
    return rng.dirichlet(alpha_post)


def sample_transition_matrix(
    states: np.ndarray, K: int, alpha_prior: np.ndarray, rng: Generator
) -> np.ndarray:
    # Count transitions
    counts = np.zeros((K, K))
    for t in range(len(states) - 1):
        counts[states[t], states[t + 1]] += 1

    # Sample each row from Dirichlet posterior
    A = np.zeros((K, K))
    for j in range(K):
        alpha_post = alpha_prior + counts[j]
        A[j] = rng.dirichlet(alpha_post)

    return A


def sample_emission_params(
    x: np.ndarray,
    states: np.ndarray,
    K: int,
    mu0: float,
    kappa0: float,
    alpha0: float,
    beta0: float,
    rng: Generator,
) -> tuple[np.ndarray, np.ndarray]:
    # Normal-Inverse-Gamma posterior for each state
    # Prior: mu | sigma^2 ~ N(mu0, sigma^2 / kappa0)
    #        sigma^2 ~ InvGamma(alpha0, beta0)

    means = np.zeros(K)
    stds = np.zeros(K)

    for k in range(K):
        x_k = x[states == k]
        n_k = len(x_k)

        if n_k == 0:
            # Sample from prior
            var = beta0 / rng.gamma(alpha0)
            means[k] = rng.normal(mu0, np.sqrt(var / kappa0))
            stds[k] = np.sqrt(var)
        else:
            x_bar = x_k.mean()
            ss = np.sum((x_k - x_bar) ** 2)

            # Posterior parameters
            kappa_n = kappa0 + n_k
            mu_n = (kappa0 * mu0 + n_k * x_bar) / kappa_n
            alpha_n = alpha0 + n_k / 2
            beta_n = beta0 + 0.5 * ss + 0.5 * kappa0 * n_k * (x_bar - mu0) ** 2 / kappa_n

            # Sample variance from Inverse-Gamma
            var = beta_n / rng.gamma(alpha_n)
            # Sample mean from Normal
            means[k] = rng.normal(mu_n, np.sqrt(var / kappa_n))
            stds[k] = np.sqrt(var)

    return means, stds


def gibbs_sampler(
    x: np.ndarray,
    K: int,
    n_iter: int,
    rng: Generator,
    alpha_pi: float = 1.0,
    alpha_A: float = 1.0,
    mu0: float = 0.0,
    kappa0: float = 0.01,
    alpha0: float = 2.0,
    beta0: float = 1.0,
) -> dict:
    T = len(x)

    # Initialize parameters
    pi = np.ones(K) / K
    A = np.ones((K, K)) / K
    means = np.linspace(x.min(), x.max(), K)
    stds = np.ones(K) * x.std()

    # Storage for samples
    pi_samples = np.zeros((n_iter, K))
    A_samples = np.zeros((n_iter, K, K))
    means_samples = np.zeros((n_iter, K))
    stds_samples = np.zeros((n_iter, K))
    states_samples = np.zeros((n_iter, T), dtype=int)

    # Priors
    alpha_pi_prior = np.ones(K) * alpha_pi
    alpha_A_prior = np.ones(K) * alpha_A

    for i in tqdm(range(n_iter)):
        # Sample states given parameters
        states = ffbs(x, pi, A, means, stds, rng)

        # Sample initial distribution given states
        pi = sample_initial_distribution(states, K, alpha_pi_prior, rng)

        # Sample transition matrix given states
        A = sample_transition_matrix(states, K, alpha_A_prior, rng)

        # Sample emission parameters given states
        means, stds = sample_emission_params(x, states, K, mu0, kappa0, alpha0, beta0, rng)

        # Store samples
        pi_samples[i] = pi
        A_samples[i] = A
        means_samples[i] = means
        stds_samples[i] = stds
        states_samples[i] = states

    return {
        "pi": pi_samples,
        "A": A_samples,
        "means": means_samples,
        "stds": stds_samples,
        "states": states_samples,
    }
