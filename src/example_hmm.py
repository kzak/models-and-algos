import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hmm import gibbs_sampler, sample_hmm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def plot_observations_and_states(
    x: np.ndarray,
    true_states: np.ndarray,
    estimated_states: np.ndarray,
    output_file: Path,
):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(x, "k-", alpha=0.7)
    axes[0].set_ylabel("Observations")
    axes[0].set_title("Observations")

    axes[1].plot(true_states, "b-", drawstyle="steps-post")
    axes[1].set_ylabel("State")
    axes[1].set_title("True States")
    axes[1].set_yticks([0, 1])

    axes[2].plot(estimated_states, "r-", drawstyle="steps-post")
    axes[2].set_ylabel("State")
    axes[2].set_title("Estimated States (Posterior Mode)")
    axes[2].set_yticks([0, 1])
    axes[2].set_xlabel("Time")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def plot_trace(samples: dict, true_params: dict, burn_in: int, output_file: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Mean traces
    for k in range(2):
        axes[0, 0].plot(samples["means"][:, k], alpha=0.7, label=f"State {k}")
        axes[0, 0].axhline(true_params["means"][k], color=f"C{k}", linestyle="--", alpha=0.5)
    axes[0, 0].axvline(burn_in, color="gray", linestyle=":", label="Burn-in")
    axes[0, 0].set_ylabel("Mean")
    axes[0, 0].set_title("Emission Means")
    axes[0, 0].legend()

    # Std traces
    for k in range(2):
        axes[0, 1].plot(samples["stds"][:, k], alpha=0.7, label=f"State {k}")
        axes[0, 1].axhline(true_params["stds"][k], color=f"C{k}", linestyle="--", alpha=0.5)
    axes[0, 1].axvline(burn_in, color="gray", linestyle=":", label="Burn-in")
    axes[0, 1].set_ylabel("Std")
    axes[0, 1].set_title("Emission Stds")
    axes[0, 1].legend()

    # Transition probability A[0,0]
    axes[1, 0].plot(samples["A"][:, 0, 0], alpha=0.7, label="A[0,0]")
    axes[1, 0].plot(samples["A"][:, 1, 1], alpha=0.7, label="A[1,1]")
    axes[1, 0].axhline(true_params["A"][0, 0], color="C0", linestyle="--", alpha=0.5)
    axes[1, 0].axhline(true_params["A"][1, 1], color="C1", linestyle="--", alpha=0.5)
    axes[1, 0].axvline(burn_in, color="gray", linestyle=":", label="Burn-in")
    axes[1, 0].set_ylabel("Probability")
    axes[1, 0].set_title("Self-Transition Probabilities")
    axes[1, 0].legend()

    # Initial distribution
    for k in range(2):
        axes[1, 1].plot(samples["pi"][:, k], alpha=0.7, label=f"pi[{k}]")
        axes[1, 1].axhline(true_params["pi"][k], color=f"C{k}", linestyle="--", alpha=0.5)
    axes[1, 1].axvline(burn_in, color="gray", linestyle=":", label="Burn-in")
    axes[1, 1].set_ylabel("Probability")
    axes[1, 1].set_title("Initial Distribution")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.set_xlabel("Iteration")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def plot_posteriors(samples: dict, true_params: dict, burn_in: int, output_file: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Posterior of means
    for k in range(2):
        axes[0, 0].hist(
            samples["means"][burn_in:, k], bins=50, alpha=0.5, density=True, label=f"State {k}"
        )
        axes[0, 0].axvline(true_params["means"][k], color=f"C{k}", linestyle="--", linewidth=2)
    axes[0, 0].set_xlabel("Mean")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].set_title("Posterior of Emission Means")
    axes[0, 0].legend()

    # Posterior of stds
    for k in range(2):
        axes[0, 1].hist(
            samples["stds"][burn_in:, k], bins=50, alpha=0.5, density=True, label=f"State {k}"
        )
        axes[0, 1].axvline(true_params["stds"][k], color=f"C{k}", linestyle="--", linewidth=2)
    axes[0, 1].set_xlabel("Std")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_title("Posterior of Emission Stds")
    axes[0, 1].legend()

    # Posterior of A[0,0] and A[1,1]
    axes[1, 0].hist(
        samples["A"][burn_in:, 0, 0], bins=50, alpha=0.5, density=True, label="A[0,0]"
    )
    axes[1, 0].hist(
        samples["A"][burn_in:, 1, 1], bins=50, alpha=0.5, density=True, label="A[1,1]"
    )
    axes[1, 0].axvline(true_params["A"][0, 0], color="C0", linestyle="--", linewidth=2)
    axes[1, 0].axvline(true_params["A"][1, 1], color="C1", linestyle="--", linewidth=2)
    axes[1, 0].set_xlabel("Probability")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].set_title("Posterior of Self-Transition Probabilities")
    axes[1, 0].legend()

    # Posterior of pi
    for k in range(2):
        axes[1, 1].hist(
            samples["pi"][burn_in:, k], bins=50, alpha=0.5, density=True, label=f"pi[{k}]"
        )
        axes[1, 1].axvline(true_params["pi"][k], color=f"C{k}", linestyle="--", linewidth=2)
    axes[1, 1].set_xlabel("Probability")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].set_title("Posterior of Initial Distribution")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def compute_state_accuracy(true_states: np.ndarray, estimated_states: np.ndarray) -> float:
    # Handle label switching: compute accuracy for both labelings
    acc1 = np.mean(true_states == estimated_states)
    acc2 = np.mean(true_states == (1 - estimated_states))
    return max(acc1, acc2)


def main():
    parser = argparse.ArgumentParser(description="HMM Gibbs Sampling Example")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--T", type=int, default=200, help="Number of time steps")
    parser.add_argument("--n_iter", type=int, default=1000, help="Number of Gibbs iterations")
    parser.add_argument("--burn_in", type=int, default=500, help="Burn-in period")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory")
    args = parser.parse_args()

    logger.info("Starting HMM Gibbs sampling example")

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # True HMM parameters
    K = 2
    true_pi = np.array([0.6, 0.4])
    true_A = np.array([[0.9, 0.1], [0.2, 0.8]])
    true_means = np.array([-2.0, 2.0])
    true_stds = np.array([0.5, 1.0])

    true_params = {
        "pi": true_pi,
        "A": true_A,
        "means": true_means,
        "stds": true_stds,
    }

    logger.info(f"True parameters: means={true_means}, stds={true_stds}")
    logger.info(f"True transition matrix:\n{true_A}")

    # Generate synthetic data
    logger.info(f"Generating synthetic data with T={args.T}")
    true_states, observations = sample_hmm(args.T, true_pi, true_A, true_means, true_stds, rng)

    # Run Gibbs sampler
    logger.info(f"Running Gibbs sampler for {args.n_iter} iterations")
    samples = gibbs_sampler(
        observations,
        K,
        args.n_iter,
        rng,
        mu0=0.0,
        kappa0=0.01,
        alpha0=2.0,
        beta0=1.0,
    )
    logger.info("Gibbs sampling completed")

    # Compute posterior mode of states
    states_mode = np.zeros(args.T, dtype=int)
    for t in range(args.T):
        counts = np.bincount(samples["states"][args.burn_in :, t], minlength=K)
        states_mode[t] = np.argmax(counts)

    # Compute accuracy
    accuracy = compute_state_accuracy(true_states, states_mode)
    logger.info(f"State estimation accuracy: {accuracy:.2%}")

    # Compute posterior means
    post_means = samples["means"][args.burn_in :].mean(axis=0)
    post_stds = samples["stds"][args.burn_in :].mean(axis=0)
    post_A = samples["A"][args.burn_in :].mean(axis=0)
    logger.info(f"Posterior mean of means: {post_means}")
    logger.info(f"Posterior mean of stds: {post_stds}")
    logger.info(f"Posterior mean of A:\n{post_A}")

    # Generate plots
    logger.info("Generating plots")
    plot_observations_and_states(
        observations, true_states, states_mode, output_dir / "states.png"
    )
    plot_trace(samples, true_params, args.burn_in, output_dir / "trace.png")
    plot_posteriors(samples, true_params, args.burn_in, output_dir / "posteriors.png")

    logger.info(f"Plots saved to {output_dir}")
    logger.info("Done")


if __name__ == "__main__":
    main()
