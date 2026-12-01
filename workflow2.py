import argparse
import json
from pathlib import Path

import numpy as np

from matensemble.pipeline import Pipeline
from arms import *

pipe = Pipeline()


# --------------------------------------------------
# Thompson Sampling functions
# --------------------------------------------------


def bernoulli_thompson_sampling(
    probabilities: str, alpha: np.array, beta: np.array, rng
):
    """Select an arm and observe its Bernoulli reward."""

    theta = rng.beta(alpha, beta)

    chosen_arm = int(np.argmax(theta))

    reward = int(rng.random() < probabilities[chosen_arm])

    return chosen_arm, reward


def update_distribution(alpha, beta, chosen_arm, reward):
    """Update the posterior distribution for the selected arm."""

    if reward == 1:
        alpha[chosen_arm] += 1
    else:
        beta[chosen_arm] += 1


# --------------------------------------------------
# MatEnsemble chores
# --------------------------------------------------


@pipe.chore()
def setup_experiment(num_arms):
    """Initialize the Thompson Sampling state."""

    return {
        "alpha": [1] * num_arms,
        "beta": [1] * num_arms,
        "cumulative_pseudo_regret": 0.0,
        "rounds_completed": 0,
    }


@pipe.chore()
def run_experiment_chunk(state, probability_file, num_rounds, seed):
    """
    Run a sequential chunk of Thompson Sampling rounds.

    The probabilities are loaded from a read-only memory-mapped file.
    The posterior state is received from the previous chore.
    """

    probabilities = np.load(probability_file, mmap_mode="r")

    rng = np.random.default_rng(seed)

    alpha = np.array(state["alpha"], dtype=np.int64)
    beta = np.array(state["beta"], dtype=np.int64)

    best_probability = float(np.max(probabilities))

    cumulative_regret = state["cumulative_pseudo_regret"]

    for _ in range(num_rounds):

        chosen_arm, reward = bernoulli_thompson_sampling(
            probabilities, alpha, beta, rng
        )

        # Pseudo-regret for this round.
        cumulative_regret += best_probability - probabilities[chosen_arm]

        update_distribution(alpha, beta, chosen_arm, reward)

    return {
        "alpha": alpha.tolist(),
        "beta": beta.tolist(),
        "cumulative_pseudo_regret": float(cumulative_regret),
        "rounds_completed": state["rounds_completed"] + num_rounds,
    }


@pipe.chore()
def write_report(state, probability_file, experiment_size, output_file):
    """Calculate final metrics and write a JSON report."""

    probabilities = np.load(probability_file, mmap_mode="r")

    alpha = state["alpha"]
    beta = state["beta"]

    num_arms = len(probabilities)
    rounds = state["rounds_completed"]

    best_arm = int(np.argmax(probabilities))
    best_probability = float(probabilities[best_arm])

    # Alpha starts at 1, so subtract 1 per arm to get successes.
    total_rewards = sum(alpha) - num_arms

    # Alpha and beta together also tell us how often each arm was pulled.
    pulls_per_arm = [alpha[i] + beta[i] - 2 for i in range(num_arms)]

    posterior_means = [alpha[i] / (alpha[i] + beta[i]) for i in range(num_arms)]

    pseudo_regret = state["cumulative_pseudo_regret"]

    # T * best expected reward minus the rewards actually observed.
    realized_regret = rounds * best_probability - total_rewards

    summary = {
        "experiment_size": experiment_size,
        "number_of_arms": num_arms,
        "rounds": rounds,
        "optimal_arm_index": best_arm,
        "optimal_arm_probability": best_probability,
        "total_rewards": total_rewards,
        "average_observed_reward": total_rewards / rounds,
        "cumulative_pseudo_regret": pseudo_regret,
        "average_pseudo_regret_per_round": pseudo_regret / rounds,
        "realized_regret": realized_regret,
        "pulls_per_arm": pulls_per_arm,
        "posterior_mean_estimates": posterior_means,
    }

    with open(output_file, "w") as file:
        json.dump(summary, file, indent=4)

    return summary


# --------------------------------------------------
# Experiment selection
# --------------------------------------------------


def get_experiment(experiment_size):

    match experiment_size:
        case "small":
            return SMALL
        case "medium":
            return MEDIUM
        case "large":
            return LARGE
        case "extra_large":
            return EXTRA_LARGE
        case _:
            raise ValueError(
                "Usage: workflow.py " "[small, medium, large, extra_large]"
            )


# --------------------------------------------------
# Main
# --------------------------------------------------


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment_size", choices=["small", "medium", "large", "extra_large"]
    )

    parser.add_argument("--seed", type=int, default=12345)

    parser.add_argument("--chunk-size", type=int, default=10_000)

    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than zero")

    experiment = get_experiment(args.experiment_size)

    # Load the selected probabilities in the driver.
    arm_probabilities = np.asarray(experiment["K"], dtype=np.float64)

    T = experiment["T"]
    K = len(arm_probabilities)

    if K == 0 or np.any(arm_probabilities < 0) or np.any(arm_probabilities > 1):
        raise ValueError("Arm probabilities must be nonempty and in [0, 1].")

    print("Number of arms:", K)
    print("Number of rounds:", T)

    # Save the probabilities once.
    # Workers receive this path, not the probability array.
    probability_file = (
        Path.cwd() / f"probabilities_{args.experiment_size}_{args.seed}.npy"
    )

    np.save(probability_file, arm_probabilities, allow_pickle=False)

    summary_file = Path.cwd() / f"summary_{args.experiment_size}_{args.seed}.json"

    # Create the initial state chore.
    state = setup_experiment(K)

    # Construct a sequential chain of chunk chores.
    chunk_number = 0

    for start in range(0, T, args.chunk_size):

        num_rounds = min(args.chunk_size, T - start)

        # Give each chunk a reproducible, distinct random stream.
        chunk_seed = int(
            np.random.SeedSequence([args.seed, chunk_number]).generate_state(1)[0]
        )

        state = run_experiment_chunk(
            state, str(probability_file), num_rounds, chunk_seed
        )

        chunk_number += 1

    # This chore depends on the final chunk.
    write_report(state, str(probability_file), args.experiment_size, str(summary_file))

    # Submit the workflow and wait for completion.
    pipe.submit(log_delay=1).result()

    # Read and display the final report.
    with open(summary_file, "r") as file:
        summary = json.load(file)

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
