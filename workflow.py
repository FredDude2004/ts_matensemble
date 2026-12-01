import json
import os

import numpy as np

from matensemble.pipeline import Pipeline

pipe = Pipeline()


# ------------------------------------------------------------
# Thompson Sampling
# ------------------------------------------------------------


def thompson_sampling(probabilities, alpha, beta, rng):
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


# ------------------------------------------------------------
# MatEnsemble chores
# ------------------------------------------------------------


@pipe.chore()
def run_experiment_chunk(
    state,
    probabilities_file,
    num_rounds,
    seed,
):
    """
    Run Thompson Sampling for a chunk of rounds.

    The probability array is loaded inside the chore so that
    MatEnsemble only has to serialize the filename.
    """

    probabilities = np.load(probabilities_file)

    rng = np.random.default_rng(seed)

    alpha = np.array(state["alpha"], dtype=np.int64)
    beta = np.array(state["beta"], dtype=np.int64)

    best_probability = float(np.max(probabilities))

    cumulative_regret = state["cumulative_regret"]
    rounds_completed = state["rounds_completed"]

    for _ in range(num_rounds):

        chosen_arm, reward = thompson_sampling(
            probabilities,
            alpha,
            beta,
            rng,
        )

        # Pseudo-regret for this round.
        cumulative_regret += best_probability - probabilities[chosen_arm]

        update_distribution(
            alpha,
            beta,
            chosen_arm,
            reward,
        )

    return {
        "alpha": alpha.tolist(),
        "beta": beta.tolist(),
        "cumulative_regret": float(cumulative_regret),
        "rounds_completed": rounds_completed + num_rounds,
    }


@pipe.chore()
def write_report(
    state,
    probabilities_file,
    experiment_size,
    sweep,
    filename,
):
    """
    Calculate final metrics and write the experiment report.
    """

    probabilities = np.load(
        probabilities_file,
        mmap_mode="r",
    )

    alpha = state["alpha"]
    beta = state["beta"]

    num_arms = len(probabilities)
    rounds = state["rounds_completed"]

    best_arm = int(np.argmax(probabilities))
    best_probability = float(probabilities[best_arm])

    pulls_per_arm = [alpha[i] + beta[i] - 2 for i in range(num_arms)]

    total_rewards = sum(alpha) - num_arms

    report = {
        "experiment_size": experiment_size,
        "sweep": sweep,
        "number_of_arms": num_arms,
        "rounds": rounds,
        "optimal_arm_index": best_arm,
        "optimal_arm_probability": best_probability,
        "total_rewards": total_rewards,
        "regret": state["cumulative_regret"],
        "pulls_per_arm": pulls_per_arm,
    }

    with open(filename, "w") as file:
        json.dump(report, file, indent=4)

    return report


# ------------------------------------------------------------
# Experiment configuration
# ------------------------------------------------------------


def get_number_of_rounds(experiment_size):
    """Return the number of Thompson Sampling rounds."""

    rounds = {
        "small": 1_000,
        "med": 10_000,
        "large": 100_000,
        "xlarge": 1_000_000,
    }

    if experiment_size not in rounds:
        raise ValueError(
            "experiment_size must be " "'small', 'med', 'large', or 'xlarge'"
        )

    return rounds[experiment_size]


# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------


def main(
    experiment_size,
    round_chunk_size,
    num_sweeps,
    seed,
):
    """
    Run multiple independent Thompson Sampling experiments.
    """

    num_rounds = get_number_of_rounds(experiment_size)

    probabilities_file = f"probabilities/{experiment_size}.npy"

    probabilities = np.load(probabilities_file)
    num_arms = len(probabilities)

    os.makedirs("reports", exist_ok=True)

    print("Experiment size:", experiment_size)
    print("Number of arms:", num_arms)
    print("Number of rounds:", num_rounds)
    print("Number of sweeps:", num_sweeps)
    print("Round chunk size:", round_chunk_size)
    print()

    reports = []

    for sweep in range(num_sweeps):

        print(f"Starting sweep {sweep}")

        # Initial Thompson Sampling state.
        state = {
            "alpha": [1] * num_arms,
            "beta": [1] * num_arms,
            "cumulative_regret": 0.0,
            "rounds_completed": 0,
        }

        chunk_number = 0

        for start in range(
            0,
            num_rounds,
            round_chunk_size,
        ):

            chunk_rounds = min(
                round_chunk_size,
                num_rounds - start,
            )

            # Give every chunk its own deterministic RNG stream.
            chunk_seed = seed + sweep * 1_000_000 + chunk_number

            state = run_experiment_chunk(
                state,
                probabilities_file,
                chunk_rounds,
                chunk_seed,
            )

            chunk_number += 1

        report_filename = f"reports/" f"{experiment_size}_" f"sweep_{sweep}.json"

        report = write_report(
            state,
            probabilities_file,
            experiment_size,
            sweep,
            report_filename,
        )

        reports.append(report)

    # --------------------------------------------------------
    # Print all results after all sweeps have completed.
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)

    for report in reports:
        print()
        print(f"Sweep: {report['sweep']}")
        print(f"Rounds: {report['rounds']}")
        print(f"Optimal arm: " f"{report['optimal_arm_index']}")
        print(f"Optimal probability: " f"{report['optimal_arm_probability']:.6f}")
        print(f"Total rewards: " f"{report['total_rewards']}")
        print(f"Regret: " f"{report['regret']:.6f}")


if __name__ == "__main__":

    main(
        experiment_size="small",
        round_chunk_size=100,
        num_sweeps=10,
        seed=42,
    )
