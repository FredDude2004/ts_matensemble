import json
import os

import numpy as np

from pathlib import Path

from matensemble.pipeline import Pipeline

pipe = Pipeline()


# HELPERS
# -------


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


# CHORES
# ------


@pipe.chore()
def run_experiment(
    state,
    probabilities_file,
    num_rounds,
):
    """
    Run Thompson Sampling for a chunk of rounds.
    """

    probabilities = np.load(probabilities_file)

    rng = np.random.default_rng()

    alpha = np.array(state["alpha"], dtype=np.int64)
    beta = np.array(state["beta"], dtype=np.int64)

    # we find the best probability to calculate the regret throughout the run
    # regret = sum(best_arm - chosen_arm for ever_run)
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
    rounds = int(state["rounds_completed"])

    best_arm = int(np.argmax(probabilities))
    best_probability = float(probabilities[best_arm])

    pulls_per_arm = np.array([alpha[i] + beta[i] - 2 for i in range(num_arms)])

    top_exploited_arm = int(np.argmax(pulls_per_arm))

    total_rewards = int(sum(alpha) - num_arms)

    report = {
        "experiment_size": experiment_size,
        "sweep": int(sweep),
        "number_of_arms": num_arms,
        "rounds": rounds,
        "optimal_arm_index": best_arm,
        "top_exploited_arm": top_exploited_arm,
        "optimal_arm_probability": best_probability,
        "total_rewards": total_rewards,
        "regret": float(state["cumulative_regret"]),
        "pulls_per_arm": pulls_per_arm.tolist(),
    }

    report_dir = Path(__file__).resolve().parent / "reports" / "matensemble"
    report_dir.mkdir(parents=True, exist_ok=True)
    filename = report_dir / f"{experiment_size}_sweep_{sweep}.json"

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
):
    """
    Run multiple independent Thompson Sampling experiments.
    """

    num_rounds = get_number_of_rounds(experiment_size)
    probabilities_file = Path(f"probabilities/{experiment_size}.npy").resolve()

    probabilities = np.load(probabilities_file)
    num_arms = len(probabilities)

    os.makedirs("reports", exist_ok=True)

    print("Experiment size:", experiment_size)
    print("Number of arms:", num_arms)
    print("Number of rounds:", num_rounds)
    print("Number of sweeps:", num_sweeps)
    print("Round chunk size:\n", round_chunk_size)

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

            state = run_experiment(
                state,
                probabilities_file,
                chunk_rounds,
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

    # Submit the workflow and print the results
    future = pipe.submit()
    future.result()

    print("\n", "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)

    for report_reference in reports:
        report = report_reference.result()
        print(f"\nSweep: {report['sweep']}")
        print(f"Rounds: {report['rounds']}")
        print(f"Optimal arm: {report['optimal_arm_index']}")
        print(f"Optimal probability: {report['optimal_arm_probability']:.6f}")
        print(f"Most Exploited Arm: {report['top_exploited_arm']}")
        print(f"Total rewards: {report['total_rewards']}")
        print(f"Regret: {report['regret']:.6f}\n\n")


if __name__ == "__main__":
    size = (
        input("Enter size of experiment (small, med, large, xlarge): ").strip().lower()
    )
    chunk_size = int(input("Enter rounds per task/chunk: "))
    sweeps = int(input("Enter how many times to run the experiment: "))

    main(
        experiment_size=size,
        round_chunk_size=chunk_size,
        num_sweeps=sweeps,
    )
