import json
import time
from pathlib import Path

import numpy as np
import parsl

from parsl import python_app
from parsl.config import Config
from parsl.executors import FluxExecutor


@python_app
def run_experiment(state, probabilities_file, num_rounds):
    """Run Thompson Sampling for one chunk of rounds."""
    import numpy as np

    probabilities = np.load(probabilities_file)
    rng = np.random.default_rng()

    alpha = np.array(state["alpha"], dtype=np.int64)
    beta = np.array(state["beta"], dtype=np.int64)
    best_probability = float(np.max(probabilities))
    cumulative_regret = float(state["cumulative_regret"])
    rounds_completed = int(state["rounds_completed"])

    for _ in range(num_rounds):
        theta = rng.beta(alpha, beta)
        chosen_arm = int(np.argmax(theta))
        reward = int(rng.random() < probabilities[chosen_arm])

        cumulative_regret += best_probability - float(probabilities[chosen_arm])

        if reward == 1:
            alpha[chosen_arm] += 1
        else:
            beta[chosen_arm] += 1

    return {
        "alpha": alpha.tolist(),
        "beta": beta.tolist(),
        "cumulative_regret": cumulative_regret,
        "rounds_completed": rounds_completed + num_rounds,
    }


@python_app
def write_report(
    state,
    probabilities_file,
    experiment_size,
    sweep,
    filename,
):
    """Calculate final metrics and write this sweep's report."""
    import json
    from pathlib import Path

    import numpy as np

    probabilities = np.load(probabilities_file, mmap_mode="r")
    alpha = np.asarray(state["alpha"], dtype=np.int64)
    beta = np.asarray(state["beta"], dtype=np.int64)

    num_arms = len(probabilities)
    rounds = int(state["rounds_completed"])

    best_arm = int(np.argmax(probabilities))
    best_probability = float(probabilities[best_arm])

    pulls_per_arm = alpha + beta - 2
    top_exploited_arm = int(np.argmax(pulls_per_arm))
    total_rewards = int(np.sum(alpha) - num_arms)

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

    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(report, file, indent=4)

    return report


def get_number_of_rounds(experiment_size):
    rounds = {
        "small": 1_000,
        "med": 10_000,
        "large": 100_000,
        "xlarge": 1_000_000,
    }

    if experiment_size not in rounds:
        raise ValueError("experiment_size must be 'small', 'med', 'large', or 'xlarge'")

    return rounds[experiment_size]


def main(experiment_size, round_chunk_size, num_sweeps):
    if round_chunk_size <= 0:
        raise ValueError("round_chunk_size must be greater than zero")
    if num_sweeps <= 0:
        raise ValueError("num_sweeps must be greater than zero")

    num_rounds = get_number_of_rounds(experiment_size)
    project_dir = Path(__file__).resolve().parent
    probabilities_file = project_dir / "probabilities" / f"{experiment_size}.npy"

    if not probabilities_file.is_file():
        raise FileNotFoundError(f"Probability file not found: {probabilities_file}")

    probabilities = np.load(probabilities_file)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("The probability file must contain a non-empty 1D array")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("All Bernoulli probabilities must be between 0 and 1")

    num_arms = len(probabilities)
    report_dir = project_dir / "reports" / "parsl"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment size:", experiment_size)
    print("Number of arms:", num_arms)
    print("Number of rounds:", num_rounds)
    print("Number of sweeps:", num_sweeps)
    print("Rounds per Parsl task:", round_chunk_size)

    report_futures = []

    config = Config(
        executors=[
            FluxExecutor(
                label="flux_local",
                # Optional: specify path if 'flux' is not in your PATH
                # flux_path="/path/to/bin/flux"
            )
        ]
    )

    with parsl.load(config):
        for sweep in range(num_sweeps):
            print(f"Starting sweep {sweep}")

            state = {
                "alpha": [1] * num_arms,
                "beta": [1] * num_arms,
                "cumulative_regret": 0.0,
                "rounds_completed": 0,
            }

            for start in range(0, num_rounds, round_chunk_size):
                chunk_rounds = min(round_chunk_size, num_rounds - start)

                # Each call returns an AppFuture. Passing that future directly
                # as the next app's state argument creates a dependency chain.
                state = run_experiment(
                    state,
                    str(probabilities_file),
                    chunk_rounds,
                )

            report_filename = report_dir / f"{experiment_size}_sweep_{sweep}.json"
            report_future = write_report(
                state,
                str(probabilities_file),
                experiment_size,
                sweep,
                str(report_filename),
            )
            report_futures.append(report_future)

        # Resolve the report futures before Parsl is unloaded, so worker/app
        # exceptions are raised here rather than being hidden until later.
        reports = [future.result() for future in report_futures]

    print("\n", "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)

    for report in reports:
        print(f"\nSweep: {report['sweep']}")
        print(f"Rounds: {report['rounds']}")
        print(f"Optimal arm: {report['optimal_arm_index']}")
        print(f"Optimal probability: {report['optimal_arm_probability']:.6f}")
        print(f"Most Exploited Arm: {report['top_exploited_arm']}")
        print(f"Total rewards: {report['total_rewards']}")
        print(f"Regret: {report['regret']:.6f}\n")


if __name__ == "__main__":
    size = (
        input("Enter size of experiment (small, med, large, xlarge): ").strip().lower()
    )
    chunk_size = int(input("Enter rounds per Parsl task/chunk: "))
    sweeps = int(input("Enter how many times to run the experiment: "))

    start = time.perf_counter()
    main(
        experiment_size=size,
        round_chunk_size=chunk_size,
        num_sweeps=sweeps,
    )
    end = time.perf_counter()

    print(f"Workflow took {end - start:.2f} seconds")
