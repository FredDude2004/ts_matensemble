import sys
import random
import numpy as np

from matensemble.pipeline import Pipeline
import probabilities

from .arms import *

pipe = Pipeline()
rng = random.Random(sys.argv[0])

def thompson_sampling(
    probabilities: str, alpha: np.array, beta: np.array, rng
):
    """Select an arm and observe its Bernoulli reward."""

    theta = rng.beta(alpha, beta)

    chosen_arm = int(np.argmax(theta))

    reward = int(rng.random() < probabilities[chosen_arm])

    return chosen_arm, reward


def update_distribution(alpha: np.array, beta:np.array, chosen_arm: int, reward: int):
    """Update the posterior distribution for the selected arm."""

    if reward == 1:
        alpha[chosen_arm] += 1
    else:
        beta[chosen_arm] += 1


@pipe.chore()
def setup_experiment(K, T):
    pass


@pipe.chore()
def run_experiment(state, probabilities_file, num_rounds):
    """Perform general thompson sampling with K arms and T time steps"""
    probabilities = np.load(probabilities_file)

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
                "Usage: python workflow.py [small, medium, large, extra_large]"
            )


def main(experiment_size):
    experiment = get_experiment(experiment_size)

    global probabilities = experiment["K"]
    T = experiment["T"]

    print("Number of arms:", len(probabilities))
    print("Number of rounds:", T)

    global alpha = [len(probabilities) * 1]
    global beta = [len(probabilities) * 1]

    for _ in range(T):
        chosen_arm, reward = bernoulli_thompson_sampling(alpha=alpha, beta=beta)
        update_distribution(alpha=alpha, beta=beta, chosen_arm=chosen_arm, reward=reward)


if __name__ == "__main__":
    """Run the experiement with seed= and size={small, med, large, xlarge}"""
    main()
