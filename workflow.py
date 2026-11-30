import sys
import random
import numpy as np

from matensemble.pipeline import Pipeline
import probabilities

from .arms import *

pipe = Pipeline()
rng = random.Random(sys.argv[0])


@pipe.chore()
def setup_experiment(K, T):
    pass


@pipe.chore()
def bernoulli_thompson_sampling(alpha, beta):
    """Perform general thompson sampling with K arms and T time steps"""
    theta = []

    for i in range(len(probabilities)):
        theta.append(np.random.beta(alpha[i], beta[i]))

    chosen_arm = np.argmax(theta)

    reward = 1 if np.random.random() < probabilities[chosen_arm] else 0

    return chosen_arm, reward


@pipe.chore()
def update_distribution(alpha, beta, chosen_arm, reward):
    if reward == 1:
        alpha[chosen_arm] += 1
    else:
        beta[chosen_arm] += 1

    return alpha, beta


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
