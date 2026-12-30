import argparse
import json
import os
import time

import numpy as np

from pathlib import Path

from lock import DistributedJsonLock, update_shared_json
from matensemble.pipeline import Pipeline
from matensemble.model import Resources
from matensemble.chore import ChoreSpec

pipe = Pipeline(
    reserve_broker_node=False,
    controller_cores=0,
)
STATE_PATH = Path("shared/thompson_state.json").resolve()
os.environ["MATENSEMBLE_TS_STATE"] = str(STATE_PATH)

# CHORES
# ------


@pipe.chore()
def evaluate_arm(arm, wallclock_time, true_probabilities):
    probabilities = np.load(Path(true_probabilities).resolve())
    arm_prob = probabilities[arm]

    rng = np.random.default_rng()
    reward = int(rng.binomial(n=1, p=arm_prob))

    time.sleep(wallclock_time)

    return {
        "arm": arm,
        "arm_prob": arm_prob,
        "reward": reward,
    }


@pipe.strategy(
    bolo_list=["evaluate_arm"],
    inherit_env=True,
    control_side=True,
)
def update_distribution(result):
    state_path = Path(os.environ["MATENSEMBLE_TS_STATE"])

    next_task = None

    # aquire a lock to synchronize the workflow
    with DistributedJsonLock(state_path, timeout=120):
        with open(state_path, "r") as f:
            state = json.load(f)

        arm = result["arm"]
        reward = result["reward"]

        # Update posterior
        state["alpha"][arm] += reward
        state["beta"][arm] += 1 - reward

        state["completed"] += 1
        state["regret"] += state["best_probability"] - result["arm_prob"]

        next_task = None

        if state["generated"] < state["time-steps"]:
            rng = np.random.default_rng()

            theta = rng.beta(state["alpha"], state["beta"])

            chosen_arm = int(np.argmax(theta))
            wallclock_time = float(
                rng.gamma(shape=state["shape"], scale=state["scale"])
            )

            state["generated"] += 1

            next_task = (chosen_arm, wallclock_time)

        update_shared_json(state_path, state)

    if next_task is None:
        return None

    # spawn the next chore using thompson sampling
    return ChoreSpec(
        args=(
            next_task[0],
            next_task[1],
            state["probabilities"],
        ),
        kwargs={},
        qualname="evaluate_arm",
        resources=Resources(),
        nice=0,
    )


def write_report():
    with open(os.environ["MATENSEMBLE_TS_STATE"], "r") as f:
        state = json.load(f)

    probabilities = np.load(state["probabilities"])
    pulls = np.array([a + b - 2 for a, b in zip(state["alpha"], state["beta"])])

    total_pulls = int(pulls.sum())
    rewards = int(sum(state["alpha"]) - state["num_arms"])
    best_arm = int(np.argmax(probabilities)) + 1
    top_arm = int(np.argmax(pulls)) + 1

    regret = state["regret"]
    avg_regret = regret / total_pulls

    report = f"""
THOMPSON SAMPLING REPORT
========================

Best arm: Arm {best_arm} (true probability: {probabilities[best_arm-1]:.4f})
The arm with the highest actual probability of reward.

Most exploited arm: Arm {top_arm} ({pulls[top_arm-1]} pulls)
The arm Thompson Sampling selected most frequently.

Total rewards: {rewards}/{total_pulls} ({rewards/total_pulls:.2%})
The overall success rate of the experiment.

Cumulative regret: {regret:.4f}
Total expected reward lost from selecting suboptimal arms.

Average regret: {avg_regret:.4f}
Expected reward lost per decision. Lower is better.

FULL EXPERIMENT STATE
=====================
{json.dumps(state, indent=4)}
"""

    Path("reports").mkdir(exist_ok=True)
    Path("reports/thompson_report.txt").write_text(report)
    print(report)


# DRIVER
# ------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run experiment with gamma distribution parameters."
    )

    # Positional argument restricted to specific choices
    parser.add_argument(
        "size",
        type=str.lower,
        choices=["small", "med", "large", "xlarge"],
        help="Experiment size (small, med, large, xlarge)",
    )

    # Positional float arguments for alpha and theta
    parser.add_argument(
        "shape", type=float, help="Alpha parameter (shape) for gamma dist"
    )
    parser.add_argument(
        "scale", type=float, help="Theta parameter (scale) for gamma dist"
    )

    args = parser.parse_args()

    # Load JSON using the parsed size argument
    with open(Path(f"experiements/{args.size}.json").resolve(), "r") as f:
        state = json.load(f)

    # Assign parsed floats directly
    state["shape"] = args.shape
    state["scale"] = args.scale

    state["regret"] = 0.0
    state["completed"] = 0
    state["generated"] = 0

    state["alpha"] = [1] * state["num_arms"]
    state["beta"] = [1] * state["num_arms"]

    rng = np.random.default_rng()

    # initial batch explore each arm at least once
    for i in range(state["num_arms"]):
        wallclock_time = rng.gamma(state["shape"], state["scale"])
        evaluate_arm(i, wallclock_time, state["probabilities"])

        state["generated"] += 1

    os.makedirs("shared/", exist_ok=True)
    with open("shared/thompson_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)

    future = pipe.submit(buffer_time=0.0, adaptive=True)
    pipe.results(timeout=1_000_000)
    write_report()
