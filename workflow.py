import json
import os
import time

import numpy as np
from pathlib import Path
from scipy.stats import bernoulli, gamma, beta

from lock import DistributedJsonLock, update_shared_json
from matensemble.pipeline import Pipeline
from matensemble.model import Resources
from matensemble.chore import ChoreSpec

pipe = Pipeline()
STATE_PATH = Path("shared/thompson_state.json").resolve()
os.environ["MATENSEMBLE_TS_STATE"] = str(STATE_PATH)

# CHORES
# ------


@pipe.chore()
def evaluate_arm(arm, wallclock_time, true_probabilities):
    probabilities = np.load(Path(true_probabilities).resolve())
    time.sleep(wallclock_time)
    reward = bernoulli.rvs(probabilities[arm])

    return {
        "arm": arm,
        "reward": reward,
    }


@pipe.strategy(
    bolo_list=["evaluate_arm"],
    name="update_distribution",
    inherit_env=True,
)
def update_distribution(result):
    state_path = Path(os.environ["MATENSEMBLE_TS_STATE"])
    print(state_path)
    next_task = None

    # aquire a lock to synchronize the workflow
    with DistributedJsonLock(state_path, timeout=120):
        with open(state_path, "r") as f:
            state = json.load(f)

        arm = result["arm"]
        reward = result["reward"]

        # update the posterior
        state["alpha"][arm] += reward
        state["beta"][arm] += 1 - reward

        state["completed"] += 1

        # check ending conditions
        if state["completed"] < state["time-steps"]:
            theta = beta.rvs(a=state["alpha"], b=state["beta"])

            chosen_arm = int(np.argmax(theta))
            wallclock_time = float(gamma.rvs(a=state["shape"], scale=state["scale"]))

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


# DRIVER
# ------


if __name__ == "__main__":
    size = input("Enter experiment size (small, med, large, xlarge): ").strip().lower()
    intial_batch_size = int(input("Enter the intial batch size: "))
    with open(Path(f"experiements/{size}.json").resolve(), "r") as f:
        state = json.load(f)

    # gamma distribution parameters to simulate differing wallclock times
    state["shape"] = float(input("Enter alpha parameter for gamma dist: "))
    state["scale"] = float(input("Enter theta parameter for gamma dist: "))
    state["completed"] = 0

    state["alpha"] = [1] * state["num_arms"]
    state["beta"] = [1] * state["num_arms"]

    # initial batch
    for _ in range(intial_batch_size):

        # sample from initial prior
        theta = beta.rvs(state["alpha"], state["beta"])
        arm = np.argmax(theta)
        wallclock_time = np.random.gamma(state["shape"], state["scale"])

        evaluate_arm(arm, wallclock_time, state["probabilities"])
        state["completed"] += 1

    state["generated"] = 16

    os.makedirs("shared/", exist_ok=True)
    with open("shared/thompson_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)

    future = pipe.submit(buffer_time=0.0, adaptive=True)
