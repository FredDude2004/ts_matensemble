import sys
import numpy as np

from matensemble.pipeline import Pipeline

pipe = Pipeline()


@pipe.chore()
def setup_experiment(K, T):
    pass


@pipe.chore(num_tasks=1, cores_per_task=1, gpus_per_task=0, mpi=False)
def bernoulli_thompson_sampling(K, T):
    """Perform general thompson sampling with K arms and T time steps"""
    pass


if __name__ == "__main__":
    main()
