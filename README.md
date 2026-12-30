# Thompson Sampling Using MatEnsemble

Benchmarking problem for MatEnsemble. We will also use the same
problem to compare MatEnsemble against other workflow management systems.

The problem uses Bernoulli Thompson Sampling. We start with a simple configuration and scale it up
to see how well the workflow handles larger workloads.

## Experiment Configuration

There are four experiment sizes: Small, Medium, Large, and X-Large. Each size determines three things:

- **K:** The number of arms in each Thompson Sampling problem.
- **T:** The number of time steps (rounds) in each problem.
- **Number of problems:** The number of independent Thompson Sampling problems to run.

| Size      | K     | T         | Number of problems |
|---|---:|---:|---:|
| Small     | 10    | 1,000     | 100                |
| Medium    | 100   | 10,000    | 1,000              |
| Large     | 1,000 | 100,000   | 1,000              |
| X-Large   | 1,000 | 1,000,000 | 10,000             |

Each problem is independent and has its own randomly generated arm probabilities (stored in the
probabilities directory). Thompson Sampling runs on each problem separately, attempting to identify
the arm with the highest probability of success.

For example, the Small configuration runs 100 independent problems. Each problem has 10 arms and
runs for 1,000 rounds.

## Scaling the Experiment

The number of problems is configurable, so you can choose how many independent Thompson Sampling
problems to run. This allows us to control how much parallel work is available and scale the
experiment beyond the default configurations.

The experiment is also divided into smaller chunks of rounds. Chunks belonging to the same problem
must run sequentially because each chunk depends on the results of the previous one. However,
different problems are independent and can run in parallel.

This gives us a way to experiment with different problem sizes, numbers of independent tasks, and
chunk sizes when benchmarking MatEnsemble.
