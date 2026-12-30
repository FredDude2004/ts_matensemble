# Thompson Sampling Using MatEnsemble

This is a benchmarking problem for MatEnsemble. We will also use the same
problem to compare MatEnsemble against other workflow management systems.

The problem uses Bernoulli Thompson Sampling. We start with a simple configuration and scale it up
to see how well the workflow handles larger workloads.

## Problem Statement

A gambler enters a casino and sits down at a slot machine with multiple levers, or arms, that can be
pulled. When pulled, an arm produces a random payout drawn independently of the past. Because the
distribution of payouts corresponding to each arm is not listed, the player can learn it only by
experimenting. As the gambler learns about the arms’ payouts, she faces a dilemma: in the immediate
future she expects to earn more by exploiting arms that yielded high payouts in the past, but by
continuing to explore alternative arms she may learn how to earn higher payouts in the future. Can
she develop a sequential strategy for pulling arms that balances this tradeoff and maximizes the
cumulative payout earned?

Suppose there are K actions, and when played, any action yields either a success or a failure.
Action $k ∈ \lbrace1, ..., K\rbrace$ produces a success with probability $θ_k ∈ [0, 1]$. The success
probabilities $(θ_1, .., θ_K)$ are unknown to the agent, but are fixed over time, and therefore can be
learned by experimentation. The objective, roughly speaking, is to maximize the cumulative number of
successes over T periods, where T is relatively large compared to the number of arms K.

https://web.stanford.edu/~bvr/pubs/TS_Tutorial.pdf

## Experiment

There are four experiment sizes: Small, Medium, Large, and X-Large. Each size determines three things:

- **K:** The number of arms in each Thompson Sampling problem.
- **T:** The number of time steps (rounds) in each problem.
- **Number of problems:** The number of independent Thompson Sampling problems to run.

| Size      | K     | T         | Number of problems |
|---|---:|---:|---:|
| Small     | 10    | 100       | 100                |
| Medium    | 100   | 1,000     | 1,000              |
| Large     | 1,000 | 10,000    | 1,000              |
| X-Large   | 1,000 | 100,000   | 10,000             |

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
