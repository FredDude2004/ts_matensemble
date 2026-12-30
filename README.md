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

There are four experiment sizes: Small, Medium, Large, and X-Large where:

- **K:** The number of arms in each Thompson Sampling problem.
- **T:** The number of time steps in each problem.

| Size      | K     | T         |
|---:|---:|---:|
| Small     | 10    | 100       |
| Medium    | 100   | 1,000     |
| Large     | 1,000 | 10,000    |
| X-Large   | 1,000 | 100,000   |

Each arm has a randomly assigned probability of giving a reward. These probabilities are stored in
the probabilities directory.

At the beginning, the workflow tries every arm once. After that, Thompson Sampling uses the results
to decide which arm to try next.

## Results

At the end of the experiment, a report is created in the reports, directory which includes:

- Best arm: The arm with the highest actual chance of giving a reward.
- Most exploited arm: The arm selected most often by Thompson Sampling.
- Total rewards: The number of successful pulls.
- Regret: The expected rewards lost by not always choosing the best arm.

There are adaptations of the same workflow that work with Parsl, JobFlow and Executorlib which will
be compared with MatEnsemble.

