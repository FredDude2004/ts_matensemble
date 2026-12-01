import random

K = [10, 100, 1000]

for k in K:
    arm_probabilities = [random.uniform(0.0, 1.0) for _ in range(k)]
    print(arm_probabilities)
