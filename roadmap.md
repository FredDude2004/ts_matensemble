
# NEXT STEPS
---

* Write Sections 1-5

* Refine the Experiment
  - Make it asynchronous???
  - Create varying wall clock times
  - uniform dist.
  - gaussian dist.
  - gamma dist.
  - rastrigin grein func.
  - user strategies to paralellize this

* Run the respective tests (MatEnsemble, Parsl, JobFlow, extras???)

* Add this section to the paper

```python
import numpy as np
from executorlib import FluxJobExecutor

def calc(i, j, k):
    from mpi4py import MPI
    size = MPI.COMM_WORLD.Get_size()
    rank = MPI.COMM_WORLD.Get_rank()
    return np.array([i, j, k]), size, rank

def init_k():
    return {"k": 3}

with FluxJobExecutor(max_workers=2, init_function=init_k) as p:
    fs = p.submit(calc, 2, j=4)
    print(fs.result())


# stdout
[(array([2, 4, 3]), 2, 0), (array([2, 4, 3]), 2, 1)]
```
