import numpy as np
import json

probs = {
    "small": repr(np.load("small.npy")),
    "med": repr(np.load("med.npy")),
    "large": repr(np.load("large.npy")),
    "xlarge": repr(np.load("xlarge.npy")),
}

for name, data in probs.items():
    with open(f"{name}.json", "w") as f:
        json.dump(data, f, indent=4)
