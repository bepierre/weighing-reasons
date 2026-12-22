"""Bootstrap intervals shared by the stages."""
import numpy as np


def bootstrap_ci(v, n, seed, digits=None):
    """[mean, 2.5th, 97.5th percentile] of the mean of v over n resamples with replacement (numpy generator seeded with
    `seed` for each interval, so that one number does not depend on how many others were computed before it); rounded
    to `digits` if given."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    out = [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    return [round(x, digits) for x in out] if digits is not None else out
