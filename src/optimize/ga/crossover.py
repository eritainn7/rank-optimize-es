import numpy as np

def blend_crossover(p1, p2, alpha=0.5):
    """
    BLX-α кроссинговер.
    """
    d = abs(p1 - p2)
    low = min(p1, p2) - alpha * d
    high = max(p1, p2) + alpha * d
    return np.random.uniform(low, high)