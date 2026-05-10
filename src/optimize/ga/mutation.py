import numpy as np

def gaussian_mutation(gene, sigma=0.1, low=0, high=1):
    """
    Добавляет гауссовский шум к значению гена.
    """
    mutated = gene + np.random.normal(0, sigma)
    return np.clip(mutated, low, high)  # Ограничение допустимыми границами