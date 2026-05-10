import numpy as np

def cauchy_step(current, temperature, bounds):
    """
    Генерация нового состояния на основе распределения Коши.
    Шаг = temperature * tan(π * (random() - 0.5))
    """
    step = temperature * np.tan(np.pi * (np.random.random() - 0.5))
    candidate = current + step
    return np.clip(candidate, bounds[0], bounds[1])