import numpy as np

def metropolis_accept(f_current, f_candidate, temperature):
    """
    Критерий Метрополиса для принятия нового состояния.
    """
    if f_candidate >= f_current:
        return True  # Улучшение всегда принимается
    
    delta = f_candidate - f_current  # Отрицательное число
    acceptance_probability = np.exp(delta / temperature)
    
    return np.random.random() < acceptance_probability