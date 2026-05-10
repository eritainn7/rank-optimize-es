import numpy as np

def tournament_selection(population, fitnesses, tournament_size=3):
    """
    Выбирает лучшую особь из случайно выбранных tournament_size особей.
    """
    selected = []
    for _ in range(len(population)):
        tournament_indices = np.random.choice(len(population), tournament_size)
        best_idx = max(tournament_indices, key=lambda i: fitnesses[i])
        selected.append(population[best_idx])
    return selected