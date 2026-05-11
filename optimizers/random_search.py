"""
Random Search — базовый алгоритм оптимизации
"""
import numpy as np
from typing import Dict, Tuple, Callable, List


def random_search(objective: Callable, bounds: Dict[str, Tuple[float, float]],
                 n_iterations: int = 100, random_state: int = 42) -> Tuple[Dict, float, List[float]]:
    """
    Random Search для оптимизации параметров
    
    Параметры:
        objective: функция f(params) -> score (максимизируем)
        bounds: словарь с границами параметров
        n_iterations: количество итераций
        random_state: seed для воспроизводимости
    
    Возвращает:
        best_params: лучшие найденные параметры
        best_score: лучший достигнутый score
        history: история лучших значений по итерациям
    """
    np.random.seed(random_state)
    
    param_names = list(bounds.keys())
    param_ranges = [bounds[name] for name in param_names]
    
    best_score = -np.inf
    best_params = None
    history = []
    
    for iteration in range(n_iterations):
        # Генерация случайных параметров
        params = {}
        for name, (low, high) in zip(param_names, param_ranges):
            params[name] = np.random.uniform(low, high)
        
        # Оценка
        score = objective(params)
        
        # Обновление лучшего
        if score > best_score:
            best_score = score
            best_params = params
        
        history.append(best_score)
        
        # Логирование прогресса
        if (iteration + 1) % 20 == 0:
            print(f"  Итерация {iteration+1}/{n_iterations}, "
                  f"лучший NDCG@10: {best_score:.4f}")
    
    return best_params, best_score, history