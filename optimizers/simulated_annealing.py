"""
Имитация отжига (Simulated Annealing) с dual annealing
"""
import numpy as np
from typing import Dict, Tuple, Callable, List
from scipy.optimize import dual_annealing


def simulated_annealing(objective: Callable,
                        bounds: Dict[str, Tuple[float, float]],
                        n_iterations: int = 100,
                        initial_temp: float = 5230.0,
                        visit_param: float = 2.62,
                        no_local_search: bool = False,
                        random_state: int = 42) -> Tuple[Dict, float, List[float]]:
    """
    Имитация отжига с использованием dual annealing (SciPy)
    
    Параметры:
        objective: функция f(params) -> score (максимизируем)
        bounds: словарь с границами параметров
        n_iterations: максимальное количество итераций
        initial_temp: начальная температура (высокая → широкий поиск)
        visit_param: параметр посещения (2.62 для распределения Коши)
        no_local_search: отключить локальный поиск в конце
        random_state: seed для воспроизводимости
    
    Возвращает:
        best_params: лучшие найденные параметры
        best_score: лучший достигнутый score
        history: история лучших значений по итерациям
    """
    # Преобразование bounds в формат списка
    param_names = list(bounds.keys())
    bounds_list = [(bounds[name][0], bounds[name][1]) for name in param_names]
    
    # История лучших значений
    history = []
    current_best = -np.inf
    
    def objective_wrapper(x):
        """Обёртка для минимизации"""
        nonlocal current_best
        params = dict(zip(param_names, x))
        score = objective(params)
        
        # Обновление лучшего значения
        if score > current_best:
            current_best = score
        
        history.append(current_best)
        
        return -score  # Минимизация
    
    def callback(x, f, context):
        """Callback для отслеживания прогресса"""
        iteration = len(history)
        if iteration % 20 == 0:
            print(f"  Итерация {iteration}/{n_iterations}, "
                  f"лучший NDCG@10: {current_best:.4f}")
    
    # Запуск оптимизации
    result = dual_annealing(
        func=objective_wrapper,
        bounds=bounds_list,
        maxiter=n_iterations,
        initial_temp=initial_temp,
        visit=visit_param,
        no_local_search=no_local_search,
        callback=callback,
        seed=random_state
    )
    
    best_params = dict(zip(param_names, result.x))
    best_score = -result.fun
    
    return best_params, best_score, history