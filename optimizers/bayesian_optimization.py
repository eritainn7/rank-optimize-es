"""
Байесовская оптимизация (Gaussian Process + Expected Improvement)
"""
import numpy as np
from typing import Dict, Tuple, Callable, List
from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args


def bayesian_optimization(objective: Callable, 
                          bounds: Dict[str, Tuple[float, float]],
                          n_iterations: int = 100,
                          n_initial_points: int = 10,
                          acq_func: str = 'EI',
                          random_state: int = 42) -> Tuple[Dict, float, List[float]]:
    """
    Байесовская оптимизация с использованием Gaussian Process
    
    Параметры:
        objective: функция f(params) -> score (максимизируем)
        bounds: словарь с границами параметров
        n_iterations: общее количество итераций
        n_initial_points: количество случайных точек для инициализации GP
        acq_func: acquisition function ('EI', 'PI', 'LCB')
        random_state: seed для воспроизводимости
    
    Возвращает:
        best_params: лучшие найденные параметры
        best_score: лучший достигнутый score
        history: история лучших значений по итерациям
    """
    # Определение пространства параметров
    dimensions = []
    param_names = list(bounds.keys())
    
    for name, (low, high) in bounds.items():
        if isinstance(low, int) or (low == int(low) and high == int(high)):
            dimensions.append(Integer(int(low), int(high), name=name))
        else:
            dimensions.append(Real(low, high, name=name))
    
    # История лучших значений
    history = [0.0] * n_iterations
    
    # Обёртка для минимизации
    @use_named_args(dimensions)
    def objective_wrapper(**params):
        score = objective(params)
        return -score  # Минимизируем отрицательный score
    
    # Функция обратного вызова для отслеживания прогресса
    current_best = -np.inf
    
    def callback(res):
        nonlocal current_best
        # Получаем текущий лучший результат
        best_value = -res.fun
        if best_value > current_best:
            current_best = best_value
        
        # Запись в историю
        iteration = len(res.x_iters) - 1
        if iteration < n_iterations:
            history[iteration] = current_best
    
    # Запуск оптимизации
    result = gp_minimize(
        func=objective_wrapper,
        dimensions=dimensions,
        n_calls=n_iterations,
        n_initial_points=n_initial_points,
        acq_func=acq_func,
        acq_optimizer='sampling',
        random_state=random_state,
        callback=callback,
        verbose=False
    )
    
    # Формирование результата
    best_params = dict(zip(param_names, result.x))
    best_score = -result.fun
    
    return best_params, best_score, history