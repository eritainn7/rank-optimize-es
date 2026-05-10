from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args

def bayesian_optimization(objective, bounds, n_calls=100, n_initial_points=10):
    """
    Байесовская оптимизация параметров ранжирования.
    
    Parameters
    ----------
    objective : callable
        Функция, вычисляющая -NDCG@10 для заданных параметров
    bounds : dict
        Словарь {имя_параметра: (нижняя_граница, верхняя_граница)}
    n_calls : int
        Общее количество итераций (включая начальные)
    n_initial_points : int
        Количество случайных точек для первоначальной инициализации GP
    
    Returns
    -------
    best_params : dict
        Оптимальные параметры
    best_score : float
        Максимальный NDCG@10
    """
    # Определение пространства параметров
    dimensions = [
        Real(bounds[name][0], bounds[name][1], name=name)
        for name in bounds.keys()
    ]
    
    # Обёртка для scikit-optimize (минимизация → максимизация)
    @use_named_args(dimensions)
    def objective_wrapper(**params):
        return -objective(params)  # Минимизируем отрицательный NDCG
    
    # Запуск оптимизации
    result = gp_minimize(
        func=objective_wrapper,
        dimensions=dimensions,
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        acq_func='EI',              # Expected Improvement
        acq_optimizer='sampling',   # Сэмплинг для максимизации EI
        random_state=42             # Воспроизводимость
    )
    
    # Формирование результата
    best_params = dict(zip(bounds.keys(), result.x))
    best_score = -result.fun  # Возвращаем к исходному знаку
    
    return best_params, best_score