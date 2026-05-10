from scipy.optimize import dual_annealing

def simulated_annealing(objective, bounds, n_iterations=100, 
                        initial_temp=5230, visit_param=2.62):
    """
    Имитация отжига для оптимизации параметров ранжирования.
    
    Использует dual_annealing (обобщённая имитация отжига) из SciPy.
    
    Parameters
    ----------
    objective : callable
        Функция, вычисляющая NDCG@10 для заданных параметров
    bounds : dict
        Словарь {имя_параметра: (нижняя_граница, верхняя_граница)}
    n_iterations : int
        Количество итераций (число оценок целевой функции)
    initial_temp : float
        Начальная температура (5230 по умолчанию)
    visit_param : float
        Параметр посещения (2.62 для распределения Коши)
    
    Returns
    -------
    best_params : dict
        Оптимальные параметры
    best_score : float
        Максимальный NDCG@10
    history : list
        История лучших значений по итерациям
    """
    
    # Преобразование bounds в формат списка кортежей
    param_names = list(bounds.keys())
    bounds_list = [(bounds[name][0], bounds[name][1]) for name in param_names]
    
    # Хранилище для истории
    history = []
    best_value_history = []  # Будет заполняться в callback
    
    def objective_wrapper(x):
        """
        Обёртка для минимизации (так как dual_annealing минимизирует).
        """
        params = dict(zip(param_names, x))
        # Возвращаем -NDCG для минимизации
        return -objective(params)
    
    def callback(x, f, context):
        """
        Callback для записи истории прогресса.
        """
        best_value_history.append(-f)  # Возвращаем к NDCG
    
    # Запуск dual_annealing
    result = dual_annealing(
        func=objective_wrapper,
        bounds=bounds_list,
        maxiter=n_iterations,
        initial_temp=initial_temp,
        visit=visit_param,
        no_local_search=False,  # Включить локальный поиск в конце
        callback=callback,
        seed=42  # Воспроизводимость
    )
    
    best_params = dict(zip(param_names, result.x))
    best_score = -result.fun
    
    return best_params, best_score, best_value_history