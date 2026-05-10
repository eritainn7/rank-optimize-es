import numpy as np
from deap import base, creator, tools, algorithms

def genetic_algorithm(objective, bounds, pop_size=50, n_generations=50, 
                      crossover_prob=0.7, mutation_prob=0.2, elitism_size=2):
    """
    Генетический алгоритм для оптимизации параметров ранжирования.
    
    Parameters
    ----------
    objective : callable
        Функция, вычисляющая NDCG@10 для заданных параметров
    bounds : dict
        Словарь {имя_параметра: (нижняя_граница, верхняя_граница)}
    pop_size : int
        Размер популяции (количество особей в поколении)
    n_generations : int
        Количество поколений (итераций эволюции)
    crossover_prob : float
        Вероятность кроссинговера (0.5-0.9 типичное значение)
    mutation_prob : float
        Вероятность мутации для каждого гена (0.1-0.3 типичное значение)
    elitism_size : int
        Количество лучших особей, переходящих в следующее поколение без изменений
    
    Returns
    -------
    best_individual : list
        Лучший найденный вектор параметров
    best_fitness : float
        Максимальный NDCG@10
    history : list
        История лучших значений фитнесса по поколениям
    """
    
    # 1. ОПРЕДЕЛЕНИЕ ТИПОВ И ОПЕРАТОРОВ
    
    # Создание класса для максимизации фитнесса
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    # Создание класса для особи (список значений параметров)
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    # Регистрация генераторов для каждого параметра
    param_names = list(bounds.keys())
    for name, (low, high) in bounds.items():
        # Для непрерывных параметров (α, weight)
        toolbox.register(f"attr_{name}", np.random.uniform, low, high)
    
    # Создание особи как списка из всех параметров
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     [getattr(toolbox, f"attr_{name}") for name in param_names],
                     n=1)
    
    # Создание популяции из N особей
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # 2. ОПЕРАТОРЫ ЭВОЛЮЦИИ
    
    # Оценка фитнесса (запуск Elasticsearch запросов)
    def evaluate(individual):
        params = dict(zip(param_names, individual))
        return (objective(params),)  # DEAP ожидает кортеж
    
    toolbox.register("evaluate", evaluate)
    
    # Селекция: турнирная (размер турнира = 3)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # Кроссинговер: BLX-α (Blend Crossover)
    # Потомок рождается в интервале [min(p1,p2)-α·d, max(p1,p2)+α·d]
    # где d = |p1 - p2|, α = 0.5
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    
    # Мутация: гауссовская (добавление нормального шума)
    # sigma = 0.1 (10% от диапазона), indpb = mutation_prob
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, 
                     indpb=mutation_prob)
    
    # 3. ЗАПУСК ЭВОЛЮЦИИ
    
    # Создание начальной популяции
    population = toolbox.population(n=pop_size)
    
    # Статистика для отслеживания прогресса
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    
    # История лучших значений
    history = []
    
    # Эволюционный цикл
    for generation in range(n_generations):
        # Отбор родителей
        offspring = toolbox.select(population, len(population) - elitism_size)
        
        # Клонирование для предотвращения побочных эффектов
        offspring = list(map(toolbox.clone, offspring))
        
        # Кроссинговер
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if np.random.random() < crossover_prob:
                toolbox.mate(child1, child2)
                # Удаление старых значений фитнесса
                del child1.fitness.values
                del child2.fitness.values
        
        # Мутация
        for mutant in offspring:
            if np.random.random() < mutation_prob:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # Оценка новых особей
        invalid_individuals = [ind for ind in offspring if not ind.fitness.valid]
        for individual in invalid_individuals:
            toolbox.evaluate(individual)
        
        # Элитизм: сохранение лучших
        best_individuals = tools.selBest(population, elitism_size)
        
        # Формирование новой популяции
        population[:] = best_individuals + offspring
        
        # Сбор статистики
        record = stats.compile(population)
        history.append(record["max"])
        
        # Вывод прогресса (опционально)
        print(f"Поколение {generation+1}: Лучший фитнесс = {record['max']:.4f}, "
              f"Средний = {record['avg']:.4f}")
    
    # Возврат лучшего решения
    best_individual = tools.selBest(population, 1)[0]
    best_fitness = best_individual.fitness.values[0]
    best_params = dict(zip(param_names, best_individual))
    
    return best_params, best_fitness, history