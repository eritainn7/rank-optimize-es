"""
Генетический алгоритм (GA) для оптимизации параметров
"""
import numpy as np
from typing import Dict, Tuple, Callable, List
from deap import base, creator, tools


def genetic_algorithm(objective: Callable,
                      bounds: Dict[str, Tuple[float, float]],
                      n_iterations: int = 100,
                      pop_size: int = 50,
                      crossover_prob: float = 0.7,
                      mutation_prob: float = 0.2,
                      elitism_size: int = 2,
                      random_state: int = 42) -> Tuple[Dict, float, List[float]]:
    """
    Генетический алгоритм для оптимизации параметров
    
    Параметры:
        objective: функция f(params) -> score (максимизируем)
        bounds: словарь с границами параметров
        n_iterations: общее количество итераций (поколений * pop_size)
        pop_size: размер популяции
        crossover_prob: вероятность кроссинговера
        mutation_prob: вероятность мутации
        elitism_size: количество лучших особей в следующем поколении
        random_state: seed
    
    Возвращает:
        best_params: лучшие найденные параметры
        best_score: лучший достигнутый score
        history: история лучших значений
    """
    np.random.seed(random_state)
    
    param_names = list(bounds.keys())
    param_ranges = [bounds[name] for name in param_names]
    
    # Расчёт количества поколений
    n_generations = max(1, n_iterations // pop_size)
    
    # Создание типов для DEAP
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    # Генераторы для каждого параметра
    for i, (name, (low, high)) in enumerate(bounds.items()):
        def gen_param(low_val=low, high_val=high):
            if isinstance(low_val, int) or isinstance(high_val, int):
                return np.random.randint(low_val, high_val + 1)
            return np.random.uniform(low_val, high_val)
        toolbox.register(f"attr_{name}", gen_param)
    
    # Создание особи
    def create_individual():
        return [getattr(toolbox, f"attr_{name}")() for name in param_names]
    
    toolbox.register("individual", tools.initIterate, creator.Individual, create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Оценка фитнесса
    def evaluate(individual):
        params = dict(zip(param_names, individual))
        return (objective(params),)
    
    toolbox.register("evaluate", evaluate)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    
    # Мутация с ограничением границ
    low_limits = [low for low, _ in param_ranges]
    high_limits = [high for _, high in param_ranges]
    
    def mutGaussianBounded(individual, mu=0, sigma=0.1, indpb=0.2):
        for i in range(len(individual)):
            if np.random.random() < indpb:
                individual[i] += np.random.normal(mu, sigma)
                individual[i] = max(individual[i], low_limits[i])
                individual[i] = min(individual[i], high_limits[i])
        return individual,
    
    toolbox.register("mutate", mutGaussianBounded, sigma=0.1, indpb=mutation_prob)
    
    # Статистика
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    
    # Запуск эволюции
    population = toolbox.population(n=pop_size)
    
    # Оценка начальной популяции
    for individual in population:
        toolbox.evaluate(individual)
    
    history = []
    
    for generation in range(n_generations):
        # Отбор
        offspring = toolbox.select(population, len(population) - elitism_size)
        offspring = list(map(toolbox.clone, offspring))
        
        # Кроссинговер
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if np.random.random() < crossover_prob:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values
        
        # Мутация
        for mutant in offspring:
            if np.random.random() < mutation_prob:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # Оценка
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            toolbox.evaluate(ind)
        
        # Элитизм
        best_individuals = tools.selBest(population, elitism_size)
        population[:] = best_individuals + offspring
        
        # История
        record = stats.compile(population)
        history.append(record["max"])
        
        if (generation + 1) % 10 == 0:
            print(f"  Поколение {generation+1}/{n_generations}, "
                  f"лучший NDCG@10: {record['max']:.4f}")
    
    # Лучшее решение
    best_individual = tools.selBest(population, 1)[0]
    best_score = best_individual.fitness.values[0]
    best_params = dict(zip(param_names, best_individual))
    
    return best_params, best_score, history