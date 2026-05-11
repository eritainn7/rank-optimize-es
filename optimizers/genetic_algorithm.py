"""
Генетический алгоритм (GA) с турнирной селекцией и BLX-α кроссинговером
"""
import numpy as np
from typing import Dict, Tuple, Callable, List, Any
from deap import base, creator, tools, algorithms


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
        mutation_prob: вероятность мутации для каждого гена
        elitism_size: количество лучших особей, сохраняемых в следующем поколении
        random_state: seed для воспроизводимости
    
    Возвращает:
        best_params: лучшие найденные параметры
        best_score: лучший достигнутый score
        history: история лучших значений по поколениям
    """
    np.random.seed(random_state)
    
    param_names = list(bounds.keys())
    param_ranges = [bounds[name] for name in param_names]
    
    # Расчёт количества поколений
    n_generations = n_iterations // pop_size
    if n_generations < 1:
        n_generations = 1
        pop_size = n_iterations
    
    # Создание типов для DEAP
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    # Регистрация генераторов для каждого параметра
    def generate_param(low, high):
        return np.random.uniform(low, high)
    
    for i, (name, (low, high)) in enumerate(bounds.items()):
        toolbox.register(f"attr_{name}", generate_param, low, high)
    
    # Создание особи как списка из всех параметров
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     [getattr(toolbox, f"attr_{name}") for name in param_names],
                     n=1)
    
    # Создание популяции
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Оценка фитнесса
    def evaluate(individual):
        params = dict(zip(param_names, individual))
        return (objective(params),)
    
    toolbox.register("evaluate", evaluate)
    
    # Селекция (турнирная)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # Кроссинговер BLX-α
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    
    # Мутация (гауссовская с адаптивной сигмой)
    def mutGaussianAdaptive(individual, mu=0, sigma=0.1, indpb=0.2, 
                            low_limits=None, high_limits=None):
        for i in range(len(individual)):
            if np.random.random() < indpb:
                individual[i] += np.random.normal(mu, sigma)
                # Ограничение границами
                if low_limits and i < len(low_limits):
                    individual[i] = max(individual[i], low_limits[i])
                if high_limits and i < len(high_limits):
                    individual[i] = min(individual[i], high_limits[i])
        return individual,
    
    low_limits = [low for low, _ in param_ranges]
    high_limits = [high for _, high in param_ranges]
    
    toolbox.register("mutate", mutGaussianAdaptive, mu=0, sigma=0.1, 
                     indpb=mutation_prob, low_limits=low_limits, 
                     high_limits=high_limits)
    
    # История лучших значений
    history = []
    
    # Статистика
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)
    
    # Создание начальной популяции
    population = toolbox.population(n=pop_size)
    
    # Оценка начальной популяции
    for individual in population:
        toolbox.evaluate(individual)
    
    # Эволюционный цикл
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
        
        # Оценка новых особей
        invalid_individuals = [ind for ind in offspring if not ind.fitness.valid]
        for individual in invalid_individuals:
            toolbox.evaluate(individual)
        
        # Элитизм
        best_individuals = tools.selBest(population, elitism_size)
        
        # Формирование новой популяции
        population[:] = best_individuals + offspring
        
        # Сбор статистики
        record = stats.compile(population)
        history.append(record["max"])
        
        if (generation + 1) % 10 == 0:
            print(f"  Поколение {generation+1}/{n_generations}, "
                  f"лучший NDCG@10: {record['max']:.4f}")
    
    # Получение лучшего решения
    best_individual = tools.selBest(population, 1)[0]
    best_score = best_individual.fitness.values[0]
    best_params = dict(zip(param_names, best_individual))
    
    return best_params, best_score, history