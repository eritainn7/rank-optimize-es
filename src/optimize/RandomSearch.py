import numpy as np
import pandas as pd
from typing import List, Tuple, Callable, Dict
import json
from Trial import OptimizationTrial

class RandomSearch:
    """
    Random Search оптимизатор для параметров гибридного поиска.
    
    Особенности:
    - Сохраняет полную историю всех итераций
    - Поддерживает воспроизводимость (seed)
    - Логирует лучшие результаты на каждой итерации
    - Экспорт результатов для визуализации
    """
    
    def __init__(
        self,
        bounds: Dict[str, Tuple[float, float]],
        n_iterations: int = 100,
        random_seed: int = 42,
        maximize: bool = True
    ):
        """
        Args:
            bounds: Словарь {имя_параметра: (min, max)}
            n_iterations: Количество итераций
            random_seed: Seed для воспроизводимости
            maximize: Максимизировать (True) или минимизировать (False) целевую функцию
        """
        self.bounds = bounds
        self.n_iterations = n_iterations
        self.maximize = maximize
        self.sign = 1 if maximize else -1
        
        # Устанавливаем seed для воспроизводимости
        np.random.seed(random_seed)
        self.random_seed = random_seed
        
        # Хранилище результатов
        self.history: List[OptimizationTrial] = []
        self.best_params: Dict[str, float] = None
        self.best_score: float = -np.inf if maximize else np.inf
        
        # Счётчик вызовов objective (может быть полезен для бюджетных ограничений)
        self.n_calls = 0
        
    def _sample_params(self) -> Dict[str, float]:
        """Случайная генерация вектора параметров"""
        params = {}
        for name, (low, high) in self.bounds.items():
            params[name] = np.random.uniform(low, high)
        return params
    
    def _update_best(self, params: Dict[str, float], score: float) -> bool:
        """Обновление лучшего решения"""
        is_better = (score > self.best_score) if self.maximize else (score < self.best_score)
        
        if is_better:
            self.best_score = score
            self.best_params = params.copy()
            return True
        return False
    
    def optimize(
        self,
        objective: Callable[[Dict[str, float]], float],
        verbose: bool = True,
        callback: Callable[[OptimizationTrial], None] = None
    ) -> Tuple[Dict[str, float], float, List[OptimizationTrial]]:
        """
        Запуск процесса оптимизации.
        
        Args:
            objective: Целевая функция, принимающая params: Dict и возвращающая float (score)
            verbose: Печатать прогресс
            callback: Функция обратного вызова для каждого триала
            
        Returns:
            (лучшие параметры, лучший скор, полная история)
        """
        print(f"\n🚀 Запуск Random Search")
        print(f"   Параметры: {list(self.bounds.keys())}")
        print(f"   Итераций: {self.n_iterations}")
        print(f"   Seed: {self.random_seed}")
        print("-" * 50)
        
        for iteration in range(self.n_iterations):
            # 1. Генерация случайных параметров
            params = self._sample_params()
            
            # 2. Вычисление целевой функции
            score = objective(params)
            self.n_calls += 1
            
            # 3. Сохранение истории
            trial = OptimizationTrial(
                iteration=iteration,
                params=params,
                score=score
            )
            self.history.append(trial)
            
            # 4. Обновление лучшего решения
            is_new_best = self._update_best(params, score)
            
            # 5. Логирование
            if verbose and (iteration % max(1, self.n_iterations // 20) == 0 or is_new_best):
                best_marker = "⭐ НОВЫЙ BEST!" if is_new_best else ""
                print(f"  Iter {iteration:3d}: score = {score:.6f}, "
                      f"params = {self._format_params(params)}{best_marker}")
            
            # 6. Обратный вызов (для визуализации в реальном времени)
            if callback:
                callback(trial)
        
        print("-" * 50)
        print(f"✅ Оптимизация завершена")
        print(f"   Лучший score: {self.best_score:.6f}")
        print(f"   Лучшие параметры: {self._format_params(self.best_params)}")
        
        return self.best_params, self.best_score, self.history
    
    def _format_params(self, params: Dict[str, float]) -> str:
        """Форматирование параметров для вывода"""
        return ", ".join([f"{k}={v:.4f}" for k, v in params.items()])
    
    def get_history_dataframe(self) -> pd.DataFrame:
        """Получить историю в виде DataFrame для анализа и визуализации"""
        records = []
        for trial in self.history:
            record = {
                'iteration': trial.iteration,
                'score': trial.score,
                'is_best': trial.score == self.best_score,
                'cumulative_best': self._get_cumulative_best(trial.iteration)
            }
            # Добавляем параметры как отдельные колонки
            for param_name, param_value in trial.params.items():
                record[f'param_{param_name}'] = param_value
            records.append(record)
        
        df = pd.DataFrame(records)
        return df
    
    def _get_cumulative_best(self, iteration: int) -> float:
        """Лучший score на момент итерации (для построения learning curve)"""
        scores_up_to_iter = [t.score for t in self.history[:iteration + 1]]
        return max(scores_up_to_iter) if self.maximize else min(scores_up_to_iter)
    
    def export_results(self, filepath: str):
        """Экспорт результатов в JSON для последующего анализа"""
        results = {
            'algorithm': 'RandomSearch',
            'config': {
                'bounds': self.bounds,
                'n_iterations': self.n_iterations,
                'random_seed': self.random_seed,
                'maximize': self.maximize
            },
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_calls': self.n_calls,
            'history': [t.to_dict() for t in self.history]
        }
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📁 Результаты экспортированы в {filepath}")
    
    @staticmethod
    def load_results(filepath: str) -> Dict:
        """Загрузка ранее сохранённых результатов"""
        with open(filepath, 'r') as f:
            return json.load(f)