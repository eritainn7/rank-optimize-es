"""
Запуск и управление экспериментами
"""
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict

import numpy as np
import pandas as pd

from elasticsearch_client import ElasticsearchClient
from data_loader import DataLoader
from evaluator import ExperimentEvaluator, RankEvaluator
from config import (
    ElasticsearchConfig, IndexConfig, SearchConfig, OptimizationConfig,
    GA_CONFIG, SA_CONFIG, BO_CONFIG, PARAM_BOUNDS_SIMPLE, PARAM_BOUNDS_FULL
)

# Импорт оптимизаторов
from optimizers.random_search import random_search
from optimizers.bayesian_optimization import bayesian_optimization
from optimizers.genetic_algorithm import genetic_algorithm
from optimizers.simulated_annealing import simulated_annealing

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Управление запуском экспериментов"""
    
    def __init__(self, results_dir: str = "results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        self.es_config = ElasticsearchConfig()
        self.index_config = IndexConfig()
        self.search_config = SearchConfig()
        self.optim_config = OptimizationConfig()
        
        self.es_client = None
        self.data_loader = None
        self.evaluator = None
    
    def setup(self, dataset_name: str = 'nfcorpus', 
              force_reindex: bool = False) -> bool:
        """
        Настройка экспериментального стенда
        """
        try:
            # Инициализация клиентов
            self.es_client = ElasticsearchClient(self.es_config, self.index_config)
            self.data_loader = DataLoader(self.index_config)
            self.evaluator = ExperimentEvaluator(RankEvaluator(k=10))
            
            # Создание индекса
            success = self.es_client.create_index(force_recreate=force_reindex)
            if not success:
                logger.error("Failed to create index")
                return False
            
            # Загрузка датасета
            documents, test_queries = self.data_loader.load_beir_dataset(dataset_name)
            
            if len(documents) == 0:
                # Если BEIR не загрузился, используем синтетический
                logger.warning("No BEIR data, using synthetic dataset")
                documents, test_queries = self.data_loader.create_synthetic_dataset(
                    num_docs=1000, num_queries=50
                )
            
            # Индексация документов
            indexed = self.es_client.index_documents(documents)
            logger.info(f"Indexed {indexed} documents")
            
            # Сохранение тестовых запросов
            self.test_queries = test_queries
            
            logger.info(f"Setup complete. {len(self.test_queries)} test queries ready.")
            return True
            
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            return False
    
    def get_search_function(self, search_mode: str = 'rrf'):
        """
        Возвращает функцию поиска для заданного режима
        """
        def search_rrf(query, query_vector, alpha, rank_constant=60, window_size=100):
            return self.es_client.hybrid_search_rrf(
                query=query,
                query_vector=query_vector,
                alpha=alpha,
                rank_constant=int(rank_constant),
                rank_window_size=int(window_size),
                size=10
            )
        
        def search_linear(query, query_vector, alpha):
            return self.es_client.hybrid_search_linear(
                query=query,
                query_vector=query_vector,
                alpha=alpha,
                size=10
            )
        
        if search_mode == 'rrf':
            return search_rrf
        else:
            return search_linear
    
    def run_single_experiment(self, optimizer_name: str, 
                              search_mode: str = 'rrf',
                              n_iterations: int = 100,
                              n_repeat: int = 1) -> Dict[str, Any]:
        """
        Запуск одного эксперимента с заданным оптимизатором
        """
        optimizers = {
            'random_search': random_search,
            'bayesian': bayesian_optimization,
            'genetic': genetic_algorithm,
            'annealing': simulated_annealing
        }
        
        optimizer_kwargs = {
            'random_search': {'n_iterations': n_iterations},
            'bayesian': {'n_iterations': n_iterations, 'n_initial_points': 10},
            'genetic': {**GA_CONFIG, 'n_iterations': n_iterations},
            'annealing': {**SA_CONFIG, 'n_iterations': n_iterations}
        }
        
        if optimizer_name not in optimizers:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        optimizer = optimizers[optimizer_name]
        kwargs = optimizer_kwargs[optimizer_name]
        
        # Поисковая функция
        search_func = self.get_search_function(search_mode)
        
        # Границы параметров
        if search_mode == 'linear':
            param_bounds = PARAM_BOUNDS_SIMPLE
        else:
            param_bounds = PARAM_BOUNDS_FULL
        
        # Целевая функция
        def objective(params):
            return self.evaluator.evaluate_parameters(
                search_func, self.test_queries, params
            )
        
        # Запуск оптимизации
        start_time = time.time()
        best_params, best_score, history = optimizer(
            objective=objective,
            bounds=param_bounds,
            **kwargs
        )
        elapsed_time = time.time() - start_time
        
        return {
            'optimizer': optimizer_name,
            'search_mode': search_mode,
            'n_iterations': n_iterations,
            'best_params': best_params,
            'best_score': best_score,
            'history': history,
            'time_seconds': elapsed_time
        }
    
    def run_full_experiments(self, n_repeats: int = 5,
                            search_mode: str = 'rrf',
                            n_iterations: int = 100) -> pd.DataFrame:
        """
        Запуск полного набора экспериментов с повторениями
        """
        optimizers = ['random_search', 'bayesian', 'genetic', 'annealing']
        results = []
        
        logger.info(f"Starting full experiments: {n_repeats} repeats x {len(optimizers)} optimizers")
        logger.info(f"Search mode: {search_mode}, iterations: {n_iterations}")
        
        for repeat in range(n_repeats):
            logger.info(f"\n=== Repeat {repeat + 1}/{n_repeats} ===")
            
            for opt_name in optimizers:
                logger.info(f"  Running {opt_name}...")
                
                result = self.run_single_experiment(
                    optimizer_name=opt_name,
                    search_mode=search_mode,
                    n_iterations=n_iterations,
                    n_repeat=repeat
                )
                result['repeat'] = repeat
                results.append(result)
                
                logger.info(f"    Best NDCG@10: {result['best_score']:.4f}")
                logger.info(f"    Best params: {result['best_params']}")
                logger.info(f"    Time: {result['time_seconds']:.1f}s")
        
        # Сохранение результатов
        df = pd.DataFrame(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        df.to_csv(self.results_dir / f"experiment_results_{timestamp}.csv", index=False)
        
        # Сохранение полных историй
        histories = {}
        for result in results:
            key = f"{result['optimizer']}_rep{result['repeat']}"
            histories[key] = result['history']
        
        with open(self.results_dir / f"histories_{timestamp}.json", 'w') as f:
            json.dump(histories, f)
        
        return df
    
    def cleanup(self):
        """Очистка ресурсов"""
        if self.es_client:
            self.es_client.close()
            logger.info("Cleanup complete")