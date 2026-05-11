"""
Оценка качества ранжирования (NDCG@10, Precision, Recall)
"""
import logging
import numpy as np
from typing import List, Dict, Set, Tuple
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RankEvaluator:
    """Оценщик качества ранжирования"""
    
    def __init__(self, k: int = 10):
        self.k = k
    
    def dcg(self, relevances: List[int], k: int = None) -> float:
        """
        DCG (Discounted Cumulative Gain)
        DCG@k = Σ (rel_i / log₂(i+1))
        """
        if k is None:
            k = len(relevances)
        
        dcg = 0.0
        for i, rel in enumerate(relevances[:k]):
            if rel > 0:
                dcg += rel / np.log2(i + 2)  # i+2 потому что log₂(1)=0 для i=0
        return dcg
    
    def ndcg(self, ranked_docs: List[str], relevant_docs: Set[str], 
             relevance_grades: Dict[str, int] = None) -> float:
        """
        NDCG@k (Normalized Discounted Cumulative Gain)
        
        Параметры:
            ranked_docs: список ID документов в порядке ранжирования
            relevant_docs: множество релевантных ID документов
            relevance_grades: словарь {doc_id: grade} для graded relevance
        """
        # Формирование вектора релевантности
        relevances = []
        for doc_id in ranked_docs[:self.k]:
            if relevance_grades:
                rel = relevance_grades.get(doc_id, 0)
            else:
                # Бинарная релевантность
                rel = 1 if doc_id in relevant_docs else 0
            relevances.append(rel)
        
        # DCG
        dcg = self.dcg(relevances, self.k)
        
        # IDCG (идеальный порядок)
        ideal_relevances = sorted(relevances, reverse=True)[:self.k]
        idcg = self.dcg(ideal_relevances, self.k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def precision_at_k(self, ranked_docs: List[str], 
                       relevant_docs: Set[str], k: int = None) -> float:
        """Precision@k"""
        if k is None:
            k = self.k
        
        retrieved = set(ranked_docs[:k])
        if len(retrieved) == 0:
            return 0.0
        
        relevant_retrieved = retrieved.intersection(relevant_docs)
        return len(relevant_retrieved) / len(retrieved)
    
    def recall_at_k(self, ranked_docs: List[str], 
                    relevant_docs: Set[str], k: int = None) -> float:
        """Recall@k"""
        if k is None:
            k = self.k
        
        retrieved = set(ranked_docs[:k])
        if len(relevant_docs) == 0:
            return 1.0  # Если нет релевантных, полнота = 1
        
        relevant_retrieved = retrieved.intersection(relevant_docs)
        return len(relevant_retrieved) / len(relevant_docs)
    
    def reciprocal_rank(self, ranked_docs: List[str], 
                        relevant_docs: Set[str]) -> float:
        """MRR (Mean Reciprocal Rank) — позиция первого релевантного"""
        for i, doc_id in enumerate(ranked_docs):
            if doc_id in relevant_docs:
                return 1.0 / (i + 1)
        return 0.0
    
    def evaluate_ranking(self, ranked_docs: List[str], 
                         relevant_docs: Set[str],
                         relevance_grades: Dict[str, int] = None) -> Dict[str, float]:
        """Комплексная оценка ранжирования"""
        return {
            'ndcg@10': self.ndcg(ranked_docs, relevant_docs, relevance_grades),
            'precision@10': self.precision_at_k(ranked_docs, relevant_docs, 10),
            'recall@10': self.recall_at_k(ranked_docs, relevant_docs, 10),
            'recall@100': self.recall_at_k(ranked_docs, relevant_docs, 100),
            'mrr': self.reciprocal_rank(ranked_docs, relevant_docs)
        }


class ExperimentEvaluator:
    """Оценка полного эксперимента"""
    
    def __init__(self, evaluator: RankEvaluator = None):
        self.evaluator = evaluator or RankEvaluator(k=10)
    
    def evaluate_parameters(self, search_function, test_queries: List[Dict],
                           params: Dict) -> float:
        """
        Оценка набора параметров на всех тестовых запросах
        
        Возвращает:
            средний NDCG@10 по всем запросам
        """
        ndcg_scores = []
        
        for query in test_queries:
            # Выполнение поиска с заданными параметрами
            results = search_function(
                query=query['query_text'],
                query_vector=query['query_vector'],
                **params
            )
            
            ranked_docs = [r['doc_id'] for r in results]
            relevant_docs = set(query['relevant_docs'])
            
            score = self.evaluator.ndcg(ranked_docs, relevant_docs)
            ndcg_scores.append(score)
        
        avg_ndcg = np.mean(ndcg_scores)
        return avg_ndcg
    
    def evaluate_optimization_run(self, optimizer_func, search_function,
                                  test_queries: List[Dict], param_bounds: Dict,
                                  n_iterations: int, **optimizer_kwargs) -> Dict:
        """
        Запуск одного прогона оптимизации и возврат всех метрик
        """
        # Целевая функция для оптимизатора
        def objective(params):
            return self.evaluate_parameters(search_function, test_queries, params)
        
        # Запуск оптимизации (должна возвращать best_params, best_score, history)
        best_params, best_score, history = optimizer_func(
            objective=objective,
            bounds=param_bounds,
            n_iterations=n_iterations,
            **optimizer_kwargs
        )
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'history': history,
            'n_iterations': n_iterations
        }