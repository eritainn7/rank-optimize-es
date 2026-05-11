from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass
class ElasticsearchConfig:
    """Конфигурация подключения к Elasticsearch"""
    host: str = "localhost"
    port: int = 9200
    scheme: str = "http"
    
    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"

@dataclass
class IndexConfig:
    """Конфигурация индекса"""
    name: str = "hybrid_search_index"
    text_field: str = "text"
    vector_field: str = "vector"
    vector_dimension: int = 384  # Для sentence-transformers 'all-MiniLM-L6-v2'
    doc_id_field: str = "doc_id"

@dataclass
class SearchConfig:
    """Конфигурация поиска"""
    # Параметры RRF
    rrf_rank_constant: int = 60
    rrf_window_size: int = 100
    
    # Параметры гибридного поиска
    knn_weight: float = 0.5  # α — вес семантической компоненты
    bm25_weight: float = 0.5  # 1-α
    
    # Параметры kNN
    knn_k: int = 10
    num_candidates: int = 100
    
    # Параметры запроса
    test_queries_count: int = 50
    results_per_query: int = 10

@dataclass
class OptimizationConfig:
    """Конфигурация оптимизации"""
    # Общие параметры
    n_iterations: int = 100
    n_initial_points: int = 10
    n_repeats: int = 5  # Количество повторных запусков
    
    # Пространство параметров
    param_bounds: Dict[str, Tuple[float, float]] = None
    
    def __post_init__(self):
        if self.param_bounds is None:
            self.param_bounds = {
                'alpha': (0.0, 1.0),           # Вес семантического поиска
                # 'rank_constant': (1.0, 500.0),  # Константа RRF
                # 'window_size': (10.0, 2000.0)   # Размер окна RRF
            }
# Границы параметров для разных режимов
PARAM_BOUNDS_SIMPLE = {
    'alpha': (0.0, 1.0)
}

PARAM_BOUNDS_FULL = PARAM_BOUNDS_SIMPLE.copy()  # Для бесплатной версии используем только alpha

# Параметры для Genetic Algorithm
GA_CONFIG = {
    'pop_size': 50,
    'n_generations': 50,
    'crossover_prob': 0.7,
    'mutation_prob': 0.2,
    'elitism_size': 2
}

# Параметры для Simulated Annealing
SA_CONFIG = {
    'initial_temp': 5230,
    'visit_param': 2.62,
    'no_local_search': False
}

# Параметры для Bayesian Optimization
BO_CONFIG = {
    'acq_func': 'EI',
    'acq_optimizer': 'sampling'
}

# Конфигурация датасетов
DATASET_CONFIG = {
    'nfcorpus': {
        'url': 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip',
        'type': 'beir',
        'queries_count': 50
    },
    'trec-covid': {
        'url': 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip',
        'type': 'beir',
        'queries_count': 50
    }
}

# Границы параметров для разных режимов
PARAM_BOUNDS_SIMPLE = {
    'alpha': (0.0, 1.0)
}

PARAM_BOUNDS_RRF = {
    'alpha': (0.0, 1.0),
    'rank_constant': (1.0, 500.0)
}

PARAM_BOUNDS_FULL = {
    'alpha': (0.0, 1.0),
    'rank_constant': (1.0, 500.0),
    'window_size': (10.0, 2000.0)
}