"""
Клиент для работы с Elasticsearch (совместим с ES 8.x, БЕСПЛАТНАЯ версия)
"""
import logging
from typing import List, Dict, Any, Optional

from elasticsearch import Elasticsearch, exceptions
from elasticsearch.helpers import bulk

from config import ElasticsearchConfig, IndexConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElasticsearchClient:
    """Клиент для взаимодействия с Elasticsearch (бесплатная версия)"""
    
    def __init__(self, config: ElasticsearchConfig = None, 
                 index_config: IndexConfig = None):
        self.config = config or ElasticsearchConfig()
        self.index_config = index_config or IndexConfig()
        self.client = None
        self._connect()
    
    def _connect(self):
        """Установка соединения с ES"""
        try:
            self.client = Elasticsearch(
                self.config.url,
                verify_certs=False,
                request_timeout=30,
                max_retries=3,
                retry_on_timeout=True,
                headers={"Content-Type": "application/json"}
            )
            
            info = self.client.info()
            logger.info(f"✓ Connected to Elasticsearch at {self.config.url}")
            logger.info(f"  Version: {info['version']['number']}")
            
        except Exception as e:
            logger.error(f"✗ Failed to connect to Elasticsearch: {e}")
            raise ConnectionError(f"Cannot connect to Elasticsearch: {e}")
    
    def create_index(self, force_recreate: bool = False) -> bool:
        """
        Создание индекса с маппингом для гибридного поиска (бесплатная версия)
        """
        index_name = self.index_config.name
        
        if self.client.indices.exists(index=index_name):
            if force_recreate:
                logger.info(f"Deleting existing index: {index_name}")
                self.client.indices.delete(index=index_name)
            else:
                logger.info(f"Index {index_name} already exists")
                return True
        
        # Маппинг для бесплатной версии ES 8.x
        mapping = {
            "mappings": {
                "properties": {
                    self.index_config.doc_id_field: {
                        "type": "keyword"
                    },
                    self.index_config.text_field: {
                        "type": "text",
                        "analyzer": "standard",
                        "fields": {
                            "keyword": {"type": "keyword"}
                        }
                    },
                    self.index_config.vector_field: {
                        "type": "dense_vector",
                        "dims": self.index_config.vector_dimension,
                        "index": True,
                        "similarity": "cosine",
                        "index_options": {
                            "type": "hnsw",
                            "m": 16,
                            "ef_construction": 100
                        }
                    },
                    "metadata": {
                        "type": "object",
                        "enabled": True
                    }
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0
            }
        }
        
        try:
            response = self.client.indices.create(
                index=index_name,
                body=mapping
            )
            logger.info(f"✓ Created index {index_name}")
            return response.get('acknowledged', False)
        except Exception as e:
            logger.error(f"✗ Failed to create index: {e}")
            return False
    
    def index_documents(self, documents: List[Dict[str, Any]], 
                        batch_size: int = 500) -> int:
        """Индексация документов пакетами"""
        if not documents:
            logger.warning("No documents to index")
            return 0
            
        index_name = self.index_config.name
        doc_id_field = self.index_config.doc_id_field
        text_field = self.index_config.text_field
        vector_field = self.index_config.vector_field
        
        def generate_actions():
            for doc in documents:
                if doc_id_field not in doc:
                    continue
                    
                action = {
                    "_index": index_name,
                    "_id": str(doc[doc_id_field]),
                    "_source": {
                        doc_id_field: doc[doc_id_field],
                        text_field: doc.get(text_field, ""),
                        vector_field: doc.get(vector_field, []),
                        "metadata": doc.get("metadata", {})
                    }
                }
                yield action
        
        try:
            success, failed = bulk(
                self.client,
                generate_actions(),
                chunk_size=batch_size,
                raise_on_error=False,
                request_timeout=60
            )
            logger.info(f"✓ Indexed {success} documents, {failed} failed")
            return success
        except Exception as e:
            logger.error(f"✗ Bulk indexing failed: {e}")
            return 0
    
    def hybrid_search(self, query: str, query_vector: List[float],
                      alpha: float = 0.5,
                      size: int = 10) -> List[Dict]:
        """
        Гибридный поиск через комбинацию kNN и обычного поиска.
        Работает на БЕСПЛАТНОЙ версии Elasticsearch.
        
        Идея: 
        1. Находим топ-k результатов через kNN
        2. Находим топ-k результатов через BM25
        3. Объединяем и переранжируем с учётом alpha
        """
        text_field = self.index_config.text_field
        vector_field = self.index_config.vector_field
        index_name = self.index_config.name
        
        # Запрашиваем больше результатов для объединения
        knn_size = size * 3
        
        try:
            # kNN запрос
            knn_query = {
                "field": vector_field,
                "query_vector": query_vector,
                "k": knn_size,
                "num_candidates": knn_size * 2
            }
            
            # BM25 запрос
            bm25_query = {
                "match": {
                    text_field: {
                        "query": query
                    }
                }
            }
            
            # Выполняем оба запроса
            knn_response = self.client.search(
                index=index_name,
                knn=knn_query,
                size=knn_size,
                _source=[text_field, self.index_config.doc_id_field]
            )
            
            bm25_response = self.client.search(
                index=index_name,
                query=bm25_query,
                size=knn_size,
                _source=[text_field, self.index_config.doc_id_field]
            )
            
            # Собираем результаты с их скорами
            knn_results = {}
            for hit in knn_response['hits']['hits']:
                knn_results[hit['_id']] = hit['_score']
            
            bm25_results = {}
            for hit in bm25_response['hits']['hits']:
                bm25_results[hit['_id']] = hit['_score']
            
            # Нормализация и объединение
            all_doc_ids = set(knn_results.keys()) | set(bm25_results.keys())
            
            # Находим min/max для нормализации
            knn_scores = list(knn_results.values()) if knn_results else [0, 1]
            bm25_scores = list(bm25_results.values()) if bm25_results else [0, 1]
            
            knn_min, knn_max = min(knn_scores), max(knn_scores) if knn_scores else (0, 1)
            bm25_min, bm25_max = min(bm25_scores), max(bm25_scores) if bm25_scores else (0, 1)
            
            def normalize(score, min_val, max_val):
                if max_val == min_val:
                    return 0.5
                return (score - min_val) / (max_val - min_val)
            
            # Вычисляем гибридный скор для каждого документа
            hybrid_scores = {}
            for doc_id in all_doc_ids:
                knn_score = knn_results.get(doc_id, knn_min)
                bm25_score = bm25_results.get(doc_id, bm25_min)
                
                knn_norm = normalize(knn_score, knn_min, knn_max)
                bm25_norm = normalize(bm25_score, bm25_min, bm25_max)
                
                # Линейная комбинация с весом alpha
                hybrid_scores[doc_id] = alpha * knn_norm + (1 - alpha) * bm25_norm
            
            # Сортировка по гибридному скору
            sorted_docs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
            
            results = []
            for doc_id, score in sorted_docs[:size]:
                results.append({
                    'doc_id': doc_id,
                    'score': score,
                    'source': {}
                })
            
            return results
            
        except Exception as e:
            logger.error(f"✗ Hybrid search failed: {e}")
            return []
    
    def delete_index(self) -> bool:
        """Удаление индекса"""
        try:
            self.client.indices.delete(index=self.index_config.name)
            logger.info(f"✓ Deleted index {self.index_config.name}")
            return True
        except exceptions.NotFoundError:
            logger.warning(f"Index {self.index_config.name} not found")
            return False
        except Exception as e:
            logger.error(f"✗ Failed to delete index: {e}")
            return False
    
    def get_index_stats(self) -> Dict:
        """Получение статистики по индексу"""
        try:
            stats = self.client.indices.stats(index=self.index_config.name)
            index_stats = stats['indices'].get(self.index_config.name, {})
            total = index_stats.get('total', {})
            docs = total.get('docs', {})
            store = total.get('store', {})
            
            return {
                'doc_count': docs.get('count', 0),
                'size_bytes': store.get('size_in_bytes', 0),
                'size_mb': round(store.get('size_in_bytes', 0) / 1024 / 1024, 2)
            }
        except Exception as e:
            logger.error(f"✗ Failed to get index stats: {e}")
            return {}
    
    def close(self):
        """Закрытие соединения"""
        if self.client:
            self.client.close()
            logger.info("✓ Closed Elasticsearch connection")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()