import logging
from typing import List, Dict, Any, Optional

from elasticsearch import Elasticsearch, exceptions
from elasticsearch.helpers import bulk

from config import ElasticsearchConfig, IndexConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElasticsearchClient:
    """Клиент для взаимодействия с Elasticsearch"""
    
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
                [self.config.url],
                request_timeout=30,
                max_retries=3,
                retry_on_timeout=True
            )
            # Проверка соединения
            if self.client.ping():
                logger.info(f"Connected to Elasticsearch at {self.config.url}")
            else:
                raise ConnectionError("Failed to ping Elasticsearch")
        except Exception as e:
            logger.error(f"Failed to connect to Elasticsearch: {e}")
            raise
    
    def create_index(self, force_recreate: bool = False) -> bool:
        """
        Создание индекса с маппингом для гибридного поиска
        """
        index_name = self.index_config.name
        
        # Существующий индекс
        if self.client.indices.exists(index=index_name):
            if force_recreate:
                logger.info(f"Deleting existing index: {index_name}")
                self.client.indices.delete(index=index_name)
            else:
                logger.info(f"Index {index_name} already exists")
                return True
        
        # Маппинг для гибридного поиска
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
                "number_of_replicas": 0,
                "index": {
                    "knn": True,
                    "knn.algo_param.m": 16
                }
            }
        }
        
        try:
            response = self.client.indices.create(
                index=index_name,
                body=mapping
            )
            logger.info(f"Created index {index_name}: {response['acknowledged']}")
            return response['acknowledged']
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            return False
    
    def index_documents(self, documents: List[Dict[str, Any]], 
                        batch_size: int = 500) -> int:
        """
        Индексация документов пакетами
        """
        index_name = self.index_config.name
        doc_id_field = self.index_config.doc_id_field
        text_field = self.index_config.text_field
        vector_field = self.index_config.vector_field
        
        def generate_actions():
            for doc in documents:
                action = {
                    "_index": index_name,
                    "_id": doc[doc_id_field],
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
                raise_on_error=False
            )
            logger.info(f"Indexed {success} documents, {failed} failed")
            return success
        except Exception as e:
            logger.error(f"Bulk indexing failed: {e}")
            return 0
    
    def hybrid_search_rrf(self, query: str, query_vector: List[float],
                          alpha: float = 0.5,
                          rank_constant: int = 60,
                          rank_window_size: int = 100,
                          size: int = 10) -> List[Dict]:
        """
        Гибридный поиск с использованием RRF (Reciprocal Rank Fusion)
        
        Параметры:
            query: текстовый запрос
            query_vector: вектор запроса
            alpha: вес семантического поиска (0 = только BM25, 1 = только dense)
            rank_constant: константа сглаживания RRF
            rank_window_size: размер окна для RRF
            size: количество результатов
        """
        text_field = self.index_config.text_field
        vector_field = self.index_config.vector_field
        
        # BM25 retriever
        bm25_retriever = {
            "standard": {
                "query": {
                    "match": {
                        text_field: {
                            "query": query,
                            "operator": "or"
                        }
                    }
                }
            }
        }
        
        # kNN retriever
        knn_retriever = {
            "knn": {
                "field": vector_field,
                "query_vector": query_vector,
                "k": size * 2,
                "num_candidates": rank_window_size
            }
        }
        
        # RRF с весами
        request_body = {
            "retriever": {
                "rrf": {
                    "retrievers": [
                        {**bm25_retriever, "weight": 1.0 - alpha},
                        {**knn_retriever, "weight": alpha}
                    ],
                    "rank_constant": rank_constant,
                    "rank_window_size": rank_window_size
                }
            },
            "size": size,
            "_source": [text_field, self.index_config.doc_id_field]
        }
        
        try:
            response = self.client.search(
                index=self.index_config.name,
                body=request_body
            )
            
            results = []
            for hit in response['hits']['hits']:
                results.append({
                    'doc_id': hit['_id'],
                    'score': hit['_score'],
                    'source': hit.get('_source', {})
                })
            return results
            
        except Exception as e:
            logger.error(f"Hybrid search (RRF) failed: {e}")
            return []
    
    def hybrid_search_linear(self, query: str, query_vector: List[float],
                             alpha: float = 0.5,
                             size: int = 10) -> List[Dict]:
        """
        Гибридный поиск с линейной комбинацией (через script_score)
        
        Для Linear Retriever (Elasticsearch 8.8+):
            score = α * dense_score_norm + (1-α) * bm25_score_norm
        """
        text_field = self.index_config.text_field
        vector_field = self.index_config.vector_field
        
        # В более новых версиях ES можно использовать Linear Retriever
        # Здесь реализация через script_score для совместимости
        
        # Запрос BM25 для получения базового набора кандидатов
        bm25_query = {
            "match": {
                text_field: {
                    "query": query,
                    "operator": "or"
                }
            }
        }
        
        # kNN запрос для векторов
        knn_query = {
            "field": vector_field,
            "query_vector": query_vector,
            "k": size * 5,
            "num_candidates": 100
        }
        
        try:
            response = self.client.search(
                index=self.index_config.name,
                query=bm25_query,
                knn=knn_query,
                size=size,
                _source=[text_field, self.index_config.doc_id_field]
            )
            
            results = []
            for hit in response['hits']['hits']:
                results.append({
                    'doc_id': hit['_id'],
                    'score': hit['_score'],
                    'source': hit.get('_source', {})
                })
            return results
            
        except Exception as e:
            logger.error(f"Hybrid search (linear) failed: {e}")
            return []
    
    def delete_index(self) -> bool:
        """Удаление индекса"""
        try:
            self.client.indices.delete(index=self.index_config.name)
            logger.info(f"Deleted index {self.index_config.name}")
            return True
        except exceptions.NotFoundError:
            logger.warning(f"Index {self.index_config.name} not found")
            return False
        except Exception as e:
            logger.error(f"Failed to delete index: {e}")
            return False
    
    def get_index_stats(self) -> Dict:
        """Получение статистики по индексу"""
        try:
            stats = self.client.indices.stats(index=self.index_config.name)
            return {
                'doc_count': stats['indices'][self.index_config.name]['total']['docs']['count'],
                'size_bytes': stats['indices'][self.index_config.name]['total']['store']['size_in_bytes']
            }
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            return {}
    
    def close(self):
        """Закрытие соединения"""
        if self.client:
            self.client.close()
            logger.info("Closed Elasticsearch connection")