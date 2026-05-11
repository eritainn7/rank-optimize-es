"""
Загрузка и подготовка датасетов (BEIR и синтетические)
"""
import json
import logging
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from config import IndexConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Загрузчик датасетов с эмбеддингами"""
    
    def __init__(self, index_config: IndexConfig = None, 
                 model_name: str = 'all-MiniLM-L6-v2'):
        self.index_config = index_config or IndexConfig()
        self.model = SentenceTransformer(model_name)
        self.vector_dimension = self.model.get_embedding_dimension()  # Исправлено: get_embedding_dimension
        logger.info(f"Loaded sentence transformer: {model_name}, dimension: {self.vector_dimension}")
    
    def encode_text(self, text: str) -> List[float]:
        """Преобразование текста в вектор"""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Пакетное преобразование текстов в векторы"""
        embeddings = self.model.encode(texts, batch_size=batch_size, 
                                        convert_to_numpy=True)
        return embeddings.tolist()
    
    def load_beir_dataset(self, dataset_name: str, split: str = 'test') -> Tuple[List[Dict], List[Dict]]:
        """
        Загрузка датасета BEIR с использованием нового API
        
        Использует прямой импорт из beir.datasets.data_loader
        """
        try:
            from beir.datasets.data_loader import HFDataLoader
            
            # Новый API: передаём dataset через параметр dataset
            corpus, queries, qrels = HFDataLoader(
                dataset=dataset_name,  # Исправлено: dataset вместо dataset_name
                data_folder=f'data/{dataset_name}',
                download_data=True
            ).load(split=split)
            
            logger.info(f"Loaded BEIR dataset '{dataset_name}'")
            logger.info(f"  Corpus size: {len(corpus)}")
            logger.info(f"  Queries count: {len(queries)}")
            logger.info(f"  Relevance judgements: {len(qrels)}")
            
            return self._prepare_documents(corpus, queries, qrels)
            
        except ImportError:
            logger.warning("BEIR not installed, using synthetic dataset")
            return self.create_synthetic_dataset(num_docs=1000, num_queries=50)
        except Exception as e:
            logger.error(f"Failed to load BEIR dataset {dataset_name}: {e}")
            logger.info("Falling back to synthetic dataset")
            return self.create_synthetic_dataset(num_docs=1000, num_queries=50)
    
    def _prepare_documents(self, corpus: Dict, queries: Dict, 
                           qrels: Dict) -> Tuple[List[Dict], List[Dict]]:
        """
        Подготовка документов и запросов для индексации
        """
        text_field = self.index_config.text_field
        doc_id_field = self.index_config.doc_id_field
        
        # Подготовка документов
        documents = []
        corpus_ids = list(corpus.keys())
        
        # Формирование текстов документов
        corpus_texts = []
        for doc_id in corpus_ids:
            doc = corpus[doc_id]
            title = doc.get('title', '')
            text = doc.get('text', '')
            full_text = f"{title} {text}" if title else text
            corpus_texts.append(full_text)
        
        # Генерация эмбеддингов
        logger.info("Generating embeddings for corpus...")
        embeddings = self.encode_batch(corpus_texts)
        
        for i, doc_id in enumerate(corpus_ids):
            documents.append({
                doc_id_field: doc_id,
                text_field: corpus_texts[i],
                self.index_config.vector_field: embeddings[i],
                'metadata': {
                    'title': corpus[doc_id].get('title', ''),
                    'text_length': len(corpus_texts[i])
                }
            })
        
        # Подготовка запросов
        test_queries = []
        query_ids = list(queries.keys())
        query_texts = [queries[qid] for qid in query_ids]
        
        logger.info("Generating embeddings for queries...")
        query_embeddings = self.encode_batch(query_texts)
        
        for i, qid in enumerate(query_ids):
            # Получение релевантных документов для этого запроса
            relevant_docs = []
            if qid in qrels:
                relevant_docs = [doc_id for doc_id, score in qrels[qid].items() 
                                if score > 0]
            
            test_queries.append({
                'query_id': qid,
                'query_text': query_texts[i],
                'query_vector': query_embeddings[i],
                'relevant_docs': relevant_docs
            })
        
        logger.info(f"Prepared {len(documents)} documents and {len(test_queries)} queries")
        return documents, test_queries
    
    def load_custom_dataset(self, corpus_file: str, queries_file: str, 
                           qrels_file: str) -> Tuple[List[Dict], List[Dict]]:
        """
        Загрузка пользовательского датасета
        """
        with open(corpus_file, 'r') as f:
            corpus = json.load(f)
        
        with open(queries_file, 'r') as f:
            queries = json.load(f)
        
        with open(qrels_file, 'r') as f:
            qrels = json.load(f)
        
        return self._prepare_documents(corpus, queries, qrels)
    
    def create_synthetic_dataset(self, num_docs: int = 1000, 
                                 num_queries: int = 50,
                                 vector_dim: int = 384) -> Tuple[List[Dict], List[Dict]]:
        """
        Создание синтетического датасета для тестирования
        """
        doc_id_field = self.index_config.doc_id_field
        text_field = self.index_config.text_field
        
        # Синтетические документы
        documents = []
        templates = [
            "This document discusses machine learning and artificial intelligence.",
            "Sports and athletic competitions are the main topic here.",
            "Medical research and healthcare innovations.",
            "Political analysis and government policies.",
            "Economic trends and financial markets."
        ]
        
        for i in range(num_docs):
            text = templates[i % len(templates)] + f" Additional content {i}."
            documents.append({
                doc_id_field: f"doc_{i}",
                text_field: text,
                self.index_config.vector_field: np.random.randn(vector_dim).tolist(),
                'metadata': {'index': i, 'category': i % 5}
            })
        
        # Синтетические запросы с ground truth
        test_queries = []
        query_templates = [
            "machine learning", "artificial intelligence", "neural networks",
            "sports competition", "athletic games", "medical treatment",
            "healthcare system", "government policy", "financial market",
            "economic growth"
        ]
        
        for i in range(num_queries):
            query_text = query_templates[i % len(query_templates)]
            query_vector = np.random.randn(vector_dim).tolist()
            
            # Релевантные документы (документы с той же категорией)
            category = i % 5
            relevant_docs = [f"doc_{j}" for j in range(num_docs) 
                           if j % 5 == category][:10]  # топ-10 релевантных
            
            test_queries.append({
                'query_id': f"q_{i}",
                'query_text': query_text,
                'query_vector': query_vector,
                'relevant_docs': relevant_docs
            })
        
        logger.info(f"Created synthetic dataset: {num_docs} docs, {num_queries} queries")
        return documents, test_queries