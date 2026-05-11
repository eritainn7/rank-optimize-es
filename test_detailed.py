#!/usr/bin/env python
"""Детальная диагностика подключения к Elasticsearch"""

import logging
from elasticsearch import Elasticsearch
from elasticsearch.exceptions import ConnectionError, BadRequestError

# Включаем подробное логирование
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def test_connection():
    """Тестируем разные способы подключения"""
    
    # Вариант 1: Как у вас в конфиге
    print("\n=== Test 1: Your config format ===")
    try:
        es = Elasticsearch(
            hosts=[{"host": "localhost", "port": 9200, "scheme": "http"}]
        )
        print(f"Ping: {es.ping()}")
        if es.ping():
            print(f"Info: {es.info()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Вариант 2: Простая строка
    print("\n=== Test 2: Simple string ===")
    try:
        es = Elasticsearch("http://localhost:9200")
        print(f"Ping: {es.ping()}")
        if es.ping():
            print(f"Info: {es.info()['version']['number']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Вариант 3: С явным verify_certs=False (важно для ES 8.x)
    print("\n=== Test 3: With verify_certs=False ===")
    try:
        es = Elasticsearch(
            "http://localhost:9200",
            verify_certs=False,
            request_timeout=10
        )
        print(f"Ping: {es.ping()}")
        if es.ping():
            print(f"Info: {es.info()['version']['number']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Вариант 4: Прямой запрос через urllib (минуя клиент)
    print("\n=== Test 4: Direct HTTP request ===")
    try:
        import urllib.request
        import json
        req = urllib.request.Request("http://localhost:9200/")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            print(f"Success: {data['version']['number']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Вариант 5: С дополнительными заголовками
    print("\n=== Test 5: With custom headers ===")
    try:
        es = Elasticsearch(
            "http://localhost:9200",
            verify_certs=False,
            headers={"Accept": "application/json"}
        )
        print(f"Ping: {es.ping()}")
        if es.ping():
            print(f"Info: {es.info()['version']['number']}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_connection()