# main.py
import os
import random
from typing import Dict, Any
# Импорт для актуального метода запуска
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
import redis
from pymilvus import connections, utility, Collection, CollectionSchema, FieldSchema, DataType
from pymilvus.exceptions import MilvusException

# --- КОНФИГУРАЦИЯ ---
REDIS_HOST = os.getenv("REDIS_HOST", "redis-master")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
MILVUS_HOST = os.getenv("MILVUS_HOST", "milvus")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", 19530))
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "simple_api_vectors")

# Схема Milvus
DIMENSION = 4
DISTANCE_METRIC = "L2"
INDEX_TYPE = "IVF_FLAT"

# --- ИНИЦИАЛИЗАЦИЯ КЛИЕНТОВ (ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ) ---
redis_client = None
milvus_collection = None


# --- ХЕЛПЕРЫ ---

def initialize_milvus_collection():
    """Создает коллекцию и индекс, если они не существуют."""
    global milvus_collection
    try:
        # 1. Подключение к Milvus
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT, alias="default")

        # 2. Определение схемы
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="label", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=DIMENSION)
        ]
        schema = CollectionSchema(fields, "Collection for simple API testing")

        # 3. Создание коллекции или получение существующей
        if utility.has_collection(COLLECTION_NAME, using="default"):
            milvus_collection = Collection(COLLECTION_NAME, using="default")
        else:
            milvus_collection = Collection(COLLECTION_NAME, schema, using="default")

            # Создание индекса
            index_params = {
                "metric_type": DISTANCE_METRIC,
                "index_type": INDEX_TYPE,
                "params": {"nlist": 128}
            }
            milvus_collection.create_index(field_name="vector", index_params=index_params)

        milvus_collection.load()
        return True

    except MilvusException as e:
        print(f"Milvus initialization failed (MilvusException): {e}")
        return False
    except Exception as e:
        print(f"Milvus initialization failed (General Error): {e}")
        return False


# --- АКТУАЛЬНЫЙ МЕТОД ЗАПУСКА: Контекстный менеджер ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Функция, которая запускается при старте (до yield) и остановке (после yield) сервера.
    """
    global redis_client

    print("--- ЗАПУСК СЕРВИСОВ ---")

    # 1. Инициализация Redis
    try:
        redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True, socket_timeout=5)
        redis_client.ping()
        print("Redis connection successful.")
    except Exception as e:
        print(f"Redis connection failed: {e}")
        redis_client = None

        # 2. Инициализация Milvus
    if initialize_milvus_collection():
        print(f"Milvus collection '{COLLECTION_NAME}' loaded successfully.")
    else:
        print("Milvus client/collection setup failed.")

    # -------------------------------------------------------------
    # 'yield' передает управление FastAPI, и сервер начинает принимать запросы
    yield
    # -------------------------------------------------------------

    print("--- ОСТАНОВКА СЕРВИСОВ ---")
    # 3. Код очистки (запускается при остановке сервера)
    if connections.has_connection("default"):
        connections.disconnect(alias="default")
    print("Milvus connection closed.")
    # Примечание: Redis-клиент не требует явного закрытия в этой простой реализации


# --- Инициализация FastAPI с актуальным параметром lifespan ---
# app = FastAPI(...) заменено на:
app = FastAPI(title="Milvus/Redis Real Integration API", lifespan=lifespan)


# --- 1. Health Check Endpoint ---

@app.get("/health", response_model=Dict[str, str])
def health_check():
    status = {"api": "ok"}

    # Проверка Redis
    try:
        if redis_client and redis_client.ping():
            status["redis"] = "ok"
        else:
            status["redis"] = "error"
    except Exception:
        status["redis"] = "error"

    # Проверка Milvus (соединение и коллекция)
    milvus_status = "error"
    try:
        if connections.has_connection("default") and milvus_collection and utility.has_collection(COLLECTION_NAME):
            milvus_status = "ok"
        else:
            if connections.has_connection("default"):
                milvus_status = "ok (collection not ready)"
    except Exception:
        milvus_status = "error"
    status["milvus"] = milvus_status

    status["model"] = "simple_vector_api"

    if "error" in status.values():
        raise HTTPException(status_code=503, detail="Service dependency failed")

    return status


# --- 2. Predict (Реальная Бизнес-логика с I/O) ---
# ... (оставьте этот эндпоинт без изменений, т.к. он использует глобальные redis_client и milvus_collection)
# ...
# [ПРИМЕЧАНИЕ: Вставьте сюда эндпоинт '/predict' из предыдущего ответа]
# ...
@app.get("/predict", response_model=Dict[str, Any])
def real_predict(item_id: str = "test_item_1", action: str = "search") -> Dict[str, Any]:
    if not redis_client or not milvus_collection:
        raise HTTPException(status_code=503, detail="Service dependencies are not initialized.")

    cache_key = f"real_pred:{item_id}"

    # 1. ПОПЫТКА ЧТЕНИЯ ИЗ REDIS (КЕШ)
    cached_result = redis_client.get(cache_key)
    if cached_result:
        return {
            "source": "cache",
            "item_id": item_id,
            "prediction": cached_result,
            "milvus_op": "skipped"
        }

    milvus_op_status = "failed"
    result_label = None

    try:
        # 2. ГЕНЕРАЦИЯ ДАННЫХ
        search_vector = [random.uniform(0.1, 1.0) for _ in range(DIMENSION)]

        if action == "search":
            # 3. ПОИСК В MILVUS (READ)
            search_params = {"metric_type": DISTANCE_METRIC, "params": {"nprobe": 10}}

            results = milvus_collection.search(
                data=[search_vector],
                anns_field="vector",
                param=search_params,
                limit=1,
                output_fields=["label"]
            )

            if results and results[0]:
                result_label = results[0][0].entity.get("label")
                milvus_op_status = f"search_found: {results[0][0].id}"
            else:
                result_label = f"New_Item_Label_{random.randint(100, 999)}"
                milvus_op_status = "search_miss"

        elif action == "insert":
            # 3. ВСТАВКА В MILVUS (WRITE)
            new_label = f"Item_Inserted_{item_id}"
            new_data = [
                [new_label],
                [search_vector]
            ]
            milvus_collection.insert(new_data)
            milvus_collection.flush()

            result_label = new_label
            milvus_op_status = "insert_success"

        # 4. ЗАПИСЬ В REDIS (КЕШ)
        if result_label:
            redis_client.set(cache_key, result_label, ex=30)

    except Exception as e:
        milvus_op_status = f"error: {e}"
        raise HTTPException(status_code=500, detail=f"Milvus/Redis operation failed: {e}")

    return {
        "source": "milvus_operation",
        "item_id": item_id,
        "prediction": result_label,
        "milvus_op": milvus_op_status
    }


if __name__ == "__main__":
    import uvicorn
    # Запускаем Uvicorn для обслуживания объекта 'app'
    # Используем host="0.0.0.0" для прослушивания всех интерфейсов
    # (Это важно, если вы обращаетесь к нему с другой машины, но не обязательно для 127.0.0.1)
    uvicorn.run(app, host="0.0.0.0", port=8000)