# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Копируем только то, что нужно для зависимостей, для ускорения сборки
COPY requirements.txt .

# Установка зависимостей
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код приложения
COPY . .

# Порт для FastAPI
EXPOSE 8000

# Запуск приложения через Uvicorn (самый чистый способ)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]