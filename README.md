# HW5 — пайплайн автоматического переобучения (дрифт → AutoML → Registry → A/B тест)

Домашнее задание 5 по курсу «Бизнес-применение машинного обучения».

Полный MLOps-цикл на датасете **credit-g** (кредитный скоринг, 1000 заявок):

1. **Airflow DAG** раз в сутки проверяет data drift (PSI + KS-тест). Дрифт есть → переобучение.
2. **PyCaret AutoML** перебирает модели и выбирает лучшую по F1, все прогоны логируются в **MLflow**.
3. Новая модель регистрируется в **MLflow Model Registry** (стадия Staging).
4. **Flask API** делит трафик между Production- и Staging-версиями (A/B тест),
   логирует запросы, доля трафика меняется на лету.
5. **Анализ A/B**: accuracy/precision/recall/F1 по группам + t-тест + хи-квадрат,
   p-value < 0.05 → вывод о переводе challenger в Production.

## Структура

```
├── dags/
│   └── retraining_dag.py   # Airflow DAG: drift -> branch -> retrain -> register
├── src/
│   ├── drift_check.py      # PSI + KS-тест, порог PSI > 0.2
│   ├── automl_pycaret.py   # PyCaret: setup -> compare_models -> save_model (+ MLflow)
│   ├── register_model.py   # Registry: register (Staging) / promote (Production)
│   └── project_root.py     # chdir в корень проекта (для Docker/Airflow)
├── data/                   # reference / current_normal / current_drifted (генерятся)
├── models/                 # best_model.pkl (результат AutoML)
├── logs/                   # ab_log.csv, ab_report.txt
├── app.py                  # Flask API с A/B роутингом
├── simulate_traffic.py     # генератор трафика для A/B теста
├── analyze_ab.py           # метрики + t-тест + хи-квадрат + вывод
├── prepare_data.py         # подготовка датасета credit-g
├── Dockerfile              # образ app/mlflow (python:3.12-slim)
├── Dockerfile.airflow      # образ Airflow с зависимостями проекта
└── docker-compose.yml
```

## Запуск (Docker)

```bash
docker compose build

# 1. Данные
docker compose run --rm app python prepare_data.py

# 2. Проверка детектора дрифта
docker compose run --rm app python src/drift_check.py data/current_normal.csv   # дрифта нет
docker compose run --rm app python src/drift_check.py data/current_drifted.csv  # дрифт!

# 3. Champion: обучение на эталоне -> Production
docker compose run --rm app python src/automl_pycaret.py data/reference.csv
docker compose run --rm app python src/register_model.py register Production

# 4. Challenger: переобучение на дрифтнутых данных -> Staging
docker compose run --rm app python src/automl_pycaret.py data/current_drifted.csv
docker compose run --rm app python src/register_model.py register Staging

# 5. Сервисы: MLflow UI http://localhost:5000, API http://localhost:5001
docker compose up -d

# 6. A/B тест: трафик 70/30, потом переключаем на 50/50 без перезапуска
docker compose exec app python simulate_traffic.py -n 200
curl "http://localhost:5001/set_traffic?b=0.5"
docker compose exec app python simulate_traffic.py -n 200

# 7. Анализ и решение
docker compose exec app python analyze_ab.py
docker compose exec app python src/register_model.py promote   # если challenger лучше

# 8. Airflow (DAG переобучения): http://localhost:8080 (admin/admin)
docker compose --profile airflow up airflow
# DAG: credit_drift_retraining, запуск вручную кнопкой Trigger или раз в сутки
```

## Конфигурация (.env, см. .env.example)

| Переменная | По умолчанию | Зачем |
|---|---|---|
| `DRIFT_THRESHOLD` | 0.2 | порог PSI для детекции дрифта |
| `MLFLOW_TRACKING_URI` | sqlite:///mlflow.db | backend MLflow (sqlite нужен для Registry) |
| `MODEL_NAME` | credit_model | имя модели в Registry |
| `TRAFFIC_B` | 0.3 | стартовая доля трафика на challenger |
| `FLASK_PORT` | 5001 | порт API |

## Как работает A/B роутинг

`user_id -> (user_id * 2654435761) % 100` — детерминированный хэш в диапазон 0..99.
Если значение меньше `traffic_b * 100` — запрос уходит в challenger (группа B),
иначе в champion (группа A). Назначение стабильно для каждого пользователя,
а доля трафика меняется запросом `/set_traffic?b=0.5` без перезапуска.

## Примечания

- mlflow закреплён на 2.12.2: PyCaret 3.3 несовместим с mlflow >= 2.13
  (изменился внутренний API `_active_run_stack`), а в mlflow 3.x стадии
  Staging/Production заменены алиасами — задание требует именно стадии.
- sqlalchemy закреплён < 2.1: в 2.1 убрали `FallbackAsyncAdaptedQueuePool`,
  который использует mlflow.
- В `simulate_traffic.py` истинная метка отправляется сразу вместе с запросом — это
  упрощение для демо (в реальности метки приходят с задержкой).
