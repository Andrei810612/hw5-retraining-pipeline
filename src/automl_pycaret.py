"""
src/automl_pycaret.py — AutoML-переобучение через PyCaret.

PyCaret сам перебирает ~15 алгоритмов (LR, RF, XGBoost, LightGBM и др.),
делает кросс-валидацию и выбирает лучшую по F1.
log_experiment=True автоматически логирует все прогоны в MLflow
(метрики + гиперпараметры каждого прогона).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.project_root import init_project_dir
init_project_dir()

import mlflow
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db'))
EXPERIMENT = os.getenv('MLFLOW_EXPERIMENT', 'credit_drift_retrain')


def train_automl(train_path='data/current.csv'):
    from pycaret.classification import setup, compare_models, save_model, pull

    df = pd.read_csv(train_path)

    mlflow.set_experiment(EXPERIMENT)
    exp = setup(data=df, target='target', session_id=42,
                log_experiment=True,            # все прогоны -> MLflow
                experiment_name=EXPERIMENT,
                verbose=False)

    print("Сравнение моделей (compare_models)...")
    best = compare_models(sort='F1')
    leaderboard = pull()
    print(leaderboard.to_string())

    os.makedirs('models', exist_ok=True)
    save_model(best, 'models/best_model')
    print(f"Лучшая модель: {type(best).__name__}, сохранена в models/best_model.pkl")

    # Находим run PyCaret compare_models — он нужен для регистрации
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              order_by=['start_time DESC'], max_results=1)
    run_id = runs.iloc[0]['run_id']
    print(f"MLflow run_id лучшей модели: {run_id}")
    return best, run_id


if __name__ == '__main__':
    import sys
    train_automl(sys.argv[1] if len(sys.argv) > 1 else 'data/current_drifted.csv')
