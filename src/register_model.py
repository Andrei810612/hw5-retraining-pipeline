"""
src/register_model.py — регистрация модели в MLflow Model Registry.

Стадии жизненного цикла: None -> Staging -> Production.
- register(): берёт models/best_model.pkl (результат AutoML) и регистрирует
  его как новую версию в Registry, затем переводит версию в Staging.
- promote(): переводит версию из Staging в Production после успешного
  A/B теста, прежняя Production-версия архивируется.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.project_root import init_project_dir
init_project_dir()

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv

load_dotenv()
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db'))
MODEL_NAME = os.getenv('MODEL_NAME', 'credit_model')
EXPERIMENT = os.getenv('MLFLOW_EXPERIMENT', 'credit_drift_retrain')


def register(stage='Staging'):
    """Логирует best_model в MLflow и регистрирует новую версию."""
    from pycaret.classification import load_model

    model = load_model('models/best_model')
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='register_from_automl') as run:
        mlflow.sklearn.log_model(model, artifact_path='model',
                                 registered_model_name=MODEL_NAME)
        run_id = run.info.run_id

    client = MlflowClient()
    # Берём версию, созданную именно этим run'ом (get_latest_versions без стадий
    # может вернуть старую версию — ловил этот баг на практике)
    version = None
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if mv.run_id == run_id:
            version = mv.version
            break
    if version is None:
        raise RuntimeError(f"Версия модели для run {run_id} не найдена в Registry")
    client.transition_model_version_stage(
        MODEL_NAME, version, stage,
        archive_existing_versions=(stage == 'Production'))
    print(f"run_id: {run_id}")
    print(f"Модель '{MODEL_NAME}' версия {version} зарегистрирована, стадия: {stage}")
    return version


def promote():
    """Staging -> Production после успешного A/B теста."""
    client = MlflowClient()
    staging = client.get_latest_versions(MODEL_NAME, stages=['Staging'])
    if not staging:
        print("В Staging нет модели — нечего продвигать")
        return
    v = staging[0].version
    client.transition_model_version_stage(
        MODEL_NAME, v, 'Production', archive_existing_versions=True)
    print(f"Версия {v} переведена в Production (прежняя Production заархивирована)")


def status():
    client = MlflowClient()
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        print(f"  версия {mv.version}: стадия {mv.current_stage}")


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'register'
    if cmd == 'promote':
        promote()
    elif cmd == 'status':
        status()
    else:
        register(sys.argv[2] if len(sys.argv) > 2 else 'Staging')
    status()
