"""
dags/retraining_dag.py — Airflow DAG автоматического переобучения модели.

Расписание: раз в сутки (schedule='@daily'), плюс ручной запуск из UI.

Логика:
  1. drift_check      — PSI/KS по обучающим и текущим данным
  2. drift_branch     — если PSI > порога хотя бы по одному признаку,
                        идём в переобучение, иначе завершаемся
  3. retrain_automl   — PyCaret AutoML, все прогоны логируются в MLflow
  4. register_staging — регистрация новой версии в Model Registry (Staging)
  5. notify_staging   — уведомление: дальше A/B тест и решение о Production
"""

import os
import sys
from datetime import datetime, timedelta

PROJECT_DIR = os.getenv('PROJECT_DIR', '/opt/airflow/project')
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator


def _drift_check(ti=None, **_):
    from src.drift_check import check_drift
    current = os.getenv('CURRENT_DATA', 'data/current_drifted.csv')
    result = check_drift(current_path=current)
    ti.xcom_push(key='drift_result', value=result)


def _branch(ti=None, **_):
    result = ti.xcom_pull(task_ids='drift_check', key='drift_result')
    if result and result['drift_detected']:
        print(f"Дрифт обнаружен по признакам: {result['drifted_features']} -> переобучение")
        return 'retrain_automl'
    print("Дрифта нет -> переобучение не требуется")
    return 'no_drift'


def _retrain(**_):
    from src.automl_pycaret import train_automl
    train_data = os.getenv('TRAIN_DATA', 'data/current_drifted.csv')
    train_automl(train_data)


def _register(**_):
    from src.register_model import register
    register('Staging')


def _notify(**_):
    print("Новая версия модели зарегистрирована в Staging.")
    print("Дальше: A/B тест (app.py + simulate_traffic.py), "
          "анализ (analyze_ab.py), затем promote в Production.")


default_args = {
    'owner': 'mlops',
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    dag_id='credit_drift_retraining',
    description='Мониторинг дрифта -> AutoML переобучение -> Model Registry (Staging)',
    default_args=default_args,
    schedule='@daily',
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=['mlops', 'retraining'],
) as dag:

    drift_check = PythonOperator(task_id='drift_check', python_callable=_drift_check)
    branch = BranchPythonOperator(task_id='drift_branch', python_callable=_branch)
    retrain = PythonOperator(task_id='retrain_automl', python_callable=_retrain)
    register = PythonOperator(task_id='register_staging', python_callable=_register)
    notify = PythonOperator(task_id='notify_staging', python_callable=_notify)
    no_drift = EmptyOperator(task_id='no_drift')
    end = EmptyOperator(task_id='end', trigger_rule='none_failed_min_one_success')

    drift_check >> branch >> [retrain, no_drift]
    retrain >> register >> notify >> end
    no_drift >> end
