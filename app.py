"""
app.py — Flask API с A/B роутингом трафика между версиями модели.

- Champion    = версия Production из MLflow Model Registry
- Challenger  = версия Staging
- Распределение: детерминированный хэш user_id -> 0..99, если меньше
  traffic_b*100 — запрос идёт в группу B (challenger), иначе A (champion).
  Назначение стабильно: один и тот же пользователь всегда в одной группе.
- Доля трафика меняется на лету: GET/POST /set_traffic?b=0.5
- Каждый запрос логируется в logs/ab_log.csv: время, user_id, группа,
  версия модели, фичи, предсказание, вероятность, истинная метка.
"""

import os
import sys
import csv
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.project_root import init_project_dir
init_project_dir()

import pandas as pd
import mlflow
import mlflow.sklearn
from flask import Flask, request, jsonify
from dotenv import load_dotenv

load_dotenv()
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db'))
MODEL_NAME = os.getenv('MODEL_NAME', 'credit_model')

LOG_PATH = 'logs/ab_log.csv'

app = Flask(__name__)
state = {'traffic_b': float(os.getenv('TRAFFIC_B', '0.3')),
         'champion': None, 'champion_version': None,
         'challenger': None, 'challenger_version': None}


def _load_registry_model(stage):
    """Загружает модель заданной стадии из MLflow Registry."""
    try:
        model = mlflow.sklearn.load_model(f'models:/{MODEL_NAME}/{stage}')
        from mlflow.tracking import MlflowClient
        version = MlflowClient().get_latest_versions(
            MODEL_NAME, stages=[stage])[0].version
        print(f"[{stage}] загружена версия {version} из MLflow Registry")
        return model, f'{stage.lower()}_v{version}'
    except Exception as e:
        print(f"[{stage}] не найдена в Registry: {e}")
        return None, None


def reload_models():
    """Перечитывает champion/challenger из Registry (fallback — локальные pkl)."""
    champion, cv = _load_registry_model('Production')
    challenger, chv = _load_registry_model('Staging')
    if champion is None or challenger is None:
        from pycaret.classification import load_model
        if champion is None and os.path.exists('models/best_model.pkl'):
            champion, cv = load_model('models/best_model'), 'local_best'
            print("[Production] fallback: локальный models/best_model.pkl")
        if challenger is None and os.path.exists('models/candidate_model.pkl'):
            challenger, chv = load_model('models/candidate_model'), 'local_candidate'
            print("[Staging] fallback: локальный models/candidate_model.pkl")
    state.update(champion=champion, champion_version=cv,
                 challenger=challenger, challenger_version=chv)
    print(f"Champion: {cv} | Challenger: {chv} | traffic_b={state['traffic_b']}")


def choose_group(user_id):
    """Детерминированное распределение: user_id -> A или B."""
    bucket = (int(user_id) * 2654435761) % 100
    return 'B' if bucket < state['traffic_b'] * 100 else 'A'


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json(force=True)
    user_id = payload.get('user_id', 0)
    features = payload['features']
    true_label = payload.get('true_label')

    group = choose_group(user_id)
    if group == 'B':
        model, version = state['challenger'], state['challenger_version']
    else:
        model, version = state['champion'], state['champion_version']

    X = pd.DataFrame([features])
    prediction = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1]) \
        if hasattr(model, 'predict_proba') else None

    row = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
           'user_id': user_id, 'group': group, 'model_version': version,
           'prediction': prediction, 'proba': proba,
           'true_label': true_label,
           'features': json.dumps(features, ensure_ascii=False)}
    os.makedirs('logs', exist_ok=True)
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return jsonify({'group': group, 'model_version': version,
                    'prediction': prediction, 'proba': proba})


@app.route('/set_traffic', methods=['GET', 'POST'])
def set_traffic():
    """Динамическое изменение доли трафика на challenger: ?b=0.5"""
    b = float(request.values.get('b'))
    if not 0.0 <= b <= 1.0:
        return jsonify({'error': 'b должно быть в [0, 1]'}), 400
    state['traffic_b'] = b
    print(f"Доля трафика на challenger (группа B): {b:.0%}")
    return jsonify({'traffic_b': b})


@app.route('/reload_models', methods=['GET', 'POST'])
def reload_ep():
    reload_models()
    return jsonify({'champion': state['champion_version'],
                    'challenger': state['challenger_version']})


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'traffic_b': state['traffic_b'],
                    'champion': state['champion_version'],
                    'challenger': state['challenger_version']})


if __name__ == '__main__':
    reload_models()
    app.run(host='0.0.0.0', port=int(os.getenv('FLASK_PORT', '5001')))
