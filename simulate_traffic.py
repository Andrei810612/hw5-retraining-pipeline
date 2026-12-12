"""
simulate_traffic.py — симуляция продуктового трафика для A/B теста.

Берёт строки из текущего датасета и шлёт их POST /predict во Flask API.
user_id = порядковый номер, поэтому назначение в группу A/B
детерминировано и воспроизводимо.

Истинная метка передаётся вместе с запросом. В реальной системе метки
доезжают с задержкой (факт дефолта известен позже), здесь — сразу,
чтобы продемонстрировать расчёт метрик качества по группам.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.project_root import init_project_dir
init_project_dir()

import pandas as pd
import requests


def run(n=200, data='data/current_drifted.csv', url='http://localhost:5001'):
    df = pd.read_csv(data)
    df = df.sample(n=min(n, len(df)), random_state=1).reset_index(drop=True)

    ok = 0
    for i, row in df.iterrows():
        features = {k: (v.item() if hasattr(v, 'item') else v)
                    for k, v in row.drop(labels=['target']).to_dict().items()}
        payload = {'user_id': int(i) + 1,
                   'features': features,
                   'true_label': int(row['target'])}
        try:
            r = requests.post(f'{url}/predict', json=payload, timeout=30)
            if r.status_code == 200:
                ok += 1
        except requests.RequestException as e:
            print(f"запрос {i + 1}: {e}")
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(df)} запросов отправлено...")

    print(f"Готово: {ok}/{len(df)} успешных запросов. Лог: logs/ab_log.csv")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', type=int, default=200, help='число запросов')
    ap.add_argument('--data', default='data/current_drifted.csv')
    ap.add_argument('--url', default='http://localhost:5001')
    args = ap.parse_args()
    run(args.n, args.data, args.url)
