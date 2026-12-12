"""
src/drift_check.py — детекция data drift.

Для числовых признаков считаем PSI (Population Stability Index),
для категориальных — PSI по частотам категорий.
Дополнительно KS-тест для числовых.

Дрифт = хотя бы у PSI_THRESHOLD доли числовых признаков PSI > порога.
Порог по умолчанию 0.2 (общепринятый: <0.1 нет сдвига, 0.1-0.2 умеренный, >0.2 сильный).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.project_root import init_project_dir
init_project_dir()

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from dotenv import load_dotenv

load_dotenv()
DRIFT_THRESHOLD = float(os.getenv('DRIFT_THRESHOLD', '0.2'))


def psi(reference, current, bins=10):
    """PSI для одного признака (числового или категориального)."""
    if reference.dtype == object or str(reference.dtype) == 'category':
        cats = set(reference.unique()) | set(current.unique())
        r = reference.value_counts(normalize=True)
        c = current.value_counts(normalize=True)
        total = 0.0
        for cat in cats:
            rp = max(r.get(cat, 0), 1e-6)
            cp = max(c.get(cat, 0), 1e-6)
            total += (rp - cp) * np.log(rp / cp)
        return total
    quantiles = np.quantile(reference, np.linspace(0, 1, bins + 1))
    quantiles = np.unique(quantiles)
    r = np.histogram(reference, bins=quantiles)[0] / len(reference)
    c = np.histogram(current, bins=quantiles)[0] / len(current)
    r = np.maximum(r, 1e-6)
    c = np.maximum(c, 1e-6)
    return float(np.sum((r - c) * np.log(r / c)))


def check_drift(reference_path='data/reference.csv',
                current_path='data/current.csv',
                threshold=None):
    """Возвращает dict с результатами + флаг drift_detected."""
    threshold = threshold or DRIFT_THRESHOLD
    ref = pd.read_csv(reference_path)
    cur = pd.read_csv(current_path)

    results = {}
    drifted_features = []
    for col in ref.columns:
        if col == 'target':
            continue
        score = psi(ref[col], cur[col])
        entry = {'psi': round(score, 4)}
        if pd.api.types.is_numeric_dtype(ref[col]):
            entry['ks_pvalue'] = round(ks_2samp(ref[col], cur[col]).pvalue, 6)
        results[col] = entry
        if score > threshold:
            drifted_features.append(col)

    detected = len(drifted_features) > 0
    print(f"Порог PSI: {threshold}")
    for col, m in sorted(results.items(), key=lambda x: -x[1]['psi']):
        mark = " <-- DRIFT" if m['psi'] > threshold else ""
        print(f"  {col:25s} PSI={m['psi']:.4f}{mark}")
    print(f"\nДрифтующих признаков: {len(drifted_features)} из {len(results)}")
    print(f"ДРИФТ {'ОБНАРУЖЕН' if detected else 'не обнаружен'}")
    return {'drift_detected': detected, 'drifted_features': drifted_features,
            'scores': results}


if __name__ == '__main__':
    import sys
    cur = sys.argv[1] if len(sys.argv) > 1 else 'data/current_drifted.csv'
    check_drift(current_path=cur)
