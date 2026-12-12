"""
prepare_data.py — подготовка данных для пайплайна.

Берём credit-g (как в ДЗ 4), делим на reference/current и делаем
дрифтнутую версию current для проверки детектора.

Результат:
  data/reference.csv        — эталон (train-сплит)
  data/current_normal.csv   — "прод" без дрифта
  data/current_drifted.csv  — "прод" с дрифтом (age+5, классы 30->50%)
"""

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

np.random.seed(42)

data = fetch_openml('credit-g', version=1, as_frame=True)
df = data.frame
df['target'] = (df['class'] == 'bad').astype(int)
df = df.drop(columns=['class'])

ref, cur = train_test_split(df, test_size=0.4, random_state=42, stratify=df['target'])

# Дрифтнутая версия current
drifted = cur.copy()
drifted['age'] = drifted['age'] + 5
idx_bad = np.where(drifted['target'].values == 1)[0]
idx_good = np.where(drifted['target'].values == 0)[0]
n_bad = int(len(drifted) * 0.5)
sel = np.concatenate([np.random.choice(idx_bad, n_bad, replace=True),
                      np.random.choice(idx_good, len(drifted) - n_bad, replace=True)])
np.random.shuffle(sel)
drifted = drifted.iloc[sel].reset_index(drop=True)

import os
os.makedirs('data', exist_ok=True)
ref.to_csv('data/reference.csv', index=False)
cur.to_csv('data/current_normal.csv', index=False)
drifted.to_csv('data/current_drifted.csv', index=False)

print(f"reference: {ref.shape}, current_normal: {cur.shape}, current_drifted: {drifted.shape}")
print(f"Доля дефолтов: ref={ref['target'].mean():.2%}, drifted={drifted['target'].mean():.2%}")
print(f"Средний age: ref={ref['age'].mean():.1f}, drifted={drifted['age'].mean():.1f}")
