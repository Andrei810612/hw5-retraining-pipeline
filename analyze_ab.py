"""
analyze_ab.py — анализ результатов A/B теста.

По логу logs/ab_log.csv считает для групп A (champion) и B (challenger):
accuracy, precision, recall, F1; затем проверяет значимость различий:
  - t-тест Стьюдента (Уэлча) по бинарному вектору "ответ верный";
  - хи-квадрат Пирсона по таблице сопряжённости 2x2 (верно/неверно x группа).
Если p-value < 0.05 — различие статистически значимо.
Формирует вывод и рекомендацию о переводе challenger в Production.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.project_root import init_project_dir
init_project_dir()

import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score)

ALPHA = 0.05


def analyze(log_path='logs/ab_log.csv', out_path='logs/ab_report.txt'):
    df = pd.read_csv(log_path)
    df = df.dropna(subset=['true_label'])

    lines = []

    def out(s=''):
        print(s)
        lines.append(s)

    out(f"Всего запросов с истинными метками: {len(df)}")
    summary = {}
    for group in ['A', 'B']:
        d = df[df['group'] == group]
        y_true = d['true_label'].astype(int)
        y_pred = d['prediction'].astype(int)
        summary[group] = {
            'n': len(d),
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'correct': (y_true == y_pred).astype(int).values,
        }
        role = 'champion (Production)' if group == 'A' else 'challenger (Staging)'
        out(f"\nГруппа {group} — {role}, n={len(d)}:")
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            out(f"  {metric:10s}: {summary[group][metric]:.4f}")

    a, b = summary['A']['correct'], summary['B']['correct']
    t_stat, p_t = stats.ttest_ind(a, b, equal_var=False)
    table = [[int(a.sum()), int(len(a) - a.sum())],
             [int(b.sum()), int(len(b) - b.sum())]]
    chi2, p_chi, _, _ = stats.chi2_contingency(table)

    out("\nПроверка статистической значимости различий (A vs B):")
    out(f"  t-тест Стьюдента:  t={t_stat:.3f}, p-value={p_t:.4f}")
    out(f"  Хи-квадрат Пирсона: chi2={chi2:.3f}, p-value={p_chi:.4f}")

    significant = (p_t < ALPHA) or (p_chi < ALPHA)
    better = summary['B']['f1'] > summary['A']['f1']

    out("\nВывод:")
    if significant and better:
        out("  Различие статистически значимо (p < 0.05), challenger ЛУЧШЕ champion.")
        out("  РЕКОМЕНДАЦИЯ: перевести challenger в Production:")
        out("    python src/register_model.py promote")
    elif significant and not better:
        out("  Различие статистически значимо (p < 0.05), challenger ХУЖЕ champion.")
        out("  РЕКОМЕНДАЦИЯ: оставить текущую Production-модель, challenger доработать.")
    else:
        out("  Статистически значимого различия не обнаружено (p >= 0.05):")
        out("  по качеству модели эквивалентны.")
        out("  РЕКОМЕНДАЦИЯ: challenger можно переводить в Production (он не хуже),")
        out("  либо продлить тест и набрать больше трафика.")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"\nОтчёт сохранён: {out_path}")


if __name__ == '__main__':
    analyze()
