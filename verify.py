"""Проверка сохранённых результатов без сети и сторонних пакетов."""
import csv
import json
from pathlib import Path
from math import isclose

root = Path(__file__).resolve().parent

def read_csv(name):
    with (root / 'results' / name).open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))

def check():
    notebook = json.loads((root / 'HanStep.ipynb').read_text(encoding='utf8'))
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    assert len(cells) == 9
    for i, cell in enumerate(cells, 1):
        assert cell['execution_count'] == i and cell['outputs'], i
        assert all(o['output_type'] != 'error' for o in cell['outputs']), i
    rows = read_csv('predictions.csv')
    assert len(rows) == len({row['line'] for row in rows}) == 525
    scores = read_csv('scores.csv')
    best = max((s for s in scores if s['split'] == 'dev'), key=lambda s: float(s['macroF1']))
    assert best['model'] == 'AB'
    for m in ['A', 'B', 'C', 'AB', 'D']:
        pairs = [(int(r['level']), int(r[m])) for r in rows]
        accuracy = sum(a == b for a,b in pairs) / len(rows)
        f1 = []
        for k in range(1,7):
            correct = sum(a == b == k for a,b in pairs)
            f1.append(2 * correct / sum((a == k) + (b == k) for a,b in pairs))
        s = next(s for s in scores if s['model'] == m and s['split'] == 'test')
        assert isclose(accuracy, float(s['accuracy']))
        assert isclose(sum(f1)/6, float(s['macroF1']))
        print(m, f'accuracy={accuracy:.2%}, macro-F1={sum(f1)/6:.4f}')
    errors = [abs(int(r['level']) - int(r['AB'])) for r in rows]
    assert [errors.count(k) for k in range(3)] == [442,82,1]
    print('OK: 9/9 cells, 525 predictions, 5 models.')

if __name__ == '__main__':
    check()
