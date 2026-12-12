"""Подбор и проверка исследовательской модели по группам расстановок без запуска решателя."""
import math
import statistics
from collections import Counter

from .predict import select_features


FEATURES = ('axis_ratio', 'mean_distance', 'expensive_md_share', 'expensive_conflicts',
            'cheap_conflicts', 'disorder_span', 'aspect')
CONFIGS = (dict(depth=0, min_groups=3), dict(depth=1, min_groups=3), dict(depth=2, min_groups=3))



def weight_rows(rows):
    """Даёт одинаковый общий вес каждому полю, независимо от числа вариантов его цен."""
    counts = Counter(row['group'] for row in rows)
    return [dict(row, weight=1 / counts[row['group']]) for row in rows]


def leaf(rows):
    """Выбирает режим с наименьшей взвешенной относительной переплатой; равенство разрешает в пользу M."""
    losses = {arm: sum(row['weight'] * row['losses'][arm] for row in rows) for arm in ('M', 'X')}
    mode = min(('M', 'X'), key=lambda arm: losses[arm])
    return dict(mode=mode, groups=len({row['group'] for row in rows}), cases=len(rows)), losses[mode]


def grow(rows, depth, min_groups):
    """Строит дерево глубины не более двух; каждый лист содержит минимум три разных поля."""
    best, best_loss = leaf(rows)
    if not depth:
        return best, best_loss
    for feature in FEATURES:
        values = sorted({row['features'][feature] for row in rows})
        for low, high in zip(values, values[1:]):
            if not math.isfinite(low + high):
                continue
            threshold = low + (high - low) / 2
            left = [row for row in rows if row['features'][feature] <= threshold]
            right = [row for row in rows if row['features'][feature] > threshold]
            if min(len({row['group'] for row in part}) for part in (left, right)) < min_groups:
                continue
            le, loss_le = grow(left, depth - 1, min_groups)
            gt, loss_gt = grow(right, depth - 1, min_groups)
            loss = loss_le + loss_gt
            if loss < best_loss - 1e-12:
                best, best_loss = dict(feature=feature, threshold=threshold, le=le, gt=gt), loss
    return best, best_loss


def fit(rows, config):
    """Подбирает дерево на переданных группах, не обращаясь к диску и чужим результатам."""
    tree, _ = grow(weight_rows(rows), **config)
    return dict(version=1, tree=tree)


def evaluate(rows, model):
    """Считает цену ошибки выбора; ничья считается верным выбором любого режима."""
    results = []
    for row in rows:
        choice = select_features(row['features'], model)['mode']
        costs = row['costs']
        results.append(dict(name=row['name'], group=row['group'], mode=choice,
                            regret=costs[choice] - min(costs.values()), relative_regret=row['losses'][choice]))
    return results


def summarize(results):
    """Усредняет ошибки сначала внутри поля, затем между независимыми расстановками."""
    grouped = {}
    for result in results:
        grouped.setdefault(result['group'], []).append(result['relative_regret'])
    means = [statistics.mean(values) for values in grouped.values()]
    return dict(groups=len(means), cases=len(results), losses=sum(row['regret'] > 0 for row in results),
                mean_relative_regret=statistics.mean(means),
                worst_relative_regret=max(row['relative_regret'] for row in results),
                max_regret=max(row['regret'] for row in results),
                standard_error=statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else 0)


def cross_validate(rows, config):
    """Исключает сразу все цены одного поля: одна и та же расстановка не попадает в обучение и проверку."""
    results = []
    for group in sorted({row['group'] for row in rows}):
        train = [row for row in rows if row['group'] != group]
        test = [row for row in rows if row['group'] == group]
        results.extend(evaluate(test, fit(train, config)))
    return dict(config=config, summary=summarize(results), results=results)
