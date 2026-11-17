"""Выбирает один способ выравнивания по ценам и исходному полю, не вызывая поиск."""
import json
from functools import lru_cache
from pathlib import Path

from .field_features import features


@lru_cache(maxsize=1)
def load_model():
    """Однократно читает зафиксированную модель из соседнего файла model.json."""
    model = json.loads(Path(__file__).with_name('model.json').read_text('utf8'))
    if model['version'] != 1:
        raise ValueError('Неизвестная версия предсказателя')
    return model


def select_features(values, model):
    """Возвращает M/X и объяснение выбора по готовым признакам без обращения к решателю."""
    if values['equal_axis_sums']:
        return dict(mode='M', reason='Суммы цен осей равны; полные пути имеют одинаковый порядок по цене.',
                    path=[], groups=None)
    if values['cheap_axis_free']:
        return dict(mode='X', reason='Одна ось бесплатна; защитное правило сохраняет эту возможность.',
                    path=[], groups=None)
    node = model['tree']
    path = []
    while 'feature' in node:
        name, threshold = node['feature'], node['threshold']
        value = values[name]
        branch = 'le' if value <= threshold else 'gt'
        path.append(dict(feature=name, value=value, threshold=threshold, branch=branch))
        node = node[branch]
    return dict(mode=node['mode'], reason='Эмпирическое правило; гарантия лучшего F отсутствует.',
                path=path, groups=node['groups'])


def select(field, costs, model=None):
    """Возвращает режим и его объяснение; входы — исходная доска NumPy и четыре цены U/D/L/R."""
    return select_features(features(field, costs), load_model() if model is None else model)


def working_prices(costs, mode):
    """Возвращает четыре целые рабочие цены; оценивать готовые пути следует в исходных ценах."""
    up, down, left, right = map(int, costs)
    if min(up, down, left, right) < 0:
        raise ValueError('Цены должны быть неотрицательными')
    if mode == 'M':
        mean = (up + down + left + right + 2) // 4
        return (mean,) * 4
    if mode == 'X':
        vertical, horizontal = up + down, left + right
        return vertical // 2, (vertical + 1) // 2, horizontal // 2, (horizontal + 1) // 2
    raise ValueError('Режим должен быть M или X')
