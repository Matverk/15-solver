"""Общие форматы калибровки и проверка исходных полей."""
import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import tempfile
import uuid

import checker
from defines import TILE_REWARD
from main import process_input_data
from solver import full_solve_bounds
from tools.price_policy.field_features import features


ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / 'benchmarks' / 'opencl60' / 'inputs'
SHORT = {'small4': 15, 'thin3': 20, 'dense12': 45, 'patch32': 45,
         'cross72': 45, 'walk84': 45, 'dense48': 60, 'dense100': 90}
CASES = {key: INPUTS / f'{key}.txt' for key in SHORT}
CASES.update(small4=ROOT / 'benchmarks/cases/4x4_seed17_1-1-1-1.txt',
             thin3=ROOT / 'benchmarks/beamprefix/3x12_1-9-3-2.txt')
# 2 - длинные замеры ещё на cross72, walk84 и patch32: профили версии 1 не содержат их и не принимаются
VERSION = 2
SOLVER_FILES = ('main.py', 'solver.py', 'checker.py', 'defines.py', 'fastbeam.py', 'fastpolish.py', 'fastwindow.py',
                'gpubeam.py', 'openclbeam.py', 'openclbeam.cl', 'openclorder.cl', 'beamprefix.py', 'columnorder.py',
                'pathsplice.py', 'endsearch.py', 'axispath.py', 'striproute.py')


@contextmanager
def exclusive(path):
    """Удерживает файловую блокировку до выхода из операции. При сбое её снимает ОС."""
    with path.open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f'Уже выполняется операция с блокировкой {path}') from exc
        yield


def solver_digest():
    """Возвращает отпечаток кода штатного решателя, одинаковый для LF и CRLF."""
    digest = hashlib.sha256()
    for name in SOLVER_FILES:
        digest.update(name.encode() + b'\0' + (ROOT / name).read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


def machine_id():
    """Возвращает локальный отпечаток ПК, позволяющий различить машины с одним сетевым именем."""
    node = uuid.getnode()
    identity = platform.node().casefold() if (node >> 40) & 1 else f'{node:012x}'
    return hashlib.sha256(identity.encode()).hexdigest()


def describe(path):
    """Для входного пути возвращает признаки, решаемость, отпечатки и верхнюю границу F."""
    field, prices, order = process_input_data(path)
    checker.validate_field(field)
    if len(order):
        raise ValueError('Вход уже содержит непустой ORDER')
    data = features(field, prices)
    rows, cols = map(int, field.shape)
    costs = list(map(int, prices))
    shape = f'{rows}x{cols}:'.encode() + field.astype('<i8', copy=False).tobytes()
    layout = hashlib.sha256(shape).hexdigest()
    identity = hashlib.sha256((layout + str(costs)).encode()).hexdigest()
    lower = int(full_solve_bounds(field, prices)[0])
    return {'rows': rows, 'cols': cols, 'costs': costs, 'layout': layout, 'id': identity,
            'solvable': checker.is_solvable(field), 'lower_cost': lower,
            'upper_f': int(TILE_REWARD) * (rows * cols - 1) - lower,
            'disorder_cells': round(rows * cols * data['disorder_span']),
            **{key: data[key] for key in ('misplaced_fraction', 'mean_distance', 'disorder_span',
                                           'vertical_sum', 'horizontal_sum')}}


def write_json(path, value):
    """Атомарно записывает значение JSON по пути, сохраняя прежний файл при ошибке."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                        encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def solver_args(settings, source, answer, limit):
    """Строит переносимые аргументы штатного main.py для настроек ПК, поля и ответа."""
    args = ['main.py', str(source), str(answer), '-f', '-mp', str(settings['workers']), '-t', str(limit)]
    if settings['backend'] == 'cpu':
        args.append('--cpu')
    elif settings['backend'] == 'opencl':
        args.extend(['--opencl', settings['device']])
    return args
