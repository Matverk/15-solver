"""Сравнивает память родителя при передаче и выборе ответов без дорогого поиска.

Каждый запуск измеряет одну версию решателя в отдельном процессе Python. Пример:
python -B tools/benchmark_result_memory.py --repo . --moves 120000 --workers 4

Используются настоящий план _solve_candidates, _run и процессы spawn. Только
_candidates заменяется четырьмя полными законными ответами на поле 100 x 100.
Это замер хранения и передачи ответов, а не качества и скорости самих поисков.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
FIELD_SIDE = 100
CYCLE_LENGTH = 12
VARIANT_EXTRA_CYCLES = (3, 1, 0, 2)
_variant_moves = 120000


def load_solver(repo):
    """Импортирует solver из каталога repo и возвращает модуль именно этой версии."""
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    solver = importlib.import_module('solver')
    if Path(solver.__file__).resolve().parent != repo:
        raise RuntimeError('Загружен solver из другого каталога; нужен отдельный запуск Python')
    return solver


def initialize_worker(repo, moves):
    """Настраивает процесс для repo и длины moves; подменяет только генератор ответов."""
    global _variant_moves
    _variant_moves = moves
    solver = load_solver(repo)
    solver._quiet(False, True)
    solver._candidates = synthetic_candidates


def make_cycle(field):
    """Возвращает 12 законных ходов, восстанавливающих исходное собранное поле field."""
    import defines as ud

    board = field.flatten().tolist()
    original = board.copy()
    blank = board.index(ud.EMPTY_CELL_VALUE)
    columns = field.shape[1]
    steps = ((-1, ud.RIGHT_IVAL), (-columns, ud.DOWN_IVAL),
             (1, ud.LEFT_IVAL), (columns, ud.UP_IVAL))
    moves = []
    for _ in range(3):
        for offset, direction in steps:
            neighbor = blank + offset
            tile = board[neighbor]
            moves.append((tile, direction))
            board[blank], board[neighbor] = tile, ud.EMPTY_CELL_VALUE
            blank = neighbor
    if board != original:
        raise AssertionError('Контрольный цикл не вернул исходное поле')
    return moves


def synthetic_candidates(field, costs, kind, param):
    """Для параметров метода возвращает четыре полных пути с воспроизводимой длиной.

    field задаёт собранное поле; costs сохраняет контракт _candidates. kind и param
    определяют небольшую добавку к длине, одинаковую в обеих версиях решателя.
    Лучший вариант имеет индекс 2; одинаковые добавки создают ничьи между методами.
    """
    cycle = make_cycle(field)
    offset = sum(repr((kind, param)).encode('utf-8')) % 4
    repeats = _variant_moves // CYCLE_LENGTH + offset
    # Каждый ход получает отдельный список: повторение списка целиком занизило бы
    # объём pickle и память родителя из-за общих ссылок на одни и те же строки.
    return [[[tile, direction]
             for _ in range(repeats + extra)
             for tile, direction in cycle]
            for extra in VARIANT_EXTRA_CYCLES]


def memory_snapshot(process):
    """Возвращает текущую и пиковую память родителя process в байтах по данным ОС."""
    info = process.memory_info()
    return {'rss_bytes': info.rss,
            'peak_rss_bytes': getattr(info, 'peak_wset', None),
            'private_bytes': getattr(info, 'private', None)}


def source_info(repo):
    """Возвращает коммит и хеш solver.py в repo, включая ещё не закоммиченные правки."""
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, encoding='utf-8',
                            errors='replace', timeout=10, check=True)
    return {'repo': str(repo), 'commit': result.stdout.strip(),
            'solver_sha256': hashlib.sha256((repo / 'solver.py').read_bytes()).hexdigest(),
            'benchmark_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def measure(repo, moves, workers):
    """Измеряет выбранную версию repo на путях длины moves в workers процессах.

    Возвращает JSON-совместимый отчёт с пиком памяти родителя, временем, оценками
    всех вариантов и независимой проверкой победителя. Поисковые алгоритмы не идут.
    """
    import psutil

    initialize_worker(str(repo), moves)
    solver = importlib.import_module('solver')
    import checker as ch
    import defines as ud
    import numpy as np

    solver.workers = workers
    field = np.arange(1, FIELD_SIDE ** 2 + 1, dtype=np.int64).reshape(FIELD_SIDE, FIELD_SIDE)
    field[-1, -1] = ud.EMPTY_CELL_VALUE
    costs = np.ones(len(ud.DIRS_ORDER_KWS), dtype=np.int64)
    cycle = make_cycle(field)
    checked_cycle = ch.check_order(field, costs, cycle)
    if not np.array_equal(checked_cycle.final_field, field):
        raise AssertionError('Проверка ходов контрольного цикла не прошла')

    scores = []
    supports_scores = 'scores' in inspect.signature(solver._solve_candidates).parameters
    kwargs = {'scores': scores} if supports_scores else {}
    process = psutil.Process()
    before = memory_snapshot(process)
    started = time.perf_counter()
    with solver.ProcessPoolExecutor(max_workers=workers,
                                    mp_context=multiprocessing.get_context('spawn'),
                                    initializer=initialize_worker,
                                    initargs=(str(repo), moves)) as pool:
        found = solver._solve_candidates(field, costs, True, True, pool,
                                         spread=True, first=True, auto=False, **kwargs)
        winner = None
        winner_name = None
        winner_score = -float('inf')
        for order, name in found:
            if order is None:
                continue
            value = int(solver._score(field, costs, order))
            if not supports_scores:
                scores.append((value, name))
            # Строгое сравнение сохраняет прежний приоритет метода при равной F.
            if value > winner_score:
                winner, winner_name, winner_score = order, name, value
    elapsed = time.perf_counter() - started
    after_selection = memory_snapshot(process)
    if winner is None or not scores:
        raise AssertionError('Решатель не вернул контрольных ответов')

    # Новая версия сообщает оценки по мере готовности процессов, старая — по плану.
    # Сортировка с сохранением дублей позволяет сравнить все оценки между запусками.
    scores = sorted((int(value), name) for value, name in scores)
    expected_score = max(value for value, _ in scores)
    checked = ch.check_order(field, costs, winner)
    full = checked.placed == field.size - 1
    if not full or checked.target != winner_score or checked.cost != len(winner):
        raise AssertionError('Победитель не прошёл независимую проверку полноты, F или стоимости')
    if winner_score != expected_score or (winner_score, winner_name) not in scores:
        raise AssertionError('Победитель не соответствует максимальной оценке методов')
    order_hash = hashlib.sha256(np.asarray(winner, dtype='<i8').tobytes()).hexdigest()
    scores_hash = hashlib.sha256(json.dumps(scores, ensure_ascii=False,
                                            separators=(',', ':')).encode('utf-8')).hexdigest()
    after_validation = memory_snapshot(process)
    if len(scores) % len(VARIANT_EXTRA_CYCLES):
        raise AssertionError('В отчёте потеряны оценки контрольных вариантов')

    return {
        'case': 'synthetic_candidate_transport',
        'description': 'Передача и выбор полных ответов; реальные поиски заменены контрольными путями',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'source': source_info(repo),
        'python': sys.version,
        'executable': sys.executable,
        'platform': platform.platform(),
        'psutil_version': psutil.__version__,
        'workers': workers,
        'start_method': 'spawn',
        'field_shape': list(field.shape),
        'costs': costs.tolist(),
        'force': True,
        'gpu': False,
        'base_moves': moves,
        'variants_per_task': len(VARIANT_EXTRA_CYCLES),
        'task_count': len(scores) // len(VARIANT_EXTRA_CYCLES),
        'variant_count': len(scores),
        'generated_moves': sum(ud.TILE_REWARD * (field.size - 1) - value for value, _ in scores),
        'returned_path_count': len(found),
        'scalar_scores_supported': supports_scores,
        'wall_seconds': elapsed,
        'wall_scope': 'Запуск пула, создание и передача путей, выбор победителя, завершение пула',
        'memory': {'before': before, 'after_selection': after_selection,
                   'after_validation': after_validation,
                   'peak_rss_bytes': after_selection['peak_rss_bytes'],
                   'scope': 'Родитель; пик процесса с запуска до выбора, без независимой проверки',
                   'metric': 'psutil.memory_info().peak_wset' if sys.platform == 'win32' else None},
        'winner': {'name': winner_name, 'moves': len(winner), 'F': winner_score,
                   'cost': int(checked.cost), 'placed': int(checked.placed), 'full': full,
                   'order_sha256': order_hash,
                   'hash_encoding': 'Пары (фишка, направление), int64, little-endian, без заголовка'},
        'scores': scores,
        'scores_order': 'По возрастанию F, затем по названию; дубли сохранены',
        'scores_sha256': scores_hash,
    }


def main():
    """Разбирает параметры командной строки и записывает один отчёт JSON в файл или stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT, help='Каталог проверяемой версии решателя')
    parser.add_argument('--moves', type=int, default=120000,
                        help='Базовая длина пути; округляется вверх до кратного 12 (по умолчанию 120000)')
    parser.add_argument('--workers', type=int, default=4, help='Число процессов (по умолчанию 4)')
    parser.add_argument('--output', type=Path, help='Файл JSON; без этого параметра выводится в stdout')
    args = parser.parse_args()
    repo = args.repo.resolve()
    if not (repo / 'solver.py').is_file():
        parser.error('--repo должен указывать на каталог с solver.py')
    if args.moves <= 0 or args.workers <= 0:
        parser.error('--moves и --workers должны быть положительными')
    moves = (args.moves + CYCLE_LENGTH - 1) // CYCLE_LENGTH * CYCLE_LENGTH
    report = measure(repo, moves, args.workers)
    report['requested_moves'] = args.moves
    text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output is None:
        print(text, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
