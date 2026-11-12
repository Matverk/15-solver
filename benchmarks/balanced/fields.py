"""Воспроизводит поля исследования из cases.json командой python fields.py КАТАЛОГ."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import checker
import defines as ud
from main import writeout_result


def make_field(case):
    """Строит поле по размерам, типу перемешивания и семени из записи case."""
    rows, cols = case['shape']
    rng = np.random.default_rng(case['seed'])
    kind = case['shuffle']
    if kind in ('permutation', 'impossible'):
        field = rng.permutation(rows * cols).reshape(rows, cols)
        field[field == 0] = ud.EMPTY_CELL_VALUE
        if checker.is_solvable(field) != (kind == 'permutation'):
            a, b = np.flatnonzero(field.ravel() > 0)[:2]
            field.flat[a], field.flat[b] = int(field.flat[b]), int(field.flat[a])
        return field

    field = np.arange(1, rows * cols + 1).reshape(rows, cols)
    field[-1, -1] = ud.EMPTY_CELL_VALUE
    row, col = rows-1, cols-1
    previous = None

    def move(next_cell):
        """Перемещает пустую клетку, запоминая предыдущую для исключения немедленного обратного шага."""
        nonlocal row, col, previous
        previous = (row, col)
        field[row, col], field[next_cell] = int(field[next_cell]), int(field[row, col])
        row, col = next_cell

    if kind == 'walk':
        steps = [(-1, 0)] * (rows//3) + [(0, -1)] * (cols//3)
        rng.shuffle(steps)
        for dy, dx in steps:
            move((row+dy, col+dx))
    for _ in range(14 if kind == 'corner' else 4*rows+18):
        cells = [(row+dy, col+dx) for dy, dx in ud.intdir2blank_offset.values()
                 if 0 <= row+dy < rows and 0 <= col+dx < cols and (row+dy, col+dx) != previous]
        move(cells[int(rng.integers(len(cells)))])
    return field


def write_fields(destination):
    """Записывает воспроизводимые входы в destination и сверяет контрольную сумму расстановки и цен."""
    cases = json.loads(Path(__file__).with_name('cases.json').read_text(encoding='utf8'))
    destination.mkdir(parents=True, exist_ok=True)
    for case in cases:
        field = make_field(case)
        costs = np.asarray(case['prices'])
        signature = np.asarray([*field.shape, *costs, *field.flat], dtype='<i8').tobytes()
        if hashlib.sha256(signature).hexdigest() != case['sha256']:
            raise ValueError(f"Не совпала контрольная сумма поля {case['name']}")
        result = checker.check_order(field, costs, [])
        writeout_result(destination / (case['name']+'.txt'), result.target, field, costs, [])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='Каталог для входных файлов')
    write_fields(parser.parse_args().destination)
