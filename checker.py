"""Проверяльщик порядка перемещений (ORDER)."""
from typing import NamedTuple
import numpy as np
import defines as ud    # константы и типы хранить здесь


class OrderError(ValueError):
    """Некорректное перемещение в ORDER"""


class CheckResult(NamedTuple):
    """Результат применения ORDER к полю"""
    final_field: np.ndarray     # поле после последнего перемещения
    moves_count: np.ndarray     # кол-во перемещений по направлениям в порядке стоимостей (U D L R)
    cost: int                   # Σ Cd * Nd
    placed: int                 # P - кол-во фишек на своих местах после последнего перемещения
    target: int                 # целевая функция F


def validate_field(field):
    """Проверяет, что на поле N x M стоят ровно фишки 1..N*M-1 и одна свободная клетка"""
    expected = set(range(1, field.size)) | {ud.EMPTY_CELL_VALUE}
    if set(field.flatten().tolist()) != expected:
        raise ValueError(f'На поле {field.shape[0]} x {field.shape[1]} должны быть фишки от 1 до {field.size-1} и одна свободная клетка')


def count_placed(field):
    """P - кол-во фишек на своих местах. Фишка k должна стоять в клетке k-1 (построчно), свободная клетка не считается"""
    flat = field.flatten()
    return int(np.count_nonzero(flat[:-1] == np.arange(1, flat.size)))


def is_solvable(field):
    """Можно ли привести поле к конечному расположению.
    Для поля хотя бы 2 x 2 инвариант: чётность перестановки всех клеток (вместе со свободной)
    плюс манхэттенское расстояние от свободной клетки до правого нижнего угла.
    Каждое перемещение меняет обе величины на 1, поэтому их сумма по модулю 2 не меняется,
    а все расположения с той же чётностью, что у конечного (0), достижимы (теорема Уилсона)."""
    rows, cols = field.shape
    flat = field.flatten().tolist()
    if rows == 1 or cols == 1:  # поле-линейка: фишки не могут обогнать друг друга
        tiles = [v for v in flat if v != ud.EMPTY_CELL_VALUE]
        return tiles == sorted(tiles)
    # куда должен попасть элемент из каждой клетки: фишка k -> клетка k-1, свободная -> последняя клетка
    target = [field.size-1 if v == ud.EMPTY_CELL_VALUE else v-1 for v in flat]
    seen = [False] * field.size
    cycles = 0
    for i in range(field.size):     # чётность перестановки = (кол-во элементов - кол-во циклов) mod 2
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = target[j]
    blank_row, blank_col = divmod(flat.index(ud.EMPTY_CELL_VALUE), cols)
    blank_dist = (rows-1-blank_row) + (cols-1-blank_col)
    return (field.size - cycles + blank_dist) % 2 == 0


def apply_order(field, order):
    """Применяет перемещения ORDER к полю, проверяя каждое. Возвращает поле после последнего перемещения
    и кол-во перемещений по направлениям (в порядке стоимостей U D L R).
    При некорректном перемещении бросает OrderError с его номером (нумерация с единицы)."""
    rows, cols = field.shape
    board = field.flatten().tolist()    # списки Python быстрее numpy при поэлементном доступе
    pos = [0] * field.size              # pos[k] - индекс клетки фишки k
    for idx, v in enumerate(board):
        if v != ud.EMPTY_CELL_VALUE:
            pos[v] = idx
    blank = board.index(ud.EMPTY_CELL_VALUE)
    moves_count = [0] * len(ud.DIRS_ORDER_KWS)

    for move_no, (tile, direction) in enumerate(np.asarray(order).reshape(-1, 2).tolist(), start=1):
        if direction not in ud.intdir2blank_offset:
            raise OrderError(f'Перемещение №{move_no}: у фишки {tile} не задано направление')
        move_str = f'Перемещение №{move_no} ({tile} {ud.intdir2str[direction]})'
        if not 1 <= tile < field.size:
            raise OrderError(f'{move_str}: на поле нет фишки {tile}')
        tile_row, tile_col = divmod(pos[tile], cols)
        d_row, d_col = ud.intdir2blank_offset[direction]
        to_row, to_col = tile_row+d_row, tile_col+d_col   # куда поедет фишка
        if not (0 <= to_row < rows and 0 <= to_col < cols) or to_row*cols+to_col != blank:
            raise OrderError(f'{move_str}: фишка {tile} не может сдвинуться {ud.intdir2name[direction]}, там нет свободной клетки')
        board[blank], board[pos[tile]] = tile, ud.EMPTY_CELL_VALUE  # фишка и свободная клетка меняются местами
        blank, pos[tile] = pos[tile], blank
        moves_count[ud.intdir2costidx[direction]] += 1

    return np.array(board, dtype=int).reshape(rows, cols), np.array(moves_count, dtype=int)


def move_cost(costs, counts):
    """Возвращает точную стоимость по четырём ценам и числам ходов фишек в порядке U/D/L/R."""
    # Даже при допустимой цене одного хода его произведение на число ходов может превысить int64.
    return sum(int(c) * int(n) for c, n in zip(costs, counts, strict=True))


def check_order(field, costs, order):
    """Режим проверки: применяет ORDER к полю и считает целевую функцию F"""
    validate_field(field)
    final_field, moves_count = apply_order(field, order)
    cost = move_cost(costs, moves_count)
    placed = count_placed(final_field)
    return CheckResult(final_field, moves_count, cost, placed, ud.TILE_REWARD*placed - cost)
