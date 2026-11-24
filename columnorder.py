"""Поиск окончания ORDER по порядку фишек вдоль более дешёвой оси."""

from dataclasses import dataclass, field
from functools import lru_cache
from heapq import heappop, heappush
from time import monotonic
from typing import NamedTuple

import numpy as np

import checker as ch
import defines as ud


SECONDS = 30.0
STATE_LIMIT = 25_000
REWINDS = (8, 24, 64)
K = ud.TILE_REWARD
EMPTY = ud.EMPTY_CELL_VALUE


class Node(NamedTuple):
    """Состояние после поперечного хода и его родитель для восстановления обычных ходов."""

    columns: tuple
    row: int
    col: int
    paid: int
    placed: int
    bound: int
    parent: int


class SearchResult(NamedTuple):
    """Улучшившее продолжение, итоговая F со стоимостью префикса и расход поиска."""

    moves: list | None
    value: int | float
    states: int
    stop: str


@dataclass
class TailStats:
    """Сведения о поиске и числе установленных фишек в возвращённом ORDER, если его удалось воспроизвести."""

    anchors: list[tuple[int, int, str]] = field(default_factory=list)
    before: int | None = None
    after: int | None = None
    cut: int | None = None
    skipped: str | None = None
    placed: int | None = None


def _restore(board, directions, nodes, endpoint):
    """Восстанавливает ходы фишек по пересечениям столбцов и конечной строке пустой клетки."""
    index, last_row = endpoint
    crossings = []
    while index:
        node = nodes[index]
        crossings.append((node.row, node.col))
        index = node.parent
    cells = board.tolist()
    row, col = nodes[0].row, nodes[0].col
    moves = []
    crossings.reverse()
    crossings.append((last_row, crossings[-1][1] if crossings else col))
    for target_row, target_col in crossings:
        while row != target_row:
            step = 1 if target_row > row else -1
            tile = cells[row + step][col]
            moves.append([tile, directions[0 if step > 0 else 1]])
            cells[row][col], cells[row + step][col] = tile, EMPTY
            row += step
        if col != target_col:
            tile = cells[row][target_col]
            moves.append([tile, directions[2 if target_col > col else 3]])
            cells[row][col], cells[row][target_col] = tile, EMPTY
            col = target_col
    return moves


def search_tail(field, costs, force, prefix_cost, floor, until=None, state_limit=None):
    """Ищет продолжение от field со строгим превышением floor с учётом prefix_cost.

    В режиме force допускается только полная сборка. Без ограничений по монотонному
    сроку until и числу записанных состояний поиск исчерпывает все полезные варианты.
    """
    if until is not None and monotonic() >= until:
        return SearchResult(None, floor, 0, 'время')
    u, d, l, r = map(int, costs)
    transpose = l + r < u + d
    board = field.T if transpose else field
    height, width = board.shape
    up, down, left, right = (l, r, u, d) if transpose else (u, d, l, r)
    udlr = (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL)
    directions = (udlr[2], udlr[3], udlr[0], udlr[1]) if transpose else udlr
    free = up == down == 0
    tile_count = field.size - 1
    original_width = field.shape[1]
    goal_rows = [0] * (tile_count + 1)
    goal_cols = [0] * (tile_count + 1)
    for tile in range(1, tile_count + 1):
        y, x = divmod(tile - 1, original_width)
        goal_rows[tile], goal_cols[tile] = (x, y) if transpose else (y, x)

    @lru_cache(maxsize=65_536)
    def credit(tile, row, col):
        """Верхняя оценка вклада фишки с вычетом минимальной цены пути на её место."""
        dy, dx = goal_rows[tile] - row, goal_cols[tile] - col
        distance = (dy * down if dy >= 0 else -dy * up) + (dx * right if dx >= 0 else -dx * left)
        return K - distance if force else max(0, K - distance)

    sequences = []
    numbers = {}

    def intern(sequence):
        """Разделяет одинаковые столбцы между узлами и даёт им точные целочисленные ключи."""
        number = numbers.setdefault(sequence, len(sequences))
        if number == len(sequences):
            sequences.append(sequence)
        return number

    def shift(tile, row, col, new_row, new_col):
        """Возвращает изменения P и верхней границы при одном ходе фишки."""
        gy, gx = goal_rows[tile], goal_cols[tile]
        placed = (gy == new_row and gx == new_col) - (gy == row and gx == col)
        return placed, credit(tile, new_row, new_col) - credit(tile, row, col)

    def alignments(node):
        """Перебирает все способы закончить осевой отрезок, включая остановку прямо в узле."""
        yield node.row, node.paid, node.placed, node.bound
        short = sequences[node.columns[node.col]]
        for step, price, edge in ((1, up, height), (-1, down, -1)):
            paid, placed, bound = node.paid, node.placed, node.bound
            for row in range(node.row + step, edge, step):
                old = row - step
                tile = short[min(row, old)]
                dp, db = shift(tile, row, node.col, old, node.col)
                paid += price
                placed += dp
                bound += db
                yield row, paid, placed, bound

    ids = []
    placed = bound = 0
    for col, column in enumerate(board.T.tolist()):
        if until is not None and monotonic() >= until:
            return SearchResult(None, floor, 0, 'время')
        line = []
        for row, tile in enumerate(column):
            if tile == EMPTY:
                blank_row, blank_col = row, col
            else:
                line.append(tile)
                placed += (goal_rows[tile], goal_cols[tile]) == (row, col)
                bound += credit(tile, row, col)
        ids.append(intern(tuple(line)))
    root = Node(tuple(ids), blank_row, blank_col, prefix_cost, placed, bound, -1)
    nodes = [root]
    best_cost = {(root.columns, -1 if free else root.row): root.paid}
    queue = [(prefix_cost - bound, -placed, -prefix_cost, 0)]
    best, endpoint = floor, None
    stop = 'исчерпан'
    while queue:
        if until is not None and monotonic() >= until:
            stop = 'время'
            break
        neg_upper, _, _, index = heappop(queue)
        if -neg_upper <= best:
            break
        node = nodes[index]
        if node.paid != best_cost[node.columns, -1 if free else node.row]:
            continue
        short = sequences[node.columns[node.col]]
        for row, paid, placed, bound in alignments(node):
            if until is not None and monotonic() >= until:
                stop = 'время'
                break
            value = K * placed - paid
            if value > best and (not force or placed == tile_count):
                best, endpoint = value, (index, row)
            if bound - paid <= best:
                continue
            if state_limit is not None and len(nodes) >= state_limit:
                stop = 'состояния'
                continue
            for col, price in ((node.col - 1, right), (node.col + 1, left)):
                if not 0 <= col < width:
                    continue
                full = sequences[node.columns[col]]
                tile = full[row]
                dp, db = shift(tile, row, col, row, node.col)
                new_cost, new_bound = paid + price, bound + db
                if new_bound - new_cost <= best:
                    continue
                cols = list(node.columns)
                cols[node.col] = intern(short[:row] + (tile,) + short[row:])
                cols[col] = intern(full[:row] + full[row + 1:])
                cols = tuple(cols)
                key = cols, -1 if free else row
                if new_cost >= best_cost.get(key, float('inf')):
                    continue
                if state_limit is not None and len(nodes) >= state_limit:
                    stop = 'состояния'
                    break
                best_cost[key] = new_cost
                entry = Node(cols, row, col, new_cost, placed + dp, new_bound, index)
                heappush(queue, (new_cost - new_bound, -entry.placed, -new_cost, len(nodes)))
                nodes.append(entry)
    tail = None if endpoint is None else _restore(board, directions, nodes, endpoint)
    return SearchResult(tail, best, len(nodes), stop)


def improve_tail(field, costs, moves, force, until=None, stats=None):
    """Заменяет до 64 последних ходов moves при строгом росте F и возвращает готовый ORDER.

    Срок until и лимит этапа включают подготовку точек старта. Неизменённый объект moves
    возвращается при равенстве, истечении времени до поиска или отсутствии улучшения.
    При переданном TailStats сохраняет сведения о вызове для диагностического CLI.
    """
    started = monotonic()
    until = min(started + SECONDS, until) if until is not None else started + SECONDS
    placed = None

    def skip(reason):
        """Возвращает исходный путь и отмечает причину пропуска при запросе статистики."""
        if stats is not None:
            stats.skipped = reason
            stats.placed = placed
        return moves

    if started >= until:
        return skip('deadline')
    cells = field.ravel().tolist()
    blank = cells.index(EMPTY)
    offsets = {d: dy * field.shape[1] + dx for d, (dy, dx) in ud.intdir2blank_offset.items()}
    prices = {d: int(costs[i]) for d, i in ud.intdir2costidx.items()}
    paid = 0
    for i, (tile, direction) in enumerate(moves):
        if i % 4096 == 0 and monotonic() >= until:
            return skip('replay_deadline')
        cells[blank] = int(tile)
        blank -= offsets[direction]
        paid += prices[direction]
    cells[blank] = EMPTY
    placed = sum(tile == i + 1 for i, tile in enumerate(cells))
    if force and placed != field.size - 1:
        return skip('partial')
    initial = best = K * placed - paid
    rewinds = REWINDS if force else (0, *REWINDS)
    starts = sorted({max(0, len(moves) - n) for n in rewinds}, reverse=True)
    cut, replacement = len(moves), None
    for i, start in enumerate(starts):
        now = monotonic()
        if now >= until:
            break
        share = now + (until - now) / (len(starts) - i)
        while cut > start:
            cut -= 1
            tile, direction = moves[cut]
            src = blank + offsets[direction]
            cells[blank], cells[src] = int(tile), EMPTY
            blank = src
            paid -= prices[direction]
        board = np.asarray(cells, dtype=field.dtype).reshape(field.shape)
        found = search_tail(board, costs, force, paid, best, share, STATE_LIMIT)
        if stats is not None:
            stats.anchors.append((len(moves) - cut, found.states, found.stop))
        if found.moves is not None:
            checked = ch.check_order(board, costs, found.moves)
            if checked.target - paid != found.value or (force and checked.placed != field.size - 1):
                raise ValueError('Ошибочная оценка или воспроизведение окончания по столбцам')
            best, replacement = found.value, (cut, found.moves)
            placed = checked.placed
    if stats is not None:
        stats.before, stats.after = initial, best
        stats.placed = placed
    if replacement is None:
        return moves
    cut, tail = replacement
    if stats is not None:
        stats.cut = cut
    return list(moves[:cut]) + tail
