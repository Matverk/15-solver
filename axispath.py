"""Односторонний поиск более дешёвого пути между точными расстановками внутреннего окна."""
from heapq import heappop, heappush
from time import monotonic
from typing import NamedTuple

import defines as ud


STATE_LIMIT = 25_000
WINDOW_SECONDS = 5.0
JOIN_RESERVE = 0.05  # остаток общего срока на сборку длинного ORDER
MAX_CELLS = 256      # одна байтовая метка на клетку, включая пустую


class _Label(NamedTuple):
    """Расстановка после поперечного хода, индекс пустоты, цена пути, оценка остатка и индекс родителя."""
    cells: bytes
    blank: int
    paid: int
    estimate: int
    parent: int


def _row_order(cells, blank, width):
    """Возвращает ключ рядов с пустотой в начале её ряда для сравнения достижимых прямым проездом меток."""
    first = blank - blank % width
    return cells[:first] + b'\x00' + cells[first:blank] + cells[blank + 1:]


def _crossings(node, goals, width, cheap, cross):
    """Для метки node выдаёт расстановку, пустоту, цену и остаточную оценку после проезда и поперечного шага."""
    row, start_col = divmod(node.blank, width)
    for columns in (range(start_col, width), range(start_col - 1, -1, -1)):
        board = bytearray(node.cells)
        blank = node.blank
        estimate = node.estimate
        for col in columns:
            dest = row * width + col
            if dest != blank:
                tile = board[dest]
                goal_col = goals[tile][1]
                estimate += cheap * (abs(blank % width - goal_col) - abs(col - goal_col))
                board[blank], board[dest] = tile, 0
                blank = dest
            paid = node.paid + abs(col - start_col) * cheap + cross
            for other in (blank - width, blank + width):
                if 0 <= other < len(board):
                    tile = board[other]
                    goal_row = goals[tile][0]
                    bound = estimate + cross * (abs(row - goal_row) - abs(other // width - goal_row))
                    board[blank], board[other] = tile, 0
                    yield bytes(board), other, paid, bound
                    board[blank], board[other] = 0, tile


def _restore(start, target, labels, endpoint, goal_blank, transpose, costs):
    """Возвращает ходы с исходными номерами и их точную цену, проверяя конечное поле окна."""
    crossings = []
    while labels[endpoint].parent >= 0:
        crossings.append(labels[endpoint].blank)
        endpoint = labels[endpoint].parent
    width = start.shape[1]
    blank = labels[0].blank
    path = [blank]
    # В каждой строке пустота доходит до столбца следующего перехода, в последней — до цели.
    for dest in [*reversed(crossings), goal_blank]:
        bend = blank - blank % width + dest % width
        step = 1 if bend > blank else -1
        path.extend(range(blank + step, bend + step, step))
        if dest != bend:
            path.append(dest)
        blank = dest
    board = start.ravel().tolist()
    order = []
    price = 0
    directions = {((dx, dy) if transpose else (dy, dx)): direction
                  for direction, (dy, dx) in ud.intdir2blank_offset.items()}
    for blank, other in zip(path, path[1:]):
        y, x = divmod(blank, width)
        ny, nx = divmod(other, width)
        direction = directions[y - ny, x - nx]
        order.append([board[other], direction])
        price += costs[ud.intdir2costidx[direction]]
        board[blank], board[other] = board[other], ud.EMPTY_CELL_VALUE
    if board != target.ravel().tolist():
        raise ValueError('Осевой поиск нарушил конечную расстановку окна')
    return order, price


def cheaper_path(start, target, costs, ceiling, until):
    """Ищет путь из start в target дешевле ceiling до срока until. Возвращает (ходы, экономия) либо None."""
    if start.size > MAX_CELLS or ceiling <= 0 or monotonic() >= until:
        return None
    costs = tuple(map(int, costs))
    up, down, left, right = costs
    transpose = up + down < left + right
    if transpose:
        start, target = start.T, target.T
    width = start.shape[1]
    numbers = {ud.EMPTY_CELL_VALUE: 0}
    for tile in start.flat:
        if tile != ud.EMPTY_CELL_VALUE:
            numbers[tile] = len(numbers)
    first = bytes(numbers[tile] for tile in start.flat)
    last = bytes(numbers[tile] for tile in target.flat)
    blank, goal_blank = first.index(0), last.index(0)
    y, x = divmod(blank, width)
    gy, gx = divmod(goal_blank, width)
    dr, dc = (gx - x, gy - y) if transpose else (gy - y, gx - x)
    # Для фиксированных концов удвоенная исходная цена отличается от осевой на константу.
    offset = (up - down) * dr + (left - right) * dc
    upper = 2 * int(ceiling) - offset
    cheap, cross = sorted((up + down, left + right))
    goals = [None] * len(last)
    for pos, tile in enumerate(last):
        goals[tile] = divmod(pos, width)
    estimate = sum(cross * abs(pos // width - goals[tile][0]) + cheap * abs(pos % width - goals[tile][1])
                   for pos, tile in enumerate(first) if tile)
    if estimate >= upper:
        return None

    goal_key = _row_order(last, goal_blank, width)
    first_key = _row_order(first, blank, width)
    labels = [_Label(first, blank, 0, estimate, -1)]
    groups = {first_key: {blank: 0}}
    queue = [(estimate, 0, 0)]
    endpoint = None
    if first_key == goal_key:
        upper = cheap * abs(blank - goal_blank)
        endpoint = 0
    while queue and len(labels) < STATE_LIMIT and monotonic() < until:
        bound, _, index = heappop(queue)
        if bound >= upper:
            break
        node = labels[index]
        if groups[_row_order(node.cells, node.blank, width)].get(node.blank) != index:
            continue
        for cells, dest, paid, estimate in _crossings(node, goals, width, cheap, cross):
            if paid + estimate >= upper:
                continue
            key = _row_order(cells, dest, width)
            group = groups.setdefault(key, {})
            # Одинаковый порядок фишек позволяет доехать до другой позиции пустоты за известную цену.
            if any(labels[i].paid + cheap * abs(pos - dest) <= paid for pos, i in group.items()):
                continue
            for pos, i in list(group.items()):
                if paid + cheap * abs(pos - dest) <= labels[i].paid:
                    del group[pos]
            child = len(labels)
            labels.append(_Label(cells, dest, paid, estimate, index))
            group[dest] = child
            heappush(queue, (paid + estimate, -paid, child))
            if key == goal_key:
                upper = paid + cheap * abs(dest - goal_blank)
                endpoint = child
            if len(labels) >= STATE_LIMIT:
                break
    if endpoint is None:
        return None
    order, price = _restore(start, target, labels, endpoint, goal_blank, transpose, costs)
    if price >= ceiling or 2 * price != upper + offset:
        raise ValueError('Не подтверждена экономия осевого пути в исходных ценах')
    return order, int(ceiling) - price
