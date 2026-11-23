"""Поиск более выгодного окончания готового ORDER одиночными ходами."""

import time

import checker as ch
import defines as ud


TAIL_DEPTH = 12
TAIL_DEPTHS = (TAIL_DEPTH, 16, 22)
TAIL_REWINDS = (0, 4, 8, 16)

FULL_TAIL_REWINDS = (32, 48)
FULL_TAIL_SECONDS = 8.0
FULL_TAIL_NODE_LIMIT = 400_000


def improve_tail(field, costs, moves, until=None, depth=TAIL_DEPTH):
    """Возвращает лучший ORDER после замены конца moves на поле field при ценах costs.
    Проверяет до depth ходов с каждого старта. Можно остановиться после любого хода.
    until задаёт предел по time.monotonic(). При равенстве сохраняется moves.
    """
    if until is not None and time.monotonic() >= until:
        return moves
    rows, cols = field.shape
    result = ch.check_order(field, costs, moves)
    cells = result.final_field.ravel().tolist()
    blank = cells.index(ud.EMPTY_CELL_VALUE)
    prices = {d: int(costs[i]) for d, i in ud.intdir2costidx.items()}
    value = result.target
    if value == ud.TILE_REWARD * (field.size - 1):
        return moves
    best = value
    best_end = None
    path = []
    neighbours = {}
    max_gain = max(0, ud.TILE_REWARD - min(prices.values()))

    def search(z, previous, score, left):
        """Проверяет продолжения от пустой клетки z и запоминает только улучшивший хвост."""
        nonlocal best, best_end
        if score > best:
            best = score
            best_end = cut, path.copy()
        # Один сдвиг ставит на место самое большее одну фишку. Возврат сразу назад тоже не прибавит F.
        if not left or score + left * max_gain <= best:
            return
        # После проверки времени раскрывается поддерево не глубже восьми ходов.
        if left == 8 and until is not None and time.monotonic() >= until:
            raise TimeoutError
        if z not in neighbours:
            y, x = divmod(z, cols)
            neighbours[z] = [(z - dy*cols - dx, d, prices[d]) for d, (dy, dx) in ud.intdir2blank_offset.items()
                             if 0 <= y-dy < rows and 0 <= x-dx < cols]
        for q, d, fee in neighbours[z]:
            if q == previous:
                continue
            tile = cells[q]
            cells[z], cells[q] = tile, ud.EMPTY_CELL_VALUE
            path.append([tile, d])
            change = (tile == z+1) - (tile == q+1)
            search(q, z, score + ud.TILE_REWARD * change - fee, left-1)
            path.pop()
            cells[z], cells[q] = ud.EMPTY_CELL_VALUE, tile

    cut = len(moves)
    for start in sorted({max(0, cut-back) for back in TAIL_REWINDS}, reverse=True):
        if until is not None and time.monotonic() >= until:
            break
        # Один раз восстанавливаем конечное поле, затем отменяем всего до 16 ходов между точками старта.
        while cut > start:
            cut -= 1
            tile, d = moves[cut]
            dy, dx = ud.intdir2blank_offset[d]
            q = blank + dy*cols + dx
            tile = int(tile)
            value += ud.TILE_REWARD * ((tile == blank+1) - (tile == q+1)) + prices[d]
            cells[blank], cells[q] = tile, ud.EMPTY_CELL_VALUE
            blank = q
        try:
            search(blank, -1, value, depth)
        except TimeoutError:
            # Улучшивший хвост уже скопирован. Оставшиеся ветви и точки старта после срока не нужны.
            break
    if best_end is None:
        return moves
    cut, tail = best_end
    return list(moves[:cut]) + tail


def _cheaper_full_tail(field, costs, ceiling, max_depth, until):
    """Ищет полную сборку дешевле ceiling не длиннее max_depth до срока until.

    Возвращает лучший найденный список ходов или None. Лимит посещений общий для всех глубин этой точки.
    """
    rows, cols = field.shape
    cells = field.ravel().tolist()
    blank = cells.index(ud.EMPTY_CELL_VALUE)
    up, down, left, right = map(int, costs)
    pair_cost = {ud.UP_IVAL: up + down, ud.DOWN_IVAL: up + down,
                 ud.LEFT_IVAL: left + right, ud.RIGHT_IVAL: left + right}
    cheapest_pair = min(up + down, left + right)
    distance = estimate = 0
    for pos, tile in enumerate(cells):
        if tile == ud.EMPTY_CELL_VALUE or pos == tile - 1:
            continue
        y, x = divmod(pos, cols)
        gy, gx = divmod(tile - 1, cols)
        dy, dx = gy - y, gx - x
        distance += abs(dy) + abs(dx)
        estimate += (dy * down if dy >= 0 else -dy * up) + (dx * right if dx >= 0 else -dx * left)

    neighbours = {}
    path = []
    best = None
    visits = 0

    def search(z, previous, steps, bound, remaining):
        """Перебирает ходы от пустой клетки z. bound включает уже уплаченную цену и оценку остатка."""
        nonlocal visits, ceiling, best
        if visits >= FULL_TAIL_NODE_LIMIT or (visits % 256 == 0 and time.monotonic() >= until):
            raise TimeoutError
        visits += 1
        if steps == 0:
            # В цели манхэттенская оценка равна нулю, поэтому bound точно равен стоимости пути.
            ceiling, best = bound, path.copy()
            return
        y, x = divmod(z, cols)
        if z not in neighbours:
            neighbours[z] = [(z - dy * cols - dx, direction)
                             for direction, (dy, dx) in ud.intdir2blank_offset.items()
                             if 0 <= y - dy < rows and 0 <= x - dx < cols]
        branches = []
        for source, direction in neighbours[z]:
            if source == previous:
                continue
            tile = cells[source]
            gy, gx = divmod(tile - 1, cols)
            if direction == ud.UP_IVAL:
                closer = gy <= y
            elif direction == ud.DOWN_IVAL:
                closer = gy >= y
            elif direction == ud.LEFT_IVAL:
                closer = gx <= x
            else:
                closer = gx >= x
            # Шаг к цели переносит цену из оценки в оплату. Шаг от цели добавляет цену обоих направлений.
            next_steps = steps - 1 if closer else steps + 1
            next_bound = bound if closer else bound + pair_cost[direction]
            if next_steps < remaining and next_bound < ceiling:
                branches.append((next_bound, next_steps, direction, source, tile))
        for next_bound, next_steps, direction, source, tile in sorted(branches):
            if next_bound >= ceiling:
                break
            cells[z], cells[source] = tile, ud.EMPTY_CELL_VALUE
            path.append([tile, direction])
            search(source, z, next_steps, next_bound, remaining - 1)
            path.pop()
            cells[source], cells[z] = tile, ud.EMPTY_CELL_VALUE

    try:
        # Сверх манхэттенского расстояния ходы добавляются парами противоположных направлений.
        for depth in range(distance, max_depth + 1, 2):
            if estimate + (depth - distance) // 2 * cheapest_pair >= ceiling:
                break
            search(blank, -1, distance, estimate, depth)
    except TimeoutError:
        # Готовое полное окончание скопировано до прерывания, а доска обхода локальна для этой точки.
        pass
    return best


def improve_full_tail(field, costs, moves, until=None):
    """Заменяет окончание полного ORDER при строгом снижении стоимости в исходных ценах.

    Подготовка и оба поиска делят остаток времени до until. При равенстве или неполном пути возвращает moves.
    """
    now = time.monotonic()
    stop = min(until, now + FULL_TAIL_SECONDS) if until is not None else now + FULL_TAIL_SECONDS
    length = len(moves)
    if not length or now >= stop:
        return moves
    cuts = sorted({max(0, length - rewind) for rewind in FULL_TAIL_REWINDS})
    anchors = []
    board, pos = field, 0
    for cut in [*cuts, length]:
        # Порции ограничивают временную копию длинного ORDER и позволяют проверять срок при подготовке.
        while pos < cut:
            if time.monotonic() >= stop:
                return moves
            end = min(pos + 4096, cut)
            board, _ = ch.apply_order(board, moves[pos:end])
            pos = end
        if cut < length:
            anchors.append((cut, board))
    if ch.count_placed(board) != field.size - 1:
        return moves

    prices = {direction: int(costs[i]) for direction, i in ud.intdir2costidx.items()}
    saving = 0
    replacement = None
    while anchors:
        now = time.monotonic()
        if now >= stop:
            break
        until_cut = now + (stop - now) / len(anchors)
        cut, start = anchors.pop()
        # Обе точки принадлежат исходному пути. Более ранняя должна превзойти уже найденную экономию.
        cost = sum(prices[direction] for _, direction in moves[cut:])
        ceiling = cost - saving
        tail = _cheaper_full_tail(start, costs, ceiling, length - cut, until_cut)
        if tail is not None:
            checked = ch.check_order(start, costs, tail)
            if checked.placed != field.size - 1 or checked.cost >= ceiling:
                raise ValueError('Не подтверждено удешевление полного окончания')
            saving = cost - checked.cost
            replacement = cut, tail
    if replacement is None:
        return moves
    cut, tail = replacement
    return list(moves[:cut]) + tail
