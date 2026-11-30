"""Улучшение окончания и внутренних участков готового ORDER одиночными ходами."""

from array import array
from bisect import bisect_right
import time

import numpy as np

import axispath
import checker as ch
import defines as ud

try:
    import fastwindow
except ImportError:     # нет numba - перебор идёт на Python
    fastwindow = None


TAIL_DEPTH = 12
TAIL_DEPTHS = (TAIL_DEPTH, 16, 22)
TAIL_REWINDS = (0, 4, 8, 16)

FINAL_REBUILD_SECONDS = 15.0     # отдельный предел каждой итоговой пересборки в остатке штатного времени
FULL_TAIL_REWINDS = (32, 48)
FULL_TAIL_SECONDS = FINAL_REBUILD_SECONDS
FULL_TAIL_NODE_LIMIT = 400_000

INNER_WINDOW_LENGTHS = (32, 48)
INNER_WINDOW_SECONDS = FINAL_REBUILD_SECONDS
INNER_WINDOW_NODE_LIMIT = 1_600_000
INNER_WINDOW_BAND = 512
INNER_WINDOW_BLOCKS = 8
INNER_WINDOW_SAMPLES = 64

# Максимальная суммарная длина двух соседних обходов пустой клетки.
LOOP_WINDOW = 128


def _loop_permutation(vertices):
    """Какая исходная метка оказалась на каждой затронутой клетке."""
    labels = {}
    for src, dst in zip(vertices, vertices[1:]):
        labels[src], labels[dst] = labels.get(dst, dst), labels.get(src, src)
    return labels


def _push_vertex(path, vertex, return_cost):
    if len(path) >= 2 and path[-2] == vertex:
        return return_cost[abs(path.pop() - vertex)]
    path.append(vertex)
    return 0


def improve_closed_loops(field, costs, moves, until=None):
    """Меняет местами соседние замкнутые обходы с одинаковым действием AB и BA.

    Удаление обратных пар на стыках сохраняет поле. Номера фишек для нового
    порядка восстанавливаются по исходной расстановке.
    """
    now = time.monotonic()
    stop = now + FINAL_REBUILD_SECONDS
    if until is not None:
        stop = min(until, stop)
    if now >= stop or len(moves) < 2 or min(field.shape) < 2 or not any(costs):
        return moves
    cols = field.shape[1]
    steps = {d: -dy * cols - dx for d, (dy, dx) in ud.intdir2blank_offset.items()}
    dirs = {step: d for d, step in steps.items()}
    price = {step: int(costs[ud.intdir2costidx[d]]) for step, d in dirs.items()}
    return_cost = {k: price[k] + price[-k] for k in (1, cols)}
    cells = field.ravel().tolist()
    blank = cells.index(ud.EMPTY_CELL_VALUE)
    path = array('i', [blank])
    saved = 0
    for i, (_, direction) in enumerate(moves):
        if i % 1024 == 0 and time.monotonic() >= stop:
            return moves
        saved += _push_vertex(path, path[-1] + steps[direction], return_cost)

    previous = {}
    result = array('i')
    cursor = 0
    for end, vertex in enumerate(path):
        if end % 256 == 0 and time.monotonic() >= stop:
            return moves
        start, mid = previous.get(vertex, (-1, -1))
        previous[vertex] = mid, end
        if start < 0 or end - start > LOOP_WINDOW:
            continue
        lo, hi = max(0, start - 1), min(len(path) - 1, end + 1)
        if lo < cursor - 1:
            continue
        # До перестановки обратных пар нет. После неё они возможны только на трёх стыках.
        if not ((start and path[start - 1] == path[mid + 1])
                or path[end - 1] == path[start + 1]
                or (hi > end and path[mid - 1] == path[hi])):
            continue
        swapped = path[mid:end + 1] + path[start + 1:mid + 1]
        if _loop_permutation(path[start:end + 1]) != _loop_permutation(swapped):
            continue
        local = array('i')
        saving = 0
        for v in path[lo:start] + swapped + path[end + 1:hi + 1]:
            saving += _push_vertex(local, v, return_cost)
        if saving > 0:
            result.extend(path[cursor:lo])
            result.extend(local[1:] if lo < cursor else local)
            cursor = hi + 1
            saved += saving

    if saved <= 0:
        return moves
    if cursor:
        result.extend(path[cursor:])
        path = array('i')
        for i, v in enumerate(result):
            if i % 1024 == 0 and time.monotonic() >= stop:
                return moves
            _push_vertex(path, v, return_cost)
    order = []
    for i in range(1, len(path)):
        if i % 1024 == 0 and time.monotonic() >= stop:
            return moves
        dst = path[i]
        order.append([cells[dst], dirs[dst - blank]])
        cells[blank], cells[dst] = cells[dst], ud.EMPTY_CELL_VALUE
        blank = dst
    return order


def improve_tail(field, costs, moves, until=None, depth=TAIL_DEPTH):
    """Возвращает лучший ORDER после замены конца moves на поле field при ценах costs.
    Проверяет до depth ходов с каждого старта. Можно остановиться после любого хода.
    until задаёт предел по time.monotonic(). При равенстве сохраняется moves.
    С numba перебор идёт в машинном коде (fastwindow.better_tail) и находит тот же путь: на Python глубина 22
    у частичного ответа 10 x 10 занимала почти всё время решения, 14 минут вместо 14 секунд. Python остаётся
    для цен больше fastwindow.PRICE_LIMIT и работы без numba.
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

    fast = fastwindow is not None and fastwindow.fits(costs)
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
        if fast:
            found = fastwindow.better_tail(cells, field.shape, best - value, costs, depth, until)
            if found is not None:
                best, best_end = value + found[0], (cut, found[1])
            continue
        try:
            search(blank, -1, value, depth)
        except TimeoutError:
            # Улучшивший хвост уже скопирован. Оставшиеся ветви и точки старта после срока не нужны.
            break
    if best_end is None:
        return moves
    cut, tail = best_end
    return list(moves[:cut]) + tail


def _cheaper_full_tail(field, costs, ceiling, max_depth, until, *, node_limit=None):
    """Ищет полную сборку дешевле ceiling не длиннее max_depth до срока until.

    Цель каждой плитки равна её номеру минус один. Свободной остаётся клетка пропущенного номера.
    Возвращает лучший найденный список ходов или None. Лимит посещений node_limit общий для всех глубин этой точки.
    По умолчанию используется бюджет поиска окончания; внутреннее окно передаёт собственный предел.
    С numba перебор идёт в машинном коде (fastwindow.cheaper_path): на нём обе доводки тратили почти всё время,
    а путь получается тот же. Python остаётся для цен больше fastwindow.PRICE_LIMIT и работы без numba.
    """
    if node_limit is None:
        node_limit = FULL_TAIL_NODE_LIMIT
    if fastwindow is not None and fastwindow.fits(costs):
        return fastwindow.cheaper_path(field, costs, ceiling, max_depth, until, node_limit)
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
        if visits >= node_limit or (visits % 256 == 0 and time.monotonic() >= until):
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


def _window_saving_bound(window, vertical_cost, horizontal_cost):
    """Возвращает верхнюю границу экономии на окне по суммам цен встречных направлений."""
    counts = {}
    if isinstance(window, np.ndarray):
        window = window.tolist()
    for tile, direction in window:
        if tile not in counts:
            counts[tile] = [0] * (len(ud.DIRS_ORDER_KWS) + 1)
        counts[tile][direction] += 1
    # Разность цены пути и взвешенного манхэттенского расстояния дают встречные ходы одной плитки.
    return sum(min(n[ud.UP_IVAL], n[ud.DOWN_IVAL]) * vertical_cost
               + min(n[ud.LEFT_IVAL], n[ud.RIGHT_IVAL]) * horizontal_cost for n in counts.values())


def _inner_windows(moves, costs, until, shifted_offset=None):
    """Выбирает окна до обработанного окончания. Для хвоста со смещением shifted_offset берёт сдвинутую сетку."""
    end = len(moves) - max(FULL_TAIL_REWINDS)
    up, down, left, right = map(int, costs)
    vertical_cost, horizontal_cost = up + down, left + right
    if end < min(INNER_WINDOW_LENGTHS) or not (vertical_cost or horizontal_cost):
        return []

    def bound(start, length):
        """Оценивает окно исходного пути без восстановления промежуточных полей."""
        return _window_saving_bound(moves[start:start + length], vertical_cost, horizontal_cost)

    selected = set()
    blocks = min(INNER_WINDOW_BLOCKS, max(1, end // max(INNER_WINDOW_LENGTHS)))
    # Разреженный отбор по всему ORDER уже пройден к моменту повторного поиска на сдвинутой сетке.
    for block in range(blocks if shifted_offset is None else 0):
        if time.monotonic() >= until:
            return []
        first, stop = end * block // blocks, end * (block + 1) // blocks
        best = (0, 0, 0)
        for length in INNER_WINDOW_LENGTHS:
            count = stop - first - length + 1
            samples = min(count, INNER_WINDOW_SAMPLES)
            for k in range(samples):
                start = first + k * (count - 1) // max(1, samples - 1)
                best = max(best, (bound(start, length), -length, -start))
        if best[0]:
            selected.add((-best[2], -best[1]))

    # Перед уже проверенным окончанием выигрыши встречаются чаще, поэтому здесь проверяем две сетки.
    first = max(0, end - INNER_WINDOW_BAND)
    for length in INNER_WINDOW_LENGTHS:
        if time.monotonic() >= until:
            return []
        if end - first >= length:
            # При доводке хвоста начало сетки отсчитывается от начала всего пути.
            phase = 0 if shifted_offset is None else length // 2 - shifted_offset
            aligned = first + (phase - first) % length
            starts = set(range(aligned, end - length + 1, length)) | {end - length}
            for start in starts:
                if (start, length) not in selected and bound(start, length):
                    selected.add((start, length))
    return sorted(selected)


def _cheaper_window(start, target, costs, ceiling, depth, until):
    """Ищет путь из start в target дешевле ceiling за depth ходов или меньше. Возвращает ходы или None."""
    # Нумерация по клетке цели позволяет применить поиск полного окончания при любом положении пустой клетки.
    tiles = target.ravel()
    labels = np.empty(tiles.size + 1, dtype=np.intp)
    labels[tiles] = np.arange(1, tiles.size + 1)
    labels[ud.EMPTY_CELL_VALUE] = ud.EMPTY_CELL_VALUE
    path = _cheaper_full_tail(labels[start], costs, ceiling, depth, until, node_limit=INNER_WINDOW_NODE_LIMIT)
    if path is None:
        return None
    return [[int(tiles[label - 1]), direction] for label, direction in path]


def _best_disjoint_windows(proposals):
    """Для замен (начало, конец, экономия, ходы) возвращает совместимый набор с наибольшей экономией."""
    options = sorted(proposals, key=lambda p: (p[1], p[0]))
    ends = [end for _, end, _, _ in options]
    totals = [0]
    previous = []
    for i, (start, _, saving, _) in enumerate(options):
        # Соседние участки могут соприкасаться, поэтому допустим конец, равный началу нового окна.
        compatible = bisect_right(ends, start, 0, i)
        take = totals[compatible] + saving
        previous.append(compatible if take > totals[-1] else None)
        totals.append(max(totals[-1], take))

    chosen = []
    i = len(options)
    while i:
        i -= 1
        if previous[i] is not None:
            chosen.append(options[i])
            i = previous[i]
    return chosen[::-1]


def _window_boards(field, costs, moves, stop, shifted_offset=None):
    """Восстанавливает начала, цели и цены выбранных окон moves. При истечении срока stop возвращает пустой список."""
    windows = []
    board, pos = field, 0
    for start, length in _inner_windows(moves, costs, stop, shifted_offset):
        if time.monotonic() >= stop:
            return []
        # Все старты упорядочены. Даже на длинном пути нужный префикс воспроизводится только один раз.
        while pos < start:
            chunk_end = min(start, pos + 8192)
            board, _ = ch.apply_order(board, moves[pos:chunk_end])
            pos = chunk_end
            if time.monotonic() >= stop:
                return []
        end = start + length
        target, counts = ch.apply_order(board, moves[start:end])
        windows.append((start, end, board, target, ch.move_cost(costs, counts)))

    return windows


def apply_windows(moves, proposals):
    """Собирает ORDER с самым выгодным набором совместимых замен. Без замен возвращает исходный объект."""
    if not proposals:
        return moves
    result = []
    pos = 0
    for start, end, _, path in _best_disjoint_windows(proposals):
        result.extend(moves[pos:start])
        result.extend(path)
        pos = end
    result.extend(moves[pos:])
    return result


def _axis_replacements(windows, moves, costs, stop):
    """Ищет замены до срока stop по убыванию запаса стоимости. Каждый поиск ограничен прямоугольником окна."""
    up, down, left, right = map(int, costs)
    def priority(window):
        """Ставит вперёд окна с большим запасом экономии, при равенстве — более дорогие и ранние."""
        start, end, _, _, cost = window
        return -_window_saving_bound(moves[start:end], up + down, left + right), -cost, start

    proposals = []
    for start, end, board, target, cost in sorted(windows, key=priority):
        now = time.monotonic()
        if now >= stop:
            break
        y, x = divmod(int(board.argmin()), board.shape[1])
        top = bottom = y
        left_col = right_col = x
        for _, direction in moves[start:end]:
            dy, dx = ud.intdir2blank_offset[direction]
            y, x = y - dy, x - dx
            top, bottom = min(top, y), max(bottom, y)
            left_col, right_col = min(left_col, x), max(right_col, x)
        region = np.s_[top:bottom + 1, left_col:right_col + 1]
        until = min(stop, now + axispath.WINDOW_SECONDS)
        found = axispath.cheaper_path(board[region], target[region], costs, cost, until)
        if found is not None:
            path, saving = found
            proposals.append((start, end, saving, path))
    return proposals


def improve_inner_windows(field, costs, moves, until=None, *, shifted_offset=None):
    """Удешевляет внутренние участки ORDER, сохраняя поле на стыках. При равенстве возвращает moves.

    Отбор, обычный и осевой поиски делят до INNER_WINDOW_SECONDS времени, оставшегося до until.
    Осевой проход включается при положительной цене дорогой оси и отношении сумм цен осей от двух.
    Если указан shifted_offset, moves начинается с этого хода ORDER и проверяется только поздняя сдвинутая сетка.
    """
    now = time.monotonic()
    stop = now + INNER_WINDOW_SECONDS if until is None else min(until, now + INNER_WINDOW_SECONDS)
    if now >= stop:
        return moves
    windows = _window_boards(field, costs, moves, stop, shifted_offset)
    proposals = []
    for i, (start, end, board, target, cost) in enumerate(windows):
        now = time.monotonic()
        if now >= stop:
            break
        window_until = now + (stop - now) / (len(windows) - i)
        path = _cheaper_window(board, target, costs, cost, end - start, window_until)
        if path is not None:
            checked, counts = ch.apply_order(board, path)
            saving = cost - ch.move_cost(costs, counts)
            if saving <= 0 or not np.array_equal(checked, target):
                raise ValueError('Не подтверждено удешевление внутреннего участка с сохранением поля')
            proposals.append((start, end, saving, path))
    result = apply_windows(moves, proposals)
    up, down, left, right = map(int, costs)
    cheap, expensive = sorted((up + down, left + right))
    axis_stop = stop - axispath.JOIN_RESERVE
    if (not windows or shifted_offset is not None or not expensive or expensive < 2 * cheap
            or time.monotonic() >= axis_stop):
        return result
    # Замены меняют индексы окон. При прежнем пути можно повторно использовать уже восстановленные расстановки.
    if result is not moves:
        windows.clear()
        windows = _window_boards(field, costs, result, axis_stop)
    return apply_windows(result, _axis_replacements(windows, result, costs, axis_stop))
