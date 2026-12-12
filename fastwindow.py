"""Перебор окон готового ORDER в машинном коде (numba) и удешевление ими всего пути. Перебор повторяет
endsearch._cheaper_full_tail: те же порядок ветвей, отсечения и путь, но примерно в 50 раз быстрее.
Так же ускорен поиск свободного окончания (endsearch.improve_tail).
Нет numba - import падает с ImportError: solver пропускает этап окон по всему пути, а endsearch ищет на Python"""
import math
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

import defines as ud

LEFT, RIGHT, UP, DOWN = ud.LEFT_IVAL, ud.RIGHT_IVAL, ud.UP_IVAL, ud.DOWN_IVAL
# Своими константами модуль не зависит от endsearch: тот сам вызывает отсюда перебор, импорт был бы круговым
LENGTHS = (32, 48)      # окна по 64 хода за тот же срок в сумме дали меньше
# Изменено ради F по указанию пользователя (было 15 с; 2 минуты - компромисс с этапом без предела). Без предела этап
# сам кончается: до 40 x 40 за 30 с, на 72 x 72 - 100 x 100 за 6-14 мин. На готовых ответах -f за 15 с окна дают
# in80 +342, in100 +380, за 120 с не меньше +452 и +1016, без предела +800 и +2102 (measurements/windows_20261209),
# а прогоны -t 3540 на этих полях кончаются за 600-1100 с до срока. Срок решения (until) обрывает этап, как и раньше
SECONDS = 120.0
STEP = 8                # на столько ходов сдвигается начало окна, если замены не нашлось
# Первые проходы быстро проверяют весь путь. Когда они ничего не дают, предел растёт, и остаток срока уходит
# на более глубокий перебор. Верхний предел не даёт тратить весь срок на короткий путь, где он уже ничего не находит
START_NODES = 400_000
NODES_GROWTH = 4
MAX_NODES = START_NODES * NODES_GROWTH**3
# Внутри окна часы не проверяются, поэтому предел узлов не больше, чем успевает пройти за это время
CALL_SECONDS = 0.5
CALL_NODES = 1000
FIRST_PACE = 10_000_000     # узлов в секунду, пока скорость не измерена: заведомо меньше обычной
PACE_SECONDS = 0.01         # по более короткому счёту скорость не определить
EXHAUSTED = float('inf')    # окно перебрано целиком: больший предел узлов ничего не даст
# Проход окон по длинному пути идёт кусками в нескольких потоках (improve_windows, threads > 1): замена окна не меняет
# расположения на его концах, поэтому куски пути независимы. Куски короткие, по THREAD_CHUNK_MOVES ходов: перебор
# почти весь в конце пути (in100: последняя восьмая часть - 7,6 с из 8,6 с прохода), и поровну его делят только
# мелкие куски; потоки берут их с конца пути. Начала кусков - на общей сетке окон (THREAD_GRID кратно половинам
# LENGTHS), а в каждом втором проходе сдвинуты на полкуска: окна, которые пересекали границу, в нём внутри куска
THREAD_GRID = math.lcm(*(length // 2 for length in LENGTHS))
THREAD_CHUNK_MOVES = 2048 // THREAD_GRID * THREAD_GRID
# Порция узлов поиска окончания, доли секунды: он может идти минутами, а срок проверяется только между порциями
TAIL_CALL_NODES = 10_000_000
# Цена окна и нижняя оценка остатка вместе не больше нескольких сотен самых дорогих ходов
PRICE_LIMIT = int(np.iinfo(np.int64).max) // 1024


# nogil у search, advance и relabel добавлен ради потоков прохода окон (_chunked_sweep): без GIL они перебирают
# одновременно
@njit(cache=True, nogil=True)
def search(cells, rows, cols, blank, up, down, left, right, ceiling, max_depth, node_limit, out):
    """Ищет путь дешевле ceiling не длиннее max_depth, после которого фишка t стоит в клетке t - 1.

    cells - номера клеток цели (пустая клетка меньше нуля), после поиска расположение не определено; blank - пустая
    клетка; цены - хода фишки вверх, вниз, влево, вправо. Направления лучшего пути пишутся в out.
    Возвращает (длину пути или -1, его цену, число посещений, сработал ли node_limit)."""
    vertical, horizontal = up + down, left + right
    cheapest = min(vertical, horizontal)
    distance = 0
    estimate = 0
    for pos in range(rows * cols):
        tile = cells[pos]
        if tile < 0 or pos == tile - 1:
            continue
        dy = (tile - 1) // cols - pos // cols
        dx = (tile - 1) % cols - pos % cols
        distance += abs(dy) + abs(dx)
        estimate += (dy * down if dy >= 0 else -dy * up) + (dx * right if dx >= 0 else -dx * left)
    # Рекурсия заменена явным стеком: уровень хранит состояние и упорядоченные ветви
    size = max_depth + 2
    at, before = np.empty(size, np.int64), np.empty(size, np.int64)
    steps, bounds = np.empty(size, np.int64), np.empty(size, np.int64)
    count, index = np.zeros(size, np.int64), np.zeros(size, np.int64)
    next_bound, next_steps = np.empty((size, 4), np.int64), np.empty((size, 4), np.int64)
    next_dir, next_cell = np.empty((size, 4), np.int64), np.empty((size, 4), np.int64)
    path = np.empty(size, np.int8)
    visits = 0
    best = -1
    for depth in range(distance, max_depth + 1, 2):
        if estimate + (depth - distance) // 2 * cheapest >= ceiling:
            break
        level = 0
        at[0], before[0], steps[0], bounds[0] = blank, -1, distance, estimate
        enter = True
        while True:
            if enter:
                if visits >= node_limit:
                    return best, ceiling, visits, True
                visits += 1
                count[level] = index[level] = 0
                if steps[level] == 0:
                    # В цели оценка равна нулю, поэтому граница точно равна цене пути
                    ceiling, best = bounds[level], level
                    for i in range(level):
                        out[i] = path[i]
                else:
                    z, remaining = at[level], depth - level
                    y, x = z // cols, z % cols
                    for d in (LEFT, RIGHT, UP, DOWN):
                        if d == LEFT:
                            if x + 1 >= cols:
                                continue
                            source = z + 1
                        elif d == RIGHT:
                            if x == 0:
                                continue
                            source = z - 1
                        elif d == UP:
                            if y + 1 >= rows:
                                continue
                            source = z + cols
                        else:
                            if y == 0:
                                continue
                            source = z - cols
                        if source == before[level]:
                            continue
                        goal = cells[source] - 1
                        if d == UP:
                            closer = goal // cols <= y
                        elif d == DOWN:
                            closer = goal // cols >= y
                        elif d == LEFT:
                            closer = goal % cols <= x
                        else:
                            closer = goal % cols >= x
                        # Шаг к цели переносит цену из оценки в оплату, шаг от цели добавляет цену пары ходов
                        s = steps[level] - 1 if closer else steps[level] + 1
                        b = bounds[level] if closer else \
                            bounds[level] + (vertical if d == UP or d == DOWN else horizontal)
                        if s < remaining and b < ceiling:
                            k = count[level]
                            while k > 0 and (b, s, d) < (next_bound[level, k - 1], next_steps[level, k - 1],
                                                         next_dir[level, k - 1]):
                                next_bound[level, k] = next_bound[level, k - 1]
                                next_steps[level, k] = next_steps[level, k - 1]
                                next_dir[level, k] = next_dir[level, k - 1]
                                next_cell[level, k] = next_cell[level, k - 1]
                                k -= 1
                            next_bound[level, k], next_steps[level, k] = b, s
                            next_dir[level, k], next_cell[level, k] = d, source
                            count[level] += 1
            k = index[level]
            if k < count[level] and next_bound[level, k] < ceiling:
                index[level] += 1
                z, source = at[level], next_cell[level, k]
                cells[z], cells[source] = cells[source], cells[z]
                path[level] = next_dir[level, k]
                level += 1
                at[level], before[level] = source, z
                steps[level], bounds[level] = next_steps[level - 1, k], next_bound[level - 1, k]
                enter = True
                continue
            if level == 0:
                break
            level -= 1
            z, source = at[level], at[level + 1]
            cells[z], cells[source] = cells[source], cells[z]
            enter = False
    return best, ceiling, visits, False


@njit(cache=True, nogil=True)
def advance(cells, blank, dirs, cols, tiles):
    """Выполняет в cells ходы фишек dirs, в непустой массив tiles пишет номера фишек. Возвращает пустую клетку."""
    for k in range(len(dirs)):
        d = dirs[k]
        source = blank + 1 if d == LEFT else blank - 1 if d == RIGHT else blank + cols if d == UP else blank - cols
        if len(tiles):
            tiles[k] = cells[source]
        cells[blank], cells[source] = cells[source], cells[blank]
        blank = source
    return blank


@njit(cache=True, nogil=True)
def relabel(cells, target, inverse, labels):
    """Пишет в labels расположение cells, где номер фишки - номер её клетки в target плюс один
    (как endsearch._cheaper_window). inverse - рабочий массив по номерам фишек."""
    for pos in range(len(target)):
        if target[pos] >= 0:
            inverse[target[pos]] = pos + 1
    for pos in range(len(cells)):
        labels[pos] = -1 if cells[pos] < 0 else inverse[cells[pos]]


@njit(cache=True)
def search_tail(cells, near, fees, max_gain, at, before, scores, branch, path, out, state, node_limit):
    """Перебирает продолжения endsearch.improve_tail в его порядке, не больше node_limit узлов за вызов.

    cells - расположение (пустая клетка меньше нуля), near - по четыре соседа каждой клетки (-1 - нет) в порядке
    ветвей, fees - цены хода в том же порядке, max_gain - наибольшая прибавка F за ход. Остальные массивы хранят
    перебор между вызовами: at, before, scores, branch - пустую клетку, предыдущую, F и следующую ветвь уровня
    (-1 - узел ещё не посещён), path - ветви до уровня, out - ветви лучшего хвоста, state - уровень, лучшую F
    и длину лучшего хвоста. F отсчитывается от начала хвоста.
    Возвращает, закончен ли перебор. До конца перебора cells и остальные массивы менять нельзя."""
    level, best, size = state[0], state[1], state[2]
    depth = len(path)
    visits = 0
    while level >= 0:
        z = at[level]
        if branch[level] < 0:
            if visits >= node_limit:
                break
            visits += 1
            if scores[level] > best:
                best, size = scores[level], level
                for i in range(level):
                    out[i] = path[i]
            left = depth - level
            # Один сдвиг ставит на место самое большее одну фишку
            branch[level] = 4 if not left or scores[level] + left * max_gain <= best else 0
        k = branch[level]
        while k < 4 and (near[z, k] < 0 or near[z, k] == before[level]):
            k += 1
        if k < 4:
            source = near[z, k]
            tile = cells[source]
            cells[z], cells[source] = tile, cells[z]
            branch[level], path[level] = k + 1, k
            placed = int(tile == z + 1) - int(tile == source + 1)
            level += 1
            at[level], before[level], branch[level] = source, z, -1
            scores[level] = scores[level - 1] + ud.TILE_REWARD * placed - fees[k]
        else:
            level -= 1
            if level >= 0:
                z, source = at[level], at[level + 1]
                cells[z], cells[source] = cells[source], cells[z]
    state[0], state[1], state[2] = level, best, size
    return level < 0


def fits(costs):
    """Помещаются ли цены costs (U, D, L, R) и их суммы в переборе в int64."""
    return max(map(int, costs)) <= PRICE_LIMIT


def cheaper_path(field, costs, ceiling, max_depth, until, node_limit):
    """Ищет полную сборку field дешевле ceiling не длиннее max_depth - как endsearch._cheaper_full_tail, с тем же
    ответом при том же node_limit. Часы внутри перебора не проверяются, поэтому у срока until предел узлов меньше.

    Цены costs должны подходить по fits. Возвращает список ходов [фишка, направление] или None."""
    left = until - time.monotonic()
    if left <= 0:
        return None
    rows, cols = field.shape
    cells = field.ravel().astype(np.int64)
    blank = int(np.flatnonzero(cells == ud.EMPTY_CELL_VALUE)[0])
    out = np.empty(max_depth + 1, np.int8)
    size = search(cells.copy(), rows, cols, blank, *map(int, costs), int(ceiling), max_depth,
                  _Pace().limit(node_limit, left), out)[0]
    if size < 0:
        return None
    dirs, tiles = out[:size], np.empty(size, np.int64)
    advance(cells, blank, dirs, cols, tiles)
    return np.column_stack((tiles, dirs)).tolist()


def better_tail(cells, shape, gain, costs, depth, until):
    """Ищет от расположения cells (список номеров) поля размера shape до depth ходов, которые повышают F больше
    чем на gain, - как перебор из одной точки endsearch.improve_tail, с тем же ответом. После срока until
    (time.monotonic(); None - без срока) возвращает лучшее найденное.

    Цены costs должны подходить по fits. Возвращает (прирост F, список ходов [фишка, направление]) или None."""
    rows, cols = shape
    cells = np.array(cells, dtype=np.int64)
    blank = int(np.flatnonzero(cells == ud.EMPTY_CELL_VALUE)[0])
    # Порядок направлений как у improve_tail: при равной F остаётся первый найденный хвост
    fees = np.array([int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2blank_offset], dtype=np.int64)
    near = np.full((cells.size, len(fees)), -1, np.int64)
    ys, xs = np.divmod(np.arange(cells.size), cols)
    for k, (dy, dx) in enumerate(ud.intdir2blank_offset.values()):
        y, x = ys - dy, xs - dx
        inside = (0 <= y) & (y < rows) & (0 <= x) & (x < cols)
        near[inside, k] = (y * cols + x)[inside]
    at, before, scores, branch = np.zeros((4, depth + 1), np.int64)
    at[0], before[0], branch[0] = blank, -1, -1
    path, out = np.empty((2, depth), np.int8)
    state = np.array([0, gain, -1], dtype=np.int64)
    work = cells.copy()
    max_gain = max(0, ud.TILE_REWARD - int(fees.min()))
    while not search_tail(work, near, fees, max_gain, at, before, scores, branch, path, out, state, TAIL_CALL_NODES):
        if until is not None and time.monotonic() >= until:
            break
    _, best, size = map(int, state)
    if size < 0:
        return None
    dirs, tiles = np.array(list(ud.intdir2blank_offset), np.int8)[out[:size]], np.empty(size, np.int64)
    advance(cells, blank, dirs, cols, tiles)
    return best, np.column_stack((tiles, dirs)).tolist()


def warm():
    """Компилирует функции модуля или загружает их из кэша до начала отсчёта срока этапа."""
    cells = np.array([1, 2, ud.EMPTY_CELL_VALUE, 3], dtype=np.int64)
    target, labels = cells.copy(), np.empty(4, np.int64)
    dirs = np.array([LEFT], dtype=np.int8)
    advance(target, 2, dirs, 2, np.empty(0, np.int64))
    relabel(cells, target, np.empty(5, np.int64), labels)
    search(labels, 2, 2, 2, 1, 1, 1, 1, 2, 1, CALL_NODES, np.empty(1, np.int8))
    better_tail(cells, (2, 2), 0, (1, 1, 1, 1), 1, None)


class _Pace:
    """Измеренная скорость перебора: по ней предел узлов одного окна укладывается в срок."""

    def __init__(self):
        self.visits = 0
        self.seconds = 0.0

    def limit(self, nodes, left):
        """Предел узлов окна, если нужно nodes, а до срока осталось left секунд."""
        pace = self.visits / self.seconds if self.seconds >= PACE_SECONDS else FIRST_PACE
        return min(nodes, max(CALL_NODES, int(pace * min(CALL_SECONDS, left))))

    def add(self, visits, seconds):
        """Учитывает перебор visits узлов за seconds секунд."""
        self.visits += visits
        self.seconds += seconds


def _price(dirs, prices):
    """Цена ходов dirs в целых числах любой величины. prices - цены по номеру направления."""
    return sum(price * int(n) for price, n in zip(prices, np.bincount(dirs, minlength=len(prices))))


def _replay(cells, blank, dirs, cols):
    """Выполняет dirs от расположения cells (не меняется). Возвращает (конечное расположение, список ходов)."""
    final, tiles = cells.copy(), np.empty(len(dirs), np.int64)
    advance(final, blank, dirs, cols, tiles)
    return final, np.column_stack((tiles, dirs)).tolist()


def _sweep(cells, blank, dirs, cols, prices, nodes, stop, pace, tried):
    """Один проход окон LENGTHS по dirs от расположения cells (меняется) до срока stop по time.monotonic().

    Найденная замена применяется сразу и поиск повторяется с того же места: оба конца окна остаются прежними.
    В tried для окна без замены пишется пройденный предел узлов. Ключ - пустая клетка в начале и направления:
    остальные фишки на перебор не влияют, поэтому повторять его стоит только с заметно большим пределом.
    Возвращает (направления, экономию, осталось ли окно, перебранное не целиком)."""
    rows = len(cells) // cols
    up, down, left, right = (prices[d] for d in (UP, DOWN, LEFT, RIGHT))
    inverse, labels = np.empty(len(cells) + 1, np.int64), np.empty(len(cells), np.int64)
    out, no_tiles = np.empty(max(LENGTHS), np.int8), np.empty(0, np.int64)
    start = saved = 0
    limited = False
    while start < len(dirs):
        found = False
        for length in LENGTHS:
            if start % (length // 2) >= STEP:
                continue
            now = time.monotonic()
            if now >= stop:
                return dirs, saved, True
            window = dirs[start:start + length]
            limit = pace.limit(nodes, stop - now)
            key = blank, window.tobytes()
            before = tried.get(key, 0)
            if 2 * before > limit:
                limited = limited or before < EXHAUSTED
                continue
            cost = _price(window, prices)
            target = cells.copy()
            advance(target, blank, window, cols, no_tiles)
            relabel(cells, target, inverse, labels)
            begun = time.perf_counter()
            size, price, visits, cut = search(labels, rows, cols, blank, up, down, left, right, cost, len(window),
                                              limit, out)
            pace.add(visits, time.perf_counter() - begun)
            limited = limited or cut
            if size >= 0:
                dirs = np.concatenate((dirs[:start], out[:size], dirs[start + len(window):]))
                saved += cost - int(price)
                found = True
                break
            tried[key] = limit if cut else EXHAUSTED
        if not found:
            blank = advance(cells, blank, dirs[start:start + STEP], cols, no_tiles)
            start += STEP
    return dirs, saved, limited


def _bounds(size, threads, shifted):
    """Границы кусков пути из size ходов для прохода окон в threads потоках: по THREAD_CHUNK_MOVES ходов, начала -
    на сетке THREAD_GRID. shifted - границы сдвинуты на полкуска (первый кусок вдвое короче). Выход - список
    [0, ..., size]; [0, size] - один поток или путь короче двух кусков, проход идёт одним куском"""
    if threads < 2 or size < 2 * THREAD_CHUNK_MOVES:
        return [0, size]
    length = THREAD_CHUNK_MOVES
    cut = max(THREAD_GRID, length // 2 // THREAD_GRID * THREAD_GRID) if shifted else length
    bounds = [0]
    while cut < size:
        bounds.append(cut)
        cut += length
    if len(bounds) > 2 and size - bounds[-1] < length // 2:
        bounds.pop()    # короткий остаток - в предыдущий кусок
    return bounds + [size]


def _chunk_sweep(paces, cells, blank, dirs, cols, prices, nodes, stop, tried):
    """_sweep куска пути в потоке со скоростью этого потока: paces - по номеру потока (дополняется)"""
    pace = paces.setdefault(threading.get_ident(), _Pace())
    return _sweep(cells, blank, dirs, cols, prices, nodes, stop, pace, tried)


def _chunked_sweep(cells, blank, dirs, cols, prices, nodes, stop, paces, tried, pool, threads, shifted):
    """Проход окон, как _sweep, по кускам пути (_bounds, shifted - сдвинутые границы) одновременно в threads
    потоках pool, начиная с конца пути. Кусок идёт от расположения на его начале, окна не выходят за его концы.
    cells (меняется) - расположение в начале пути, blank - его пустая клетка; paces - скорости по потокам (словарь),
    tried - общий для всех кусков. Возвращает (направления, экономию, осталось ли окно, перебранное не целиком)"""
    bounds = _bounds(len(dirs), threads, shifted)
    starts, no_tiles = [], np.empty(0, np.int64)
    for k in range(len(bounds) - 1):
        starts.append((cells.copy(), blank))
        blank = advance(cells, blank, dirs[bounds[k]:bounds[k + 1]], cols, no_tiles)
    jobs = [None] * len(starts)
    for k in reversed(range(len(starts))):
        jobs[k] = pool.submit(_chunk_sweep, paces, *starts[k], dirs[bounds[k]:bounds[k + 1]], cols, prices, nodes,
                              stop, tried)
    results = [job.result() for job in jobs]
    return (np.concatenate([r[0] for r in results]), sum(r[1] for r in results),
            any(r[2] for r in results))


def improve_windows(field, costs, moves, until=None, reorder=None, threads=1):
    """Удешевляет окна по всему ORDER moves поля field в ценах costs (U, D, L, R), не меняя конечного поля. Поэтому
    путь может быть и частичным: число фишек на местах то же, а F растёт на всю экономию.

    reorder(field, costs, moves, срок) - другое удешевление всего пути допустимыми ходами, которое сохраняет
    конечное поле (или None): advance не проверяет границы поля.
    Оно чередуется с проходами окон: каждое открывает замены для другого, пока оба не перестанут их находить.
    Этап занимает до SECONDS секунд и кончается не позже until (time.monotonic(); None - без внешнего срока).
    threads - сколько потоков перебирают окна одновременно (длинный путь - кусками, _chunked_sweep).
    Если замен нет, срок вышел или цены не помещаются в int64, возвращает исходный moves."""
    begun = time.monotonic()
    stop = begun + SECONDS if until is None else min(until, begun + SECONDS)
    prices = [0] * (max(ud.intdir2costidx) + 1)
    for direction, index in ud.intdir2costidx.items():
        prices[direction] = int(costs[index])
    if begun >= stop or len(moves) < 3 or min(field.shape) < 2 or not fits(costs) or not any(prices):
        return moves
    cols = field.shape[1]
    first = field.ravel().astype(np.int64)
    blank = int(np.flatnonzero(first == ud.EMPTY_CELL_VALUE)[0])
    dirs = np.asarray(moves).reshape(-1, 2)[:, 1].astype(np.int8)
    goal = first.copy()
    advance(goal, blank, dirs, cols, np.empty(0, np.int64))
    cost = _price(dirs, prices)
    # Восстановление списка ходов занимает не больше времени, чем его разбор: у длинного ORDER это секунды
    rebuild = 2 * (time.monotonic() - begun)
    stop -= rebuild

    pace, tried, total, nodes = _Pace(), {}, 0, START_NODES
    # Добавлено ради скорости этапа: проход кусками в потоках. Без замен проход повторяется со сдвинутыми границами
    # (quiet - сколько проходов подряд ничего не дали), и только потом предел узлов растёт
    paces, passes, quiet = {}, 0, 0
    pool = ThreadPoolExecutor(threads) if threads > 1 else None
    try:
        while time.monotonic() < stop:
            chunked = pool is not None and len(_bounds(len(dirs), threads, False)) > 2
            if chunked:
                dirs, saved, limited = _chunked_sweep(first.copy(), blank, dirs, cols, prices, nodes, stop, paces,
                                                      tried, pool, threads, passes % 2 == 1)
            else:
                dirs, saved, limited = _sweep(first.copy(), blank, dirs, cols, prices, nodes, stop, pace, tried)
            passes += 1
            if reorder is not None and time.monotonic() + rebuild < stop:
                order = _replay(first, blank, dirs, cols)[1]
                changed = reorder(field, costs, order, stop)
                if changed is not order:
                    before = _price(dirs, prices)
                    dirs = np.asarray(changed).reshape(-1, 2)[:, 1].astype(np.int8)
                    saved += before - _price(dirs, prices)
            total += saved
            quiet = 0 if saved else quiet + 1
            if not saved and (not chunked or quiet >= 2):
                # Окна с тем же пределом уже проверены. Глубже искать есть смысл, только если что-то осталось
                if not limited or nodes >= MAX_NODES:
                    break
                nodes, quiet = min(nodes * NODES_GROWTH, MAX_NODES), 0
    except BaseException:
        if pool is not None:
            # Ctrl+C или ошибка: куски, которые ещё не начались, отменяются, начатые кончаются сами (до своего конца
            # или срока stop)
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    if pool is not None:
        pool.shutdown()
    if not total:
        return moves

    final, result = _replay(first, blank, dirs, cols)
    if not np.array_equal(final, goal) or _price(dirs, prices) != cost - total:
        # Этап последний: ошибка в замене не должна стоить уже готового проверенного ответа
        warnings.warn('Удешевление окон не подтвердилось, оставлен прежний ORDER', RuntimeWarning, stacklevel=2)
        return moves
    return result
