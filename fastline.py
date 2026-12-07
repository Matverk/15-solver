"""План перемещения фишки при сборке по линиям (solver.Board._plan_tile) в машинном коде (numba).

Повторяет Python-версию Board шаг в шаг:
- подвод свободной клетки к сторонам фишки (_blank_paths);
- совместный A* по состояниям (клетка фишки, сторона свободной клетки): сначала в прямоугольнике вокруг старта
  и цели, потом по всему полю (_joint_astar, _joint_astar_box);
- переходы свободной клетки по кольцу вокруг фишки (_ring_state, _ring_relocations) и обходы пошире, если кольцо
  перекрыто закреплёнными клетками (_detours, _window_paths).

Соседи и переходы просматриваются в том же порядке, ключи куч те же: (f, -g, номер) и (d, номер). Все ключи
одной кучи различны: номер кладётся повторно только с меньшим g. Поэтому порядок извлечения не зависит от устройства
кучи, и план совпадает с планом Python-версии ход в ход.

Числа - int64. solver.Board включает эту версию, только если все суммы и произведения заведомо помещаются
в int64 (Board._line_limit)."""

import numpy as np
from numba import njit

# стороны фишки, как SIDE_OFFSETS в solver: вверх, вправо, вниз, влево
_SIDE_DR = np.array([-1, 0, 1, 0], np.int64)
_SIDE_DC = np.array([0, 1, 0, -1], np.int64)
# клетки кольца вокруг фишки, как RING_OFFSETS в solver; сторона s - клетка кольца 2 * s
_RING_DR = np.array([-1, -1, 0, 1, 1, 1, 0, -1], np.int64)
_RING_DC = np.array([0, 1, 1, 1, 0, -1, -1, -1], np.int64)
_HEAP_START = 64        # начальная ёмкость кучи (строк), дальше удваивается
_PATH_MAX = 128         # клеток в обходе пошире: окно радиуса 5 - 121 клетка
_DETOUR = 2             # переход-обход: код действия _DETOUR + сторона (действия кольца - 0 и 1, шаг фишки - -1)

_work = None            # рабочие массивы поисков (workspace)


def workspace(size):
    """Рабочие массивы поисков plan_tile для поля из size клеток.

    Массивы общие у всех досок процесса: поиски идут по одному (в solver нет потоков, которые собирают линии),
    а массивы большего поля подходят и меньшему, потому что номера клеток и состояний те же.

    Вход: size - клеток поля.
    Выход: (seen, g, par) подвода, (wseen, wdist, wpar) обходов, (jseen, jg, jpar, jact) совместного поиска
    и метки поколений stamps: [подвод, обходы, совместный поиск]."""
    global _work
    if _work is None or _work[0].shape[0] < size:
        cells, states = size, 4 * size
        _work = (np.zeros(cells, np.int64), np.empty(cells, np.int64), np.empty(cells, np.int64),
                 np.zeros(cells, np.int64), np.empty(cells, np.int64), np.empty(cells, np.int64),
                 np.zeros(states, np.int64), np.empty(states, np.int64), np.empty(states, np.int64),
                 np.empty(states, np.int64), np.zeros(3, np.int64))
    return _work


@njit(cache=True)
def _neighbor(i, kind, rows, cols):
    """Соседняя клетка i по виду шага kind (вниз, вверх, вправо, влево - порядок Board.nbrs); -1 - за краем."""
    r = i // cols
    c = i - r * cols
    if kind == 0:
        return i + cols if r + 1 < rows else -1
    if kind == 1:
        return i - cols if r > 0 else -1
    if kind == 2:
        return i + 1 if c + 1 < cols else -1
    return i - 1 if c > 0 else -1


@njit(cache=True)
def _less(f1, g1, s1, f2, g2, s2):
    """Ключ (f1, g1, s1) меньше (f2, g2, s2) - сравнение кортежей Python."""
    if f1 != f2:
        return f1 < f2
    if g1 != g2:
        return g1 < g2
    return s1 < s2


@njit(cache=True)
def _push(heap, n, f, g, s):
    """Кладёт ключ (f, g, s) в кучу heap (строка - ключ) из n записей.

    Возвращает кучу: ту же или вдвое больше, если в ней не было места."""
    if n == heap.shape[0]:
        bigger = np.empty((2 * n, 3), np.int64)
        bigger[:n] = heap
        heap = bigger
    i = n
    while i > 0:
        p = (i - 1) >> 1
        if not _less(f, g, s, heap[p, 0], heap[p, 1], heap[p, 2]):
            break
        heap[i, 0], heap[i, 1], heap[i, 2] = heap[p, 0], heap[p, 1], heap[p, 2]
        i = p
    heap[i, 0], heap[i, 1], heap[i, 2] = f, g, s
    return heap


@njit(cache=True)
def _pop(heap, n):
    """Убирает наименьший ключ из кучи heap из n записей. Возвращает (f, g, s, записей теперь)."""
    f, g, s = heap[0, 0], heap[0, 1], heap[0, 2]
    n -= 1
    if n > 0:
        lf, lg, ls = heap[n, 0], heap[n, 1], heap[n, 2]
        i = 0
        while True:
            c = 2 * i + 1
            if c >= n:
                break
            if c + 1 < n and _less(heap[c+1, 0], heap[c+1, 1], heap[c+1, 2], heap[c, 0], heap[c, 1], heap[c, 2]):
                c += 1
            if not _less(heap[c, 0], heap[c, 1], heap[c, 2], lf, lg, ls):
                break
            heap[i, 0], heap[i, 1], heap[i, 2] = heap[c, 0], heap[c, 1], heap[c, 2]
            i = c
        heap[i, 0], heap[i, 1], heap[i, 2] = lf, lg, ls
    return f, g, s, n


@njit(cache=True)
def _penalty(y, kind, cols, size, cells, away, pen, norm, off):
    """Добавка к шагу свободной клетки в y видом kind за сдвиг фишки из y (Board._away_penalty).

    Номер клетки места фишки, как в Python, берётся по модулю size: в y может быть и сама свободная клетка
    (EMPTY - 1 = -2, у списка Python это клетка size - 2)."""
    u = cells[y] - 1
    if u < 0:
        u += size
    width = 2 * cols + 1
    ru = u // cols
    ry = y // cols
    return away[u] * pen[kind, (ru * width + u - ru * cols) - (ry * width + y - ry * cols) + off] // norm


@njit(cache=True)
def _blank_search(rows, cols, cells, locked, away, pen, norm, off, bcost, start, tcell, ntar, found, seen, g, par,
                  stamps):
    """Самые дешёвые пути свободной клетки из start до клеток tcell[:ntar] (Board._blank_paths).

    Отмечает found[q] = 1 у достижимых. Стоимости и пути остаются в g и par (метка поколения stamps[0])."""
    size = rows * cols
    rmin, rmax, cmin, cmax = rows, -1, cols, -1
    for q in range(ntar):
        r = tcell[q] // cols
        c = tcell[q] - r * cols
        rmin, rmax, cmin, cmax = min(rmin, r), max(rmax, r), min(cmin, c), max(cmax, c)
        found[q] = 0
    c_down, c_up, c_right, c_left = bcost[0], bcost[1], bcost[2], bcost[3]
    stamps[0] += 1
    st = stamps[0]
    seen[start], g[start] = st, 0
    heap = np.empty((_HEAP_START, 3), np.int64)
    r = start // cols
    c = start - r * cols
    h = (((rmin - r) * c_down if r < rmin else (r - rmax) * c_up if r > rmax else 0) +
         ((cmin - c) * c_right if c < cmin else (c - cmax) * c_left if c > cmax else 0))
    heap = _push(heap, 0, h, 0, start)
    n = 1
    remaining = ntar
    while n > 0 and remaining > 0:
        _, neg_g, i, n = _pop(heap, n)
        gi = -neg_g
        if gi > g[i]:
            continue
        for q in range(ntar):
            if tcell[q] == i and found[q] == 0:
                found[q] = 1
                remaining -= 1
        for kind in range(4):
            j = _neighbor(i, kind, rows, cols)
            if j < 0 or locked[j]:
                continue
            gj = gi + bcost[kind] + _penalty(j, kind, cols, size, cells, away, pen, norm, off)
            if seen[j] != st or gj < g[j]:
                seen[j], g[j], par[j] = st, gj, i
                r = j // cols
                c = j - r * cols
                h = (((rmin - r) * c_down if r < rmin else (r - rmax) * c_up if r > rmax else 0) +
                     ((cmin - c) * c_right if c < cmin else (c - cmax) * c_left if c > cmax else 0))
                heap = _push(heap, n, gj + h, -gj, j)
                n += 1


@njit(cache=True)
def _window_paths(rows, cols, locked, bcost, x, start, goals, goal_side, ngoals, radius, seen, dist, par, stamps,
                  dcost, dpath, dlen, order):
    """Самые дешёвые пути свободной клетки из start до клеток goals[:ngoals] в квадрате радиуса radius
    вокруг фишки x, не сдвигая её (Board._window_paths).

    Для найденной цели со стороной s2 = goal_side[q]: dcost[s2] - стоимость, dpath[s2, :dlen[s2]] - путь.
    order - стороны в порядке, в каком найдены (порядок словаря Python). Возвращает число найденных."""
    stamps[1] += 1
    st = stamps[1]
    r = x // cols
    c = x - r * cols
    rlo, rhi, clo, chi = r - radius, r + radius, c - radius, c + radius
    seen[start], dist[start] = st, 0
    was_locked = locked[x]
    locked[x] = 1   # фишка стоит на месте
    heap = np.empty((_HEAP_START, 3), np.int64)
    heap = _push(heap, 0, 0, 0, start)
    n = 1
    left = ngoals
    nfound = 0
    back = np.empty(_PATH_MAX, np.int64)
    while n > 0:
        d, _, i, n = _pop(heap, n)
        if d > dist[i]:
            continue
        done = False
        for q in range(ngoals):
            if goals[q] == i:
                s2 = goal_side[q]
                length = 0
                j = i
                while j != start:
                    back[length] = j
                    length += 1
                    j = par[j]
                for k in range(length):
                    dpath[s2, k] = back[length - 1 - k]
                dlen[s2] = length
                dcost[s2] = d
                order[nfound] = s2
                nfound += 1
                left -= 1
                done = left == 0
                break
        if done:
            break
        for kind in range(4):
            j = _neighbor(i, kind, rows, cols)
            if j < 0 or locked[j]:
                continue
            rj = j // cols
            cj = j - rj * cols
            if rj < rlo or rj > rhi or cj < clo or cj > chi:
                continue
            nd = d + bcost[kind]
            if seen[j] != st or nd < dist[j]:
                seen[j], dist[j], par[j] = st, nd, i
                heap = _push(heap, n, nd, 0, j)
                n += 1
    locked[x] = was_locked
    return nfound


@njit(cache=True)
def _detours(rows, cols, locked, bcost, x, s, wseen, wdist, wpar, stamps, dcost, dpath, dlen, order):
    """Обходы свободной клетки со стороны s фишки x на другие свободные стороны (Board._detours):
    в квадрате радиуса 2, а если какая-то сторона так недостижима - радиуса 5. Возвращает число найденных
    (результат - как у _window_paths)."""
    r = x // cols
    c = x - r * cols
    goals = np.empty(4, np.int64)
    goal_side = np.empty(4, np.int64)
    ngoals = 0
    for s2 in range(4):
        rr, cc = r + _RING_DR[2*s2], c + _RING_DC[2*s2]
        if s2 != s and 0 <= rr < rows and 0 <= cc < cols and not locked[rr*cols + cc]:
            goals[ngoals], goal_side[ngoals] = rr*cols + cc, s2
            ngoals += 1
    start = (r + _RING_DR[2*s]) * cols + c + _RING_DC[2*s]
    found = _window_paths(rows, cols, locked, bcost, x, start, goals, goal_side, ngoals, 2, wseen, wdist, wpar,
                          stamps, dcost, dpath, dlen, order)
    if found < ngoals:
        found = _window_paths(rows, cols, locked, bcost, x, start, goals, goal_side, ngoals, 5, wseen, wdist, wpar,
                              stamps, dcost, dpath, dlen, order)
    return found


@njit(cache=True)
def _joint_search(rows, cols, cells, locked, away, pen, norm, off, est, bcost, scost, rkeys, rlen, rcost, rmask,
                  rway, x0, starts_side, starts_g, nstarts, target, rmin, rmax, cmin, cmax, has_budget, budget,
                  jseen, jg, jpar, jact, wseen, wdist, wpar, stamps):
    """A* по состояниям (клетка фишки, сторона свободной клетки) внутри прямоугольника rmin..rmax, cmin..cmax
    для клетки фишки (Board._joint_astar_box). starts_side, starts_g - стороны и цены подхода к ним.

    budget - уже с запасом pair_cost. Возвращает (сторона, с которой начат путь, шаги свободной клетки)
    или (-1, пусто)."""
    size = rows * cols
    width = 2 * cols + 1
    tr = target // cols
    tkey = tr * width + target - tr * cols + off   # оценка пути фишки из клетки x - est[tkey - key(x)]
    stamps[2] += 1
    st = stamps[2]
    heap = np.empty((_HEAP_START, 3), np.int64)
    n = 0
    r0 = x0 // cols
    h0 = est[tkey - (r0 * width + x0 - r0 * cols)]
    for q in range(nstarts):
        state = x0 * 4 + starts_side[q]
        jseen[state], jg[state], jpar[state], jact[state] = st, starts_g[q], -1, -1
        heap = _push(heap, n, starts_g[q] + h0, -starts_g[q], state)
        n += 1
    # обходы, ставшие действиями: клетки подряд в dbuf, начало и длина - по номеру обхода
    dbuf = np.empty(256, np.int64)
    dstart = np.empty(16, np.int64)
    dsize = np.empty(16, np.int64)
    nd = 0
    used = 0
    # переходы из состояния: состояние, стоимость, действие (-1 - шаг фишки, 0 и 1 - способ по кольцу,
    # _DETOUR + сторона - обход пошире)
    tstate = np.empty(8, np.int64)
    tcost = np.empty(8, np.int64)
    tact = np.empty(8, np.int64)
    dcost = np.empty(4, np.int64)
    dpath = np.empty((4, _PATH_MAX), np.int64)
    dlen = np.empty(4, np.int64)
    order = np.empty(4, np.int64)
    goal = -1
    while n > 0:
        f, neg_g, state, n = _pop(heap, n)
        if has_budget and f > budget:
            break       # дешевле предела пути нет
        gs = -neg_g
        if gs > jg[state]:
            continue
        x = state >> 2
        s = state & 3
        if x == target:
            goal = state
            break
        xr = x // cols
        xc = x - xr * cols
        fm = 0      # маска незакреплённых клеток кольца (_ring_state)
        for k in range(8):
            rr, cc = xr + _RING_DR[k], xc + _RING_DC[k]
            if 0 <= rr < rows and 0 <= cc < cols and not locked[rr*cols + cc]:
                fm |= 1 << k
        # фишка шагает в свободную клетку, свободная клетка оказывается с противоположной стороны
        nx = x + _SIDE_DR[s] * cols + _SIDE_DC[s]
        tstate[0], tcost[0], tact[0] = nx * 4 + ((s + 2) & 3), scost[s], -1
        nt = 1
        # свободная клетка переходит на другую сторону фишки самым дешёвым свободным путём по кольцу.
        # У свободного целиком кольца это первый способ каждой стороны (_full_ring_plan Python-версии)
        blocked = False
        for s2 in range(4):
            if s2 == s or not (fm >> (2 * s2)) & 1:
                continue
            way = -1
            for rank in range(2):
                mask = rmask[s, s2, rank]
                if fm & mask == mask:
                    way = rway[s, s2, rank]
                    break
            if way < 0:
                blocked = True
                continue
            cost = rcost[s, s2, way]
            for t in range(rlen[s, s2, way]):
                kk = rkeys[s, s2, way, t]
                k = kk >> 2
                y = (xr + _RING_DR[k]) * cols + xc + _RING_DC[k]
                cost += _penalty(y, kk & 3, cols, size, cells, away, pen, norm, off)
            tstate[nt], tcost[nt], tact[nt] = x * 4 + s2, cost, way
            nt += 1
        if blocked:     # кольцо перекрыто закреплёнными клетками: обход пошире
            found = _detours(rows, cols, locked, bcost, x, s, wseen, wdist, wpar, stamps, dcost, dpath, dlen, order)
            for q in range(found):
                s2 = order[q]
                tstate[nt], tcost[nt], tact[nt] = x * 4 + s2, dcost[s2], _DETOUR + s2
                nt += 1
        for t in range(nt):
            nstate = tstate[t]
            ng = gs + tcost[t]
            if jseen[nstate] != st or ng < jg[nstate]:
                nxx = nstate >> 2
                nr = nxx // cols
                nc = nxx - nr * cols
                if not (rmin <= nr <= rmax and cmin <= nc <= cmax):
                    continue
                action = tact[t]
                if action >= _DETOUR:   # путь обхода - в dbuf
                    s2 = action - _DETOUR
                    length = dlen[s2]
                    if nd == dstart.shape[0]:
                        bigger = np.empty(2 * nd, np.int64)
                        bigger[:nd] = dstart
                        dstart = bigger
                        bigger = np.empty(2 * nd, np.int64)
                        bigger[:nd] = dsize
                        dsize = bigger
                    while used + length > dbuf.shape[0]:
                        bigger = np.empty(2 * dbuf.shape[0], np.int64)
                        bigger[:used] = dbuf[:used]
                        dbuf = bigger
                    dbuf[used:used + length] = dpath[s2, :length]
                    dstart[nd], dsize[nd] = used, length
                    used += length
                    action = _DETOUR + nd
                    nd += 1
                jseen[nstate], jg[nstate], jpar[nstate], jact[nstate] = st, ng, state, action
                heap = _push(heap, n, ng + est[tkey - (nr * width + nc)], -ng, nstate)
                n += 1
    if goal < 0:
        return -1, np.empty(0, np.int64)
    # шаги свободной клетки: сначала их число, потом с конца
    total = 0
    state = goal
    while jpar[state] != -1:
        prev, action = jpar[state], jact[state]
        if action == -1:
            total += 1
        elif action >= _DETOUR:
            total += dsize[action - _DETOUR]
        else:
            total += rlen[prev & 3, state & 3, action]
        state = prev
    steps = np.empty(total, np.int64)
    pos = total
    state = goal
    while jpar[state] != -1:
        prev, action = jpar[state], jact[state]
        x = prev >> 2
        if action == -1:
            pos -= 1
            steps[pos] = x      # свободная клетка встаёт на место фишки
        elif action >= _DETOUR:
            length = dsize[action - _DETOUR]
            pos -= length
            steps[pos:pos + length] = dbuf[dstart[action - _DETOUR]:dstart[action - _DETOUR] + length]
        else:
            xr = x // cols
            xc = x - xr * cols
            s, s2 = prev & 3, state & 3
            length = rlen[s, s2, action]
            pos -= length
            for t in range(length):
                k = rkeys[s, s2, action, t] >> 2
                steps[pos + t] = (xr + _RING_DR[k]) * cols + xc + _RING_DC[k]
        state = prev
    return state & 3, steps


@njit(cache=True)
def plan_tile(rows, cols, cells, locked, away, pen, norm, off, est, bcost, scost, rkeys, rlen, rcost, rmask, rway,
              x0, target, blank, has_budget, budget, seen, g, par, wseen, wdist, wpar, jseen, jg, jpar, jact, stamps):
    """План перемещения фишки из клетки x0 в target (Board._plan_tile): клетки, куда по очереди шагает
    свободная клетка.

    Вход: поле (cells - номера фишек, locked - закреплённые клетки, away - веса сдвига фишек, blank - свободная
    клетка), таблицы Board (_pen_arr, _est_arr, цены шагов, переходы по кольцу), предел budget с запасом
    pair_cost (если has_budget) и рабочие массивы workspace.
    Выход: (1, план) или (0, пусто) - такого пути нет (None у Python-версии). locked после вызова такой же,
    как после Python-версии: клетка x0 в нём не закреплена."""
    empty = np.empty(0, np.int64)
    if x0 == target:
        return 1, empty
    r0 = x0 // cols
    c0 = x0 - r0 * cols
    sides = np.empty(4, np.int64)       # незакреплённые соседние клетки (_free_side_cells): сторона и клетка
    side_cell = np.empty(4, np.int64)
    nsides = 0
    for s in range(4):
        rr, cc = r0 + _SIDE_DR[s], c0 + _SIDE_DC[s]
        if 0 <= rr < rows and 0 <= cc < cols and not locked[rr*cols + cc]:
            sides[nsides], side_cell[nsides] = s, rr*cols + cc
            nsides += 1
    if nsides == 0:
        return 0, empty
    found = np.empty(4, np.int64)
    locked[x0] = 1      # свободная клетка подходит, не сдвигая фишку
    _blank_search(rows, cols, cells, locked, away, pen, norm, off, bcost, blank, side_cell, nsides, found, seen, g,
                  par, stamps)
    locked[x0] = 0
    starts_side = np.empty(4, np.int64)
    starts_g = np.empty(4, np.int64)
    nstarts = 0
    for q in range(nsides):
        if found[q]:
            starts_side[nstarts], starts_g[nstarts] = sides[q], g[side_cell[q]]
            nstarts += 1
    if nstarts == 0:
        return 0, empty
    tr = target // cols
    tc = target - tr * cols
    side, steps = _joint_search(rows, cols, cells, locked, away, pen, norm, off, est, bcost, scost, rkeys, rlen, rcost,
                                rmask, rway, x0, starts_side, starts_g, nstarts, target, min(r0, tr) - 1,
                                max(r0, tr) + 1, min(c0, tc) - 1, max(c0, tc) + 1, has_budget, budget, jseen, jg, jpar,
                                jact, wseen, wdist, wpar, stamps)
    if side < 0:
        side, steps = _joint_search(rows, cols, cells, locked, away, pen, norm, off, est, bcost, scost, rkeys, rlen,
                                    rcost, rmask, rway, x0, starts_side, starts_g, nstarts, target, 0, rows - 1, 0,
                                    cols - 1, has_budget, budget, jseen, jg, jpar, jact, wseen, wdist, wpar, stamps)
    if side < 0:
        return 0, empty
    # путь подвода к стороне, с которой начат путь фишки
    cell = x0 + _SIDE_DR[side] * cols + _SIDE_DC[side]
    length = 0
    i = cell
    while i != blank:
        length += 1
        i = par[i]
    plan = np.empty(length + steps.shape[0], np.int64)
    i = cell
    for k in range(length - 1, -1, -1):
        plan[k] = i
        i = par[i]
    plan[length:] = steps
    return 1, plan
