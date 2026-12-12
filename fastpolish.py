"""Переоптимизация ходов solver.polish в машинном коде (numba): тот же путь свободной клетки, что у polish на Python
(те же поиски A* в прямоугольниках в том же порядке, с конфликтами в линиях и без них), но во много раз быстрее.
Нет numba - import падает с ImportError, и solver переоптимизирует на Python"""
import numpy as np
from numba import njit

# поля var: номер шага пути s (path[s] = rest[top]), конец окна e, начать окно заново, конец участка, который
# не удалось удешевить, вершина стека остатка пути top, номер поиска (метка занятых мест таблицы)
S, E, RESTART, FAILED, TOP, GEN = range(6)
VARS = 6
# что вернул run: дошёл до stop_s, путь кончился, не хватило места в rest или done (увеличить и вызвать снова)
BATCH, FINISHED, GROW = range(3)
# мест в очереди окна: в ней номера шагов с разными строками (столбцами) прямоугольника - не больше его стороны
DQ = 16

_X1, _X2, _S33 = np.uint64(0xFF51AFD7ED558CCD), np.uint64(0xC4CEB9FE1A85EC53), np.uint64(33)
_F, _4 = np.uint64(15), np.uint64(4)


@njit(inline='always')
def _mix(c):
    k = c ^ (c >> _S33)
    k *= _X1
    k ^= k >> _S33
    k *= _X2
    return k ^ (k >> _S33)


@njit(inline='always')
def _find(key, tk, tgen, gen, shift, mask):
    """Место расположения key в таблице: занятое им или первое свободное (метка не gen)"""
    i = np.int64(_mix(key) >> shift)
    while tgen[i] == gen and tk[i] != key:
        i = (i + 1) & mask
    return i


@njit(inline='always')
def _lt(f1, h1, z1, c1, f2, h2, z2, c2):
    """Порядок элементов кучи - как у кортежей (f, h, клетка свободной, расположение) в _box_path"""
    if f1 != f2:
        return f1 < f2
    if h1 != h2:
        return h1 < h2
    if z1 != z2:
        return z1 < z2
    return c1 < c2


@njit(inline='always')
def _push(n, f, h, z, c, hf, hh, hz, hc):
    k = n
    while k > 0:
        p = (k - 1) >> 1
        if not _lt(f, h, z, c, hf[p], hh[p], hz[p], hc[p]):
            break
        hf[k], hh[k], hz[k], hc[k] = hf[p], hh[p], hz[p], hc[p]
        k = p
    hf[k], hh[k], hz[k], hc[k] = f, h, z, c
    return n + 1


@njit(inline='always')
def _pop(n, hf, hh, hz, hc):
    """Убирает вершину кучи (её читают до вызова)"""
    n -= 1
    f, h, z, c = hf[n], hh[n], hz[n], hc[n]
    k = 0
    while True:
        a = 2 * k + 1
        if a >= n:
            break
        b = a + 1
        if b < n and _lt(hf[b], hh[b], hz[b], hc[b], hf[a], hh[a], hz[a], hc[a]):
            a = b
        if not _lt(hf[a], hh[a], hz[a], hc[a], f, h, z, c):
            break
        hf[k], hh[k], hz[k], hc[k] = hf[a], hh[a], hz[a], hc[a]
        k = a
    hf[k], hh[k], hz[k], hc[k] = f, h, z, c
    return n


@njit(inline='always')
def _conflicts(code, n, w, bh, blank, line, row, tails, rowof, colof):
    """_line_conflicts: сколько фишек строки (row) или столбца line, чьи места в этой же линии, должны выйти из неё и
    вернуться - все, кроме самой длинной возрастающей цепочки мест (tails - место для неё; rowof, colof - строка и
    столбец клетки прямоугольника)"""
    count = 0
    m = 0
    for k in range(w if row else bh):
        q = line * w + k if row else k * w + line
        v = np.int64((code >> np.uint64(4 * (n - 1 - q))) & _F)
        if v == blank:
            continue
        if row:
            if rowof[v] != line:
                continue
            x = colof[v]
        else:
            if colof[v] != line:
                continue
            x = rowof[v]
        count += 1
        j = 0
        while j < m and tails[j] < x:
            j += 1
        tails[j] = x
        if j == m:
            m += 1
    return count - m


@njit(cache=True)
def search(start, goal, n, bh, w, empty, bound, node_limit, adj, cst, dist, conflicts, vcost, hcost, tails, rowof,
           colof, tk, tg, tp, tz, tgen, gen, shift, hf, hh, hz, hc, out):
    """_box_path (conflicts - _box_path_lc): самый дешёвый путь свободной клетки в прямоугольнике bh x w (n клеток) от
    расположения start до goal, если он дешевле bound. Возвращает длину пути (номера клеток - в out), 0 - такого пути
    нет, -1 - поиск превысил node_limit. Фишки перенумерованы номерами своих клеток в goal; расположение - число по
    4 бита на клетку (клетка 0 - старшие), таблица tk/tg/tp/tz (расположение, стоимость, предыдущее, клетка свободной
    в нём) - занятые места помечены gen. Конфликты в линиях (ход вверх и вниз - vcost, влево и вправо - hcost)
    считаются по расположению, а не берутся из памяти по содержимому линии, как в _box_path_lc: числа те же"""
    blank = 0
    for p in range(n):
        if goal[p] == empty:
            blank = p
    h0 = 0
    zq0 = 0
    code = np.uint64(0)
    for q in range(n):
        v = start[q]
        lv = 0
        for p in range(n):
            if goal[p] == v:
                lv = p
                break
        if lv == blank:
            zq0 = q
        else:
            h0 += dist[w, lv, q]
        code = (code << _4) | np.uint64(lv)
    if conflicts:
        for q in range(n):
            rowof[q] = q // w
            colof[q] = q - rowof[q] * w
        for r in range(bh):
            h0 += vcost * _conflicts(code, n, w, bh, blank, r, True, tails, rowof, colof)
        for c in range(w):
            h0 += hcost * _conflicts(code, n, w, bh, blank, c, False, tails, rowof, colof)
    if h0 >= bound:
        return 0
    mask = np.int64(len(tk) - 1)
    i = _find(code, tk, tgen, gen, shift, mask)
    tgen[i], tk[i], tg[i], tp[i], tz[i] = gen, code, 0, code, -1
    hn = _push(0, h0, h0, zq0, code, hf, hh, hz, hc)
    ublank = np.uint64(blank)
    while hn > 0:
        node_limit -= 1
        if node_limit < 0:
            return -1
        f, h, zq, st = hf[0], hh[0], hz[0], hc[0]
        hn = _pop(hn, hf, hh, hz, hc)
        g = f - h
        i = _find(st, tk, tgen, gen, shift, mask)
        if g > tg[i]:
            continue
        if h == 0:  # все фишки на местах goal, значит и свободная клетка
            m = 0
            out[m] = zq
            m += 1
            while tz[i] >= 0:
                out[m] = tz[i]
                m += 1
                i = _find(tp[i], tk, tgen, gen, shift, mask)
            for k in range(m // 2):
                out[k], out[m - 1 - k] = out[m - 1 - k], out[k]
            return m
        sz = np.uint64(4 * (n - 1 - zq))
        rz, cz = rowof[zq], colof[zq]
        for k in range(4):
            jq = adj[bh, w, k, zq]
            if jq < 0:
                continue
            ng = g + cst[k]
            sj = np.uint64(4 * (n - 1 - jq))
            v = np.int64((st >> sj) & _F)
            nt = (st & ~((_F << sz) | (_F << sj))) | (np.uint64(v) << sz) | (ublank << sj)
            nh = h - dist[w, v, jq] + dist[w, v, zq]
            if conflicts:
                # порядок фишек меняется только в одной линии: при ходе по вертикали - в строке, где место v (если v
                # входит в неё или выходит из неё), по горизонтали - в таком же столбце
                if rowof[jq] != rz:
                    r = rowof[v]
                    if r == rz or r == rowof[jq]:
                        nh += vcost * (_conflicts(nt, n, w, bh, blank, r, True, tails, rowof, colof)
                                       - _conflicts(st, n, w, bh, blank, r, True, tails, rowof, colof))
                else:
                    c = colof[v]
                    if c == cz or c == colof[jq]:
                        nh += hcost * (_conflicts(nt, n, w, bh, blank, c, False, tails, rowof, colof)
                                       - _conflicts(st, n, w, bh, blank, c, False, tails, rowof, colof))
            nf = ng + nh
            if nf >= bound:
                continue
            j = _find(nt, tk, tgen, gen, shift, mask)
            if tgen[j] == gen:
                if ng >= tg[j]:
                    continue
            else:
                tgen[j], tk[j] = gen, nt
            tg[j], tp[j], tz[j] = ng, st, zq
            hn = _push(hn, nf, nh, jq, nt, hf, hh, hz, hc)
    return 0


@njit(inline='always')
def _enqueue(dq, dv, dh, dn, t, x, cols):
    """push в polish: шаг t (свободная клетка в x) - в очереди минимумов и максимумов строки и столбца окна"""
    r = x // cols
    c = x - r * cols
    for k in range(4):
        val = r if k < 2 else c
        while dn[k] > 0:
            bv = dv[k, (dh[k] + dn[k] - 1) & (DQ - 1)]
            if (bv >= val) if k % 2 == 0 else (bv <= val):
                dn[k] -= 1
            else:
                break
        p = (dh[k] + dn[k]) & (DQ - 1)
        dq[k, p] = t
        dv[k, p] = val
        dn[k] += 1


@njit(cache=True)
def run(var, rest, done, cells, cols, empty, fits, max_len, node_limit, stop_s, cst, adj, dist, conflicts, vcost, hcost,
        tails, rowof, colof, dq, dv, dh, dn, tk, tg, tp, tz, tgen, shift, hf, hh, hz, hc, start, goal, out,
        expand=False):
    """Цикл polish до шага stop_s: путь свободной клетки - done[:s] и дальше rest[top], rest[top - 1], ..., rest[0];
    cells - поле перед шагом s. Окно [s, e] пути, пока оно лежит в прямоугольнике формы из fits (и не длиннее
    max_len шагов, -1 - без предела), заменяется самым дешёвым путём search. При expand также допускается
    соседняя строка или столбец в пределах fits. Возвращает BATCH, FINISHED или GROW"""
    s, e, restart, failed, top, gen = var[S], var[E], var[RESTART], var[FAILED], var[TOP], var[GEN]
    end = s + top
    status = BATCH
    while True:
        if s >= end:
            status = FINISHED
            break
        if restart:
            for k in range(4):
                dh[k] = 0
                dn[k] = 0
            e = s
            _enqueue(dq, dv, dh, dn, s, rest[top], cols)
            restart = 0
        r0, r1, c0, c1 = dv[0, dh[0]], dv[1, dh[1]], dv[2, dh[2]], dv[3, dh[3]]
        while e < end and (max_len < 0 or e - s < max_len):
            x = rest[top - (e + 1 - s)]
            r = x // cols
            c = x - r * cols
            nr0, nr1, nc0, nc1 = min(r0, r), max(r1, r), min(c0, c), max(c1, c)
            if not fits[nr1 - nr0 + 1, nc1 - nc0 + 1]:
                break
            r0, r1, c0, c1 = nr0, nr1, nc0, nc1
            e += 1
            _enqueue(dq, dv, dh, dn, e, x, cols)
        if e - s >= 3 and e > failed:
            # Все пять попыток имеют одну цель. Добавленные клетки должны вернуться к своему исходному виду.
            m = 0
            for side in range(5 if expand else 1):
                top_row, left_col = r0 - (side == 1), c0 - (side == 3)
                bh = r1 - r0 + 1 + (side == 1 or side == 2)
                w = c1 - c0 + 1 + (side == 3 or side == 4)
                if side and (top_row < 0 or left_col < 0 or top_row + bh > len(cells) // cols or
                             left_col + w > cols or not fits[bh, w]):
                    continue
                n = bh * w
                for q in range(n):
                    start[q] = cells[(top_row + q // w) * cols + left_col + q % w]
                    goal[q] = start[q]
                bound = 0
                a = rest[top]
                for t in range(s, e):
                    b = rest[top - (t + 1 - s)]
                    qa = (a // cols - top_row) * w + a % cols - left_col
                    qb = (b // cols - top_row) * w + b % cols - left_col
                    goal[qa] = goal[qb]
                    goal[qb] = empty
                    d = b - a
                    bound += cst[0] if d == -cols else cst[1] if d == cols else cst[2] if d == -1 else cst[3]
                    a = b
                gen += 1
                m = search(start, goal, n, bh, w, empty, bound, node_limit, adj, cst, dist, conflicts, vcost, hcost,
                           tails, rowof, colof, tk, tg, tp, tz, tgen, gen, shift, hf, hh, hz, hc, out)
                if m > 0:
                    break
                if not side and m == 0:  # в исходном прямоугольнике уже доказан оптимум
                    failed = e
            if m > 0:
                ntop = top - (e - s + 1)
                if ntop + m >= len(rest) or s + ntop + m >= len(done):
                    status = GROW
                    break
                top = ntop
                for k in range(m - 1, -1, -1):
                    q = out[k]
                    top += 1
                    rest[top] = (top_row + q // w) * cols + left_col + q % w
                end = s + top
                failed = -1
                restart = 1
                continue    # участок стал дешевле - пробуем ещё раз с того же места
        a, b = rest[top], rest[top - 1]
        cells[a] = cells[b]
        cells[b] = empty
        done[s] = a
        top -= 1
        s += 1
        for k in range(4):
            if dn[k] > 0 and dq[k, dh[k]] < s:
                dh[k] = (dh[k] + 1) & (DQ - 1)
                dn[k] -= 1
        if s >= stop_s:
            break
    var[S], var[E], var[RESTART], var[FAILED], var[TOP], var[GEN] = s, e, restart, failed, top, gen
    return status


@njit(cache=True)
def to_moves(path, cells, cols, empty, dirs, opposite, tiles, kinds):
    """Ходы фишек по пути свободной клетки из расположения cells (меняется): шаг свободной на -cols, cols, -1, 1 -
    ход фишки dirs[0..3]; ход и сразу обратный ход той же фишки сокращаются. Возвращает число ходов в tiles, kinds"""
    k = 0
    for t in range(len(path) - 1):
        a, b = path[t], path[t + 1]
        tile = cells[b]
        cells[a] = tile
        cells[b] = empty
        d = b - a
        kind = dirs[0] if d == -cols else dirs[1] if d == cols else dirs[2] if d == -1 else dirs[3]
        if k > 0 and tiles[k - 1] == tile and kinds[k - 1] == opposite[kind]:
            k -= 1
        else:
            tiles[k] = tile
            kinds[k] = kind
            k += 1
    return k
