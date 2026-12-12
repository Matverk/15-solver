"""Шаги лучевого поиска solver.beam в машинном коде (numba): те же ходы, что на numpy, но без накладных
расходов numpy на каждый ход (около 0,5 мс на ход - на больших полях луч узкий, и это основное время поиска).
Нет numba - import падает с ImportError, и solver ищет на numpy"""
import numpy as np
from numba import njit

import beamprefix

_mark_edge = njit(inline='always')(beamprefix.mark_edge)
_mark_goal = njit(inline='always')(beamprefix.mark_goal)

# вклад "номер t в клетке q" в хеш расположения (как zob в solver.beam) и перемешивание битов хеша (как _CodeSet._mix)
_M1, _A1, _M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0x632BE59BD9B4E019), np.uint64(0xBF58476D1CE4E5B9)
_X1, _X2, _S33 = np.uint64(0xFF51AFD7ED558CCD), np.uint64(0xC4CEB9FE1A85EC53), np.uint64(33)
# поля info: размер уровня, сделано ходов, лучшие (оценка, стоимость, номер хода, номер в уровне), нынешнее поколение
# множества бывших расположений (номер таблицы), сдвиг до места в таблице, поиск кончился, ходов за вызов
SIZE, LEVEL, BEST_H, BEST_G, BEST_LEVEL, BEST_I, CUR, SHIFT, DONE, STEPS = range(10)
INFO = 10
MEMO_BITS = 16      # память на 2^16 линий (с ней всё нужное в кэше процессора)


@njit(inline='always')
def _zob(q, t, nu):
    return ((np.uint64(q) * nu + np.uint64(t)) * _M1 + _A1) * _M2


@njit(inline='always')
def _mix(c):
    k = c ^ (c >> _S33)
    k *= _X1
    k ^= k >> _S33
    k *= _X2
    return k ^ (k >> _S33)


@njit(inline='always')
def _dist(k, q, home_r, home_c, cell_r, cell_c, cu, cd, cl, cr, far, fu, unit, reach):
    """Взвешенное расстояние фишки k из клетки q до места (dist в solver.beam); reach > 0 - не больше reach"""
    dr = home_r[k] - cell_r[q]
    dc = home_c[k] - cell_c[q]
    d = (dr * cd if dr > 0 else -dr * cu) + (dc * cr if dc > 0 else -dc * cl)
    if reach > 0:
        if d > reach:
            d = reach
    elif far != 0.0:
        x = d / unit
        d += np.int64(np.rint(fu * (x * x)))
    return d


@njit(inline='always')
def _contains(tables, g, shift, key):
    """Перемешанный хеш key - в таблице поколения g множества бывших расположений (как _CodeSet.contains)"""
    mask = tables.shape[1] - 1
    i = np.int64(key >> shift)
    while True:
        t = tables[g, i]
        if t == key:
            return True
        if t == 0:
            return False
        i = (i + 1) & mask


@njit(inline='always')
def _put(tables, g, shift, key):
    if key == 0:
        return
    mask = tables.shape[1] - 1
    i = np.int64(key >> shift)
    while tables[g, i] != 0:
        if tables[g, i] == key:
            return
        i = (i + 1) & mask
    tables[g, i] = key


@njit(inline='always')
def _bit(sieve, key):
    """Бит хеша key в решете (_maybe) - по младшим битам хеша (место в таблице - по старшим)"""
    return np.int64(key & np.uint64(sieve.shape[1] * 64 - 1))


@njit(inline='always')
def _maybe(sieve, g, key):
    """Хеш key может быть в таблице поколения g: поднят его бит в решете sieve[g]. Решето - по 8 битов на место
    таблицы (в 8 раз меньше её) и чаще в кэше процессора, а у большинства новых расположений бит не поднят - в таблицу
    и смотреть не нужно"""
    b = _bit(sieve, key)
    return (sieve[g, b >> 6] >> np.uint64(b & 63)) & np.uint64(1) != 0


@njit(inline='always')
def _sow(sieve, g, key):
    b = _bit(sieve, key)
    sieve[g, b >> 6] |= np.uint64(1) << np.uint64(b & 63)


@njit(cache=True)
def sift(tables, sieve):
    """Решето (_maybe) по хешам таблиц"""
    sieve[:] = 0
    for g in range(2):
        for i in range(tables.shape[1]):
            if tables[g, i] != 0:
                _sow(sieve, g, tables[g, i])


@njit(cache=True)
def regrow(old, new, shift):
    """Перенос хешей обоих поколений из таблиц old в таблицы new больше (место - старшие биты хеша, сдвиг shift),
    как _put. Множество то же: хеш ищется по нему самому, а не по месту (solver._CodeSet.fit). Вход: таблицы old
    и пустые new (2 x 2^k, uint64), shift = 64 - k. Выход: заполненные new"""
    for g in range(2):
        for i in range(old.shape[1]):
            if old[g, i] != 0:
                _put(new, g, shift, old[g, i])


@njit(cache=True)
def _settle(tables, sieve, g, shift, mixed, sel, taken):
    """В множество (поколение g) и его решето - хеши взятых на уровне потомков sel[:taken], как _CodeSet.add"""
    for s in range(taken):
        _put(tables, g, shift, mixed[sel[s]])
        _sow(sieve, g, mixed[sel[s]])


@njit(inline='always')
def _taken(keys, marks, mark, key):
    """Хеш key уже взят на этом уровне (в keys с отметкой mark); если нет - запоминается"""
    mask = len(keys) - 1
    i = np.int64(key >> np.uint64(40)) & mask
    while marks[i] == mark:
        if keys[i] == key:
            return True
        i = (i + 1) & mask
    keys[i] = key
    marks[i] = mark
    return False


@njit(cache=True)
def _out_of_line(S, rp, base, stride, length, line, pos, put, home_line, home_pos, tails, blank, swap):
    """Сколько своих фишек выйдут из линии (все, кроме самой длинной возрастающей цепочки их мест) в расположении
    S[rp] с заменами swap (клетка, номер; клетка -1 - нет замены), где на позиции pos линии - put (_out_of_line
    в solver): клетки линии - base + x * stride"""
    own = 0
    size = 0
    for x in range(length):
        q = base + x * stride
        if x == pos:
            t = put
        elif q == swap[0]:
            t = swap[1]
        elif q == swap[2]:
            t = swap[3]
        elif q == swap[4]:
            t = swap[5]
        else:
            t = np.int64(S[rp, q])
        if t != blank and home_line[t] == line:
            own += 1
            v = home_pos[t]
            lo, hi = 0, size
            while lo < hi:
                mid = (lo + hi) >> 1
                if tails[mid] < v:
                    lo = mid + 1
                else:
                    hi = mid
            tails[lo] = v
            if lo == size:
                size += 1
    return own - size


@njit(inline='always')
def _less(a, b, R, G, C):
    if R[a] != R[b]:
        return R[a] < R[b]
    if G[a] != G[b]:
        return G[a] < G[b]
    if C[a] != C[b]:
        return C[a] < C[b]
    return a < b


@njit(cache=True)
def _by_rank(R, cnt, idx, tmp, keys, spare_keys, count):
    """Номера 0..cnt-1 по R (устойчиво, поразрядно по 11 битов от наименьшего R); одинаковые R упорядочивает
    _run_sort"""
    low = R[0]
    high = R[0]
    for i in range(cnt):
        low = min(low, R[i])
        high = max(high, R[i])
    span = np.uint64(high - low)
    for i in range(cnt):
        idx[i] = i
        keys[i] = np.uint64(R[i] - low)
    src, dst, ks, kd = idx, tmp, keys, spare_keys
    shift = np.uint64(0)
    while shift < 64 and (span >> shift) > 0:
        count[:] = 0
        for i in range(cnt):
            count[np.int64((ks[i] >> shift) & np.uint64(2047)) + 1] += 1
        for b in range(2048):
            count[b + 1] += count[b]
        for i in range(cnt):
            b = np.int64((ks[i] >> shift) & np.uint64(2047))
            at = count[b]
            count[b] = at + 1
            dst[at] = src[i]
            kd[at] = ks[i]
        src, dst, ks, kd = dst, src, kd, ks
        shift += np.uint64(11)
    return src


@njit(cache=True)
def _run_sort(order, lo, hi, R, G, C, tmp):
    """order[lo:hi] (одинаковые R) - по (G, C, номер): вставками, длинные - слиянием, а длинные с одинаковыми G -
    сначала по старшим битам C (хеши C случайны, и после этого почти всё на месте)"""
    if hi - lo > 32:
        same = True
        for k in range(lo + 1, hi):
            if G[order[k]] != G[order[lo]]:
                same = False
                break
        if same:
            bits = 5
            while (1 << bits) < hi - lo and bits < 16:
                bits += 1
            top = np.uint64(64 - bits)
            count = np.zeros((1 << bits) + 1, np.int64)
            for k in range(lo, hi):
                count[np.int64(C[order[k]] >> top) + 1] += 1
            for b in range(1 << bits):
                count[b + 1] += count[b]
            for k in range(lo, hi):
                x = order[k]
                b = np.int64(C[x] >> top)
                tmp[lo + count[b]] = x
                count[b] += 1
            for k in range(lo, hi):
                x = tmp[k]
                j = k - 1
                while j >= lo and _less(x, order[j], R, G, C):
                    order[j + 1] = order[j]
                    j -= 1
                order[j + 1] = x
            return
    run = 16
    for s in range(lo, hi, run):
        e = min(s + run, hi)
        for i in range(s + 1, e):
            x = order[i]
            j = i - 1
            while j >= s and _less(x, order[j], R, G, C):
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = x
    w = run
    while w < hi - lo:
        for a in range(lo, hi, 2 * w):
            mid = min(a + w, hi)
            b = min(a + 2 * w, hi)
            i, j, k = a, mid, a
            while i < mid and j < b:
                if _less(order[j], order[i], R, G, C):
                    tmp[k] = order[j]
                    j += 1
                else:
                    tmp[k] = order[i]
                    i += 1
                k += 1
            while i < mid:
                tmp[k] = order[i]
                i += 1
                k += 1
            while j < b:
                tmp[k] = order[j]
                j += 1
                k += 1
            for k in range(a, b):
                order[k] = tmp[k]
        w *= 2


@njit(cache=True)
def _sorted_to(order, q, done, cnt, R, G, C, tmp):
    """Порядок order верен до done; продлить его за позицию q (следующие одинаковые R упорядочиваются)"""
    while done <= q and done < cnt:
        e = done + 1
        r = R[order[done]]
        while e < cnt and R[order[e]] == r:
            e += 1
        if e - done > 1:
            _run_sort(order, done, e, R, G, C, tmp)
        done = e
    return done


@njit(cache=True)
def levels(S, LR, LC, RK, CK, row, Z, H, G, C, BACK, SX, SY, M, PEND, PK, PF, PFK, par, plen, tables, sieve,
           memo_keys, memo_vals, info, offs, valid, step, home_r, home_c, cell_r, cell_c, zob_blank, zone_of,
           rows, cols, cu, cd, cl, cr, far, fu, unit, pu, even, pull, cap, stall, generation, limit, reach,
           prefix_mode=0, goal_hashes=None, divert_depth=0, group_size=0, mob=0):
    """До len(plen) ходов лучевого поиска solver.beam (уровень - в первых info[SIZE] строках Z, H, G, C, BACK, SX, SY,
    M, PEND, PK, PF, PFK; расположения - в строках row таблиц S, LR, LC, RK, CK, но строка S потомка, кроме первого,
    заполняется, только когда у него самого будут потомки, а до того его расположение - строка PEND первого потомка
    с тремя заменами: в клетке BACK - его фишка PK, в его свободной клетке Z - свободная клетка, в свободной клетке
    первого потомка PF - фишка того PFK); родители и направления ходов - в par[ход], их число - в plen. Бывшие
    расположения - в таблицах tables двух поколений (нынешнее - info[CUR]) и их решете sieve (_maybe), новое
    поколение - каждые generation ходов, как в _CodeSet.level. Кончается, как solver.beam (кроме предела времени -
    его проверяет solver между вызовами): info[DONE] = 1. Ширина луча - limit, но не больше строк S
    (limit 0 - строк S). reach > 0 - расстояние фишки в оценке не больше reach (solver.beam(..., reach)).
    mob > 0 - штраф подвижности в ранге (solver.beam(..., mob), уже в ценах оценки)"""
    n = S.shape[1]
    width = S.shape[0]
    lim = width if limit <= 0 else min(limit, width)
    nu = np.uint64(n)
    blank = n - 1
    shift = np.uint64(info[SHIFT])
    v_pen, h_pen = cu + cd, cl + cr
    # Изменено ради скорости: рабочие массивы хода были на все строки S (width). У луча с шириной к сроку (reach,
    # ROUNDS_AUTO) строк S в десятки раз больше, чем расположений в уровне (reach на 30 x 30: 177 777 строк,
    # ширина около 6 тыс.), и каждый вызов обнулял и заново занимал десятки МБ. Здесь хватает размера уровня
    # в начале вызова (родители первого хода) и ширины lim: потомков не больше 4 на родителя, взятых - не больше lim
    room = max(info[SIZE], lim)
    big = 4 * room
    NP = np.empty(big, np.int64)
    ND = np.empty(big, np.int64)
    NZ = np.empty(big, np.int64)
    NJ = np.empty(big, np.int64)
    NK = np.empty(big, np.int64)
    NH = np.empty(big, np.int64)
    NG = np.empty(big, np.int64)
    NR = np.empty(big, np.int64)
    CF = np.empty(big, np.int64)
    NC = np.empty(big, np.uint64)
    mixed = np.empty(big, np.uint64)
    seen = np.empty(big, np.bool_)
    NSX = np.empty(big if pull != 0.0 else 0, np.int64)
    NSY = np.empty(big if pull != 0.0 else 0, np.int64)
    NM = np.empty(big if pull != 0.0 else 0, np.int64)
    idx = np.empty(big, np.int64)
    tmp = np.empty(big, np.int64)
    keys = np.empty(big, np.uint64)
    spare_keys = np.empty(big, np.uint64)
    count = np.empty(2049, np.int64)
    merged = np.empty(big, np.int64)
    sel = np.empty(room, np.int64)
    new_row = np.empty(room, np.int64)
    base = np.empty(room, np.int64)
    fj = np.empty(room, np.int64)
    fk = np.empty(room, np.int64)
    swap = np.full(6, -1, np.int64)
    first = np.full(room, -1, np.int64)
    used = np.zeros(width, np.bool_)    # по строкам S: занятая строка может быть любой из них
    zone_cnt = np.zeros(zone_of.max() + 1 if cap > 0 else 0, np.int64)
    tails = np.empty(max(rows, cols), np.int64)
    bits = 4
    while (1 << bits) < 2 * room:
        bits += 1
    level_keys = np.zeros(1 << bits, np.uint64)     # хеши, взятые на уровне: с отметкой уровня mark
    level_marks = np.zeros(1 << bits, np.int64)
    mark = 0
    memo_bits = 0
    while (1 << memo_bits) < len(memo_keys):
        memo_bits += 1
    memo_shift = np.uint64(64 - memo_bits)
    steps = 0
    for it in range(len(plen)):
        m = info[SIZE]
        if info[BEST_H] <= 0 or info[LEVEL] - info[BEST_LEVEL] > stall:
            info[DONE] = 1
            break
        if info[LEVEL] > 0 and info[LEVEL] % generation == 0:
            info[CUR] = 1 - info[CUR]
            tables[info[CUR], :] = 0
            sieve[info[CUR], :] = 0
        cur = info[CUR]
        cnt = 0
        for p in range(m):
            z = Z[p]
            for d in range(4):
                if valid[z, d]:
                    j = z + offs[d]
                    if j != BACK[p]:
                        NP[cnt] = p
                        ND[cnt] = d
                        cnt += 1
        if cnt == 0:
            info[DONE] = 1
            break
        for i in range(cnt):
            p, d = NP[i], ND[i]
            z = Z[p]
            j = z + offs[d]
            rp = row[p]
            sp = rp if PEND[p] < 0 else PEND[p]     # соседи свободной клетки не среди замен (PEND)
            k = np.int64(S[sp, j])
            NZ[i], NJ[i], NK[i] = z, j, k
            zJ, zZ = _zob(j, k, nu), _zob(z, k, nu)
            NC[i] = C[p] ^ zJ ^ zZ ^ zob_blank[z] ^ zob_blank[j]
            g = G[p] + step[d]
            NG[i] = g
            dJ = _dist(k, j, home_r, home_c, cell_r, cell_c, cu, cd, cl, cr, far, fu, unit, reach)
            dZ = _dist(k, z, home_r, home_c, cell_r, cell_c, cu, cd, cl, cr, far, fu, unit, reach)
            h = H[p] - dJ + dZ
            # порядок своих фишек меняется только в линии места фишки k, если k входит в неё или выходит: число
            # выходящих из неё - по хешу линии из памяти memo (место - по хешу, новая линия вытесняет прежнюю),
            # остальные линии считаются
            conf = -1
            line = -1
            if d < 2:
                if home_r[k] == cell_r[z] or home_r[k] == cell_r[j]:
                    line = home_r[k]
                    code = RK[rp, line] ^ (zZ if line == cell_r[z] else zJ)
            elif home_c[k] == cell_c[z] or home_c[k] == cell_c[j]:
                line = home_c[k]
                code = CK[rp, line] ^ (zZ if line == cell_c[z] else zJ)
            if line >= 0:
                key = _mix(code)
                at = np.int64(key >> memo_shift)
                if key == 0:    # в линии нет своих фишек
                    conf = 0
                elif memo_keys[at] == key:
                    conf = np.int64(memo_vals[at])
                else:
                    put = k if (line == cell_r[z] if d < 2 else line == cell_c[z]) else blank
                    if PEND[p] >= 0:
                        swap[0], swap[1], swap[2], swap[3], swap[4], swap[5] = BACK[p], PK[p], z, blank, PF[p], PFK[p]
                    else:
                        swap[0], swap[2], swap[4] = -1, -1, -1
                    if d < 2:
                        conf = _out_of_line(S, sp, line * cols, 1, cols, line, cell_c[z], put, home_r, home_c,
                                            tails, blank, swap)
                    else:
                        conf = _out_of_line(S, sp, line, cols, rows, line, cell_r[z], put, home_c, home_r,
                                            tails, blank, swap)
                    memo_keys[at] = key
                    memo_vals[at] = conf
                if d < 2:
                    h += v_pen * (conf - LR[rp, line])
                else:
                    h += h_pen * (conf - LC[rp, line])
            NH[i] = h
            CF[i] = conf
            rank = h + g if even else h
            if pull != 0.0:
                wb = 1 if dJ > 0 else 0
                wa = 1 if dZ > 0 else 0
                sx = SX[p] + wa * cell_c[z] - wb * cell_c[j]
                sy = SY[p] + wa * cell_r[z] - wb * cell_r[j]
                mm = M[p] + wa - wb
                off = (abs(cell_c[j] * mm - sx) + abs(cell_r[j] * mm - sy)) / max(mm, 1)
                rank += np.int64(np.rint(pu * off))
                NSX[i], NSY[i], NM[i] = sx, sy, mm
            if mob > 0:
                # подвижность (solver.beam(..., mob)): есть ли у новой свободной клетки j соседняя фишка, кроме
                # только что сдвинутой (в клетке z: ход назад), которая ходом в j приближается к месту. Строка sp -
                # расположение без замен PEND, поэтому фишки в клетках замен PF и BACK берутся из PFK и PK
                good = False
                for d2 in range(4):
                    if valid[j, d2]:
                        q = j + offs[d2]
                        if q != z:
                            if PEND[p] >= 0 and q == PF[p]:
                                t = PFK[p]
                            elif PEND[p] >= 0 and q == BACK[p]:
                                t = PK[p]
                            else:
                                t = np.int64(S[sp, q])
                            if t != blank and (_dist(t, j, home_r, home_c, cell_r, cell_c, cu, cd, cl, cr, far, fu,
                                                     unit, reach)
                                               < _dist(t, q, home_r, home_c, cell_r, cell_c, cu, cd, cl, cr, far, fu,
                                                       unit, reach)):
                                good = True
                                break
                if not good:
                    rank += mob
            NR[i] = rank
        # бывшие расположения - заранее, все подряд (так обращения к большой таблице идут не по одному)
        for i in range(cnt):
            mixed[i] = _mix(NC[i])
        for i in range(cnt):
            key = mixed[i]
            seen[i] = ((_maybe(sieve, cur, key) and _contains(tables, cur, shift, key))
                       or (_maybe(sieve, 1 - cur, key) and _contains(tables, 1 - cur, shift, key)))
        # порядок по (NR, NG, NC, номер), как np.lexsort((NC, NG, NR)): по NR - сразу, одинаковые NR - по мере
        # надобности (до done). Отбор по порядку от лучших: ещё не бывшие и не взятые на этом уровне расположения,
        # с разнообразием - не больше cap в зоне
        order = _by_rank(NR, cnt, idx, tmp, keys, spare_keys, count)
        done = 0
        taken = 0
        mark += 1
        if cap > 0:
            for q in range(cnt):
                if taken == lim:
                    break
                if q >= done:   # сразу на 64 вперёд: вызов функции с массивами недёшев
                    done = _sorted_to(order, q + 64, done, cnt, NR, NG, NC, merged)
                i = order[q]
                if seen[i]:
                    continue
                zn = zone_of[NJ[i]]
                if zone_cnt[zn] >= cap:
                    continue
                if _taken(level_keys, level_marks, mark, mixed[i]):
                    continue
                zone_cnt[zn] += 1
                sel[taken] = i
                taken += 1
            for s in range(taken):
                zone_cnt[zone_of[NJ[sel[s]]]] = 0
        else:
            head = cnt
            spare = lim + lim // 16 + 16
            if cnt > 2 * spare:
                gmax, rmax = NG[0], NR[0]
                for i in range(1, cnt):
                    gmax = max(gmax, NG[i])
                    rmax = max(rmax, NR[i])
                if rmax <= 0 or rmax <= ((1 << 62) - gmax - 1) // (gmax + 1):
                    # лучшие с запасом (не больше spare-го по rank * (gmax + 1) + NG) - отдельная часть
                    done = _sorted_to(order, spare, done, cnt, NR, NG, NC, merged)
                    a = order[spare]
                    head = spare + 1
                    while head < cnt and NR[order[head]] == NR[a] and NG[order[head]] == NG[a]:
                        head += 1
            q = 0
            while taken < lim and q < cnt:
                end = min(q + lim - taken + 16, head if q < head else cnt)
                while q < end and taken < lim:
                    if q >= done:
                        done = _sorted_to(order, q + 64, done, cnt, NR, NG, NC, merged)
                    i = order[q]
                    q += 1
                    if seen[i]:
                        continue
                    if _taken(level_keys, level_marks, mark, mixed[i]):
                        continue
                    sel[taken] = i
                    taken += 1
                q = end
        if info[LEVEL] + 1 == divert_depth:
            # Метки уровня уже содержат штатный луч. Добираем следующий отдельный набор по тому же порядку.
            taken = 0
            for q in range(cnt):
                if taken == min(lim, group_size):
                    break
                if q >= done:
                    done = _sorted_to(order, q + 64, done, cnt, NR, NG, NC, merged)
                i = order[q]
                if seen[i]:
                    continue
                zone = zone_of[NJ[i]] if cap else 0
                if cap and zone_cnt[zone] >= cap:
                    continue
                if _taken(level_keys, level_marks, mark, mixed[i]):
                    continue
                sel[taken] = i
                taken += 1
                if cap:
                    zone_cnt[zone] += 1
            if taken:
                info[BEST_H] = np.iinfo(np.int64).max
            if cap:
                for s in range(taken):
                    zone_cnt[zone_of[NJ[sel[s]]]] = 0
        _settle(tables, sieve, cur, shift, mixed, sel, taken)
        if taken == 0:
            info[DONE] = 1
            break
        # первый потомок расположения берёт его строку (строка S отложенного расположения - сначала заполняется),
        # остальные - копии LR, LC, RK, CK в свободных строках, а S - отложенная (PEND): строка первого потомка
        for s in range(taken):
            p = NP[sel[s]]
            if first[p] < 0:
                first[p] = s
                new_row[s] = row[p]
                used[row[p]] = True
                if PEND[p] >= 0:
                    S[row[p]] = S[PEND[p]]
                    S[row[p], BACK[p]] = PK[p]
                    S[row[p], Z[p]] = blank
                    S[row[p], PF[p]] = PFK[p]
            else:
                new_row[s] = -1
        free = 0
        for s in range(taken):
            f = first[NP[sel[s]]]
            if f == s:
                base[s] = -1
                continue
            while used[free]:
                free += 1
            src = row[NP[sel[s]]]
            LR[free] = LR[src]
            LC[free] = LC[src]
            RK[free] = RK[src]
            CK[free] = CK[src]
            new_row[s] = free
            free += 1
            base[s] = new_row[f]
            fj[s], fk[s] = NJ[sel[f]], NK[sel[f]]
        for p in range(m):
            first[p] = -1
        # Изменено ради скорости (как room выше): вместо обнуления всех строк S - только занятых первыми потомками
        for s in range(taken):
            if base[s] < 0:
                used[new_row[s]] = False
        for s in range(taken):
            i = sel[s]
            rw = new_row[s]
            k, z, j = NK[i], NZ[i], NJ[i]
            if base[s] < 0:
                S[rw, z] = k
                S[rw, j] = blank
            PEND[s], PK[s], PF[s], PFK[s] = base[s], k, fj[s], fk[s]
            r, c = home_r[k], home_c[k]
            if CF[i] >= 0:
                if ND[i] < 2:
                    LR[rw, r] = CF[i]
                else:
                    LC[rw, c] = CF[i]
            # фишка k ушла из клетки j и встала в клетку z: хеши линий её места, если она была или стала в них
            zJ, zZ = _zob(j, k, nu), _zob(z, k, nu)
            if cell_r[j] == r:
                RK[rw, r] ^= zJ
            if cell_r[z] == r:
                RK[rw, r] ^= zZ
            if cell_c[j] == c:
                CK[rw, c] ^= zJ
            if cell_c[z] == c:
                CK[rw, c] ^= zZ
            Z[s], BACK[s], H[s], G[s], C[s] = j, z, NH[i], NG[i], NC[i]
            if pull != 0.0:
                SX[s], SY[s], M[s] = NSX[i], NSY[i], NM[i]
            row[s] = rw
            link = np.uint32((NP[i] << 2) | ND[i])
            if prefix_mode:
                # Метка передаётся вместе с уже сохранённым родителем, без второй копии уровня.
                link = _mark_edge(link, k, j, z, cols, prefix_mode)
                if goal_hashes is not None and len(goal_hashes):
                    link = _mark_goal(link, NC[i], z, j, n, cols, goal_hashes)
            par[it, s] = link
        plen[it] = taken
        info[SIZE] = taken
        info[LEVEL] += 1
        b = 0
        if pull != 0.0:
            for s in range(1, taken):
                if H[s] < H[b] or (H[s] == H[b] and G[s] < G[b]):
                    b = s
        if H[b] < info[BEST_H] or (H[b] == info[BEST_H] and G[b] < info[BEST_G]):
            info[BEST_H], info[BEST_G], info[BEST_LEVEL], info[BEST_I] = H[b], G[b], info[LEVEL], b
        steps += 1
    info[STEPS] = steps
