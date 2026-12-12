"""Шаги лучевого поиска solver.beam на видеокарте (numba.cuda + CuPy): те же ходы, что у fastbeam.levels, а уровень
луча обрабатывается тысячами потоков сразу, так что луч может быть в разы шире за то же время.

Расположения уровня - в строках row таблицы S на видеокарте. Первый выбранный потомок расположения берёт его строку,
остальные - копии в свободных строках (в fastbeam копия откладывается, пока у потомка не будет своих потомков,
здесь копируется сразу: память видеокарты в разы быстрее). Порядок отбора тот же: по (оценка, стоимость, хеш, номер
кандидата), из одинаковых расположений - первое, уже бывшие (в таблицах двух поколений, как в fastbeam) пропускаются,
с разнообразием действует квота зоны. При равенстве ключей сохраняется порядок родителей и направлений fastbeam.
Массивы одного вида собраны в таблицы (кандидаты - CI, CU, CB, уровень - SI, SC): каждый массив в аргументах ядра
стоит numba нескольких микросекунд на запуск.

Видеокарта нужна с CUDA, пакеты: pip install numba-cuda[cu12] cupy-cuda12x. Без них available() - False, и solver
ищет на процессоре. Для проверки без видеокарты: NUMBA_ENABLE_CUDASIM=1 - ядра идут в симуляторе numba на процессоре
(медленно, только малые поля), вместо CuPy - numpy"""
import ctypes
import math
import sys
import numpy as np
from numba import config, cuda

import beamprefix

try:
    from cuda.bindings import driver as _driver     # прямой запуск ядер (_Launcher), ставится с numba-cuda[cu12]
except ImportError:
    _driver = None

_mark_edge = cuda.jit(device=True, inline=True)(beamprefix.mark_edge)
_mark_goal = cuda.jit(device=True, inline=True)(beamprefix.mark_goal)

config.DISABLE_PERFORMANCE_WARNINGS = 1

SIM = bool(config.ENABLE_CUDASIM)
if SIM:
    xp = np
else:
    try:
        import cupy as xp
    except ImportError:
        xp = None

_M1, _A1, _M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0x632BE59BD9B4E019), np.uint64(0xBF58476D1CE4E5B9)
_X1, _X2, _S33 = np.uint64(0xFF51AFD7ED558CCD), np.uint64(0xC4CEB9FE1A85EC53), np.uint64(33)
_LOW8 = np.uint64(0xFF)
_HIGH56 = np.uint64(0xFFFFFFFFFFFFFF00)
# поля info: размер уровня, сделано ходов, лучшие (оценка, стоимость, номер хода, номер в уровне), нынешнее поколение
# множества бывших расположений, поиск кончился, ходов за вызов run, взято на уровне, взятых с копией строки,
# ширина луча сейчас (не больше той, на которую отведена память; Beam.set_limit)
SIZE, LEVEL, BEST_H, BEST_G, BEST_LEVEL, BEST_I, CUR, DONE, STEPS, TAKEN, NCOPY, LIMIT = range(12)
INFO = 12
# числа prm: строк, столбцов, цены вверх, вниз, влево, вправо, самый дешёвый ход, even, сдвиг до места в таблице
# бывших расположений, сдвиг до места в памяти линий, есть pull, свободная клетка, зарезервированный слот 12,
# смещения соседних клеток (4), цены ходов свободной клетки по направлениям (4), клеток, расстояние фишки в оценке
# не больше (0 - без этого, solver.beam(..., reach))
(P_ROWS, P_COLS, P_CU, P_CD, P_CL, P_CR, P_UNIT, P_EVEN, P_SHIFT, P_MEMO_SHIFT, P_PULL, P_BLANK, P_OFFS,
 P_STEP, P_N, P_REACH) = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 21, 22
P_PREFIX = 23
PRM = 24
# строки geo: место фишки (строка, столбец; у свободной клетки -1), клетка (строка, столбец), зона клетки
G_HOME_R, G_HOME_C, G_CELL_R, G_CELL_C, G_ZONE = range(5)
# строки CI (кандидаты, int64): ссылка родитель * 4 + направление, соседняя клетка, фишка, оценка, стоимость, ранг, сколько
# выходят из линии (-1 - не считалось), суммы для pull, годится (по порядку отбора), зона (по порядку), сумма годных,
# порядок отбора, порядок по зонам, промежуточный порядок
(C_LINK, C_J, C_K, C_H, C_G, C_R, C_CF, C_SX, C_SY, C_M, C_OK, C_ZK, C_CUM, C_ORD, C_BYZ, C_O1) = range(16)
NCI = 16
U_C, U_MIX = range(2)       # строки CU (uint64): хеш расположения, перемешанный хеш
B_FLAG, B_KEEP = range(2)   # строки CB (int8): 0 - хода нет, 1 - новое расположение, 2 - бывшее; первое из одинаковых
# Направление обратного хода позволяет сразу перечислить три остальных в прежнем порядке.
S_Z, S_REVERSE, S_H, S_G, S_SX, S_SY, S_M, S_ROW = range(8)
NSI = 8
# строки WI (по взятым потомкам и строкам S): взятый кандидат, первый потомок расположения, строка занята, нужна
# копия строки, свободные строки, потомки с копией строки (подряд), строка потомка, ссылка родитель * 4 + направление
W_SEL, W_FIRST, W_USED, W_COPY, W_FREE, W_CL, W_NEW_ROW, W_LINK = range(8)
NWI = 8
MAXLINE = 128       # самая длинная линия (строка или столбец) поля
MEMO_BITS = 20      # память числа выходящих из линии фишек: 2^20 мест (8 МБ, в кэше видеокарты)
BIG = np.iinfo(np.int64).max
SMALL = np.iinfo(np.int64).min
_ALL64 = np.uint64(0xFFFFFFFFFFFFFFFF)
RANGE_BLOCKS = 128      # мест для разброса рангов и стоимостей по блокам k_rank_range (в симуляторе блоков - 4)
ZONE_SEGMENT = 1024
ZONE_BINS = 2048
TPB = 16 if SIM else 256    # потоков в блоке (симулятор заводит поток Python на каждый)
BEST_TPB = 16 if SIM else 1024
COPY_BLOCKS = 4 if SIM else 4096    # блоков по потомкам у копии строк
if not SIM and xp is not None:
    from cupy.cuda import thrust


def _blocking_sync():
    """Ожидание видеокарты без занятого ядра процессора: поток засыпает до конца её работы
    (CU_CTX_SCHED_BLOCKING_SYNC), а не опрашивает её в цикле. Без этого процесс поиска на видеокарте всё время держит
    ядро (на ПК: 679 с процессора за 772 с поиска), и процессы на процессоре идут медленнее (88 x 88: первый поиск
    по скорости получил 91% времени процессора вместо 99,6%). Флаг - у основного контекста видеокарты (его берут
    и numba, и CuPy), ставится до первой работы с ней"""
    global _blocking_done
    if _blocking_done or SIM or xp is None:
        return
    _blocking_done = True
    try:
        from cuda.bindings import driver as cd     # (numba-cuda[cu12] ставит cuda-bindings)
        cd.cuInit(0)
        err, dev = cd.cuDeviceGet(xp.cuda.runtime.getDevice())
        if err == cd.CUresult.CUDA_SUCCESS:
            cd.cuDevicePrimaryCtxSetFlags(dev, cd.CUctx_flags.CU_CTX_SCHED_BLOCKING_SYNC)
    except Exception:
        pass    # нет cuda-bindings: ждать, как без флага


_blocking_done = False


def _limit_memory():
    """Ограничивает кэш памяти CuPy выделенной памятью видеокарты: сверх неё выделение даёт OutOfMemoryError,
    и вариант пропускается, как в OpenCL (openclbeam не выделяет больше global_mem_size), а не идёт медленно через
    ОЗУ. Без предела драйвер NVIDIA в Windows подкачивает лишнее в ОЗУ (Sysmem Fallback): на MX350 с 2 ГБ поиск
    cross72 занял 9,7 ГБ, и задачам процессора не хватило памяти даже на 26 МиБ. Упираясь в предел, CuPy сначала сам
    очищает кэш освобождённых блоков. Один раз в процессе, до первого выделения луча"""
    global _limited
    if _limited or SIM or xp is None:
        return
    _limited = True
    xp.get_default_memory_pool().set_limit(size=xp.cuda.Device().mem_info[1])


_limited = False


def available():
    """Можно ли искать на видеокарте"""
    if SIM:
        return True
    if xp is None:
        return False
    try:
        return cuda.is_available()
    except Exception:
        return False


def memory_bytes():
    """Объём памяти видеокарты в байтах - тот же, что предел кэша CuPy (_limit_memory); по нему solver сужает луч,
    который не помещается (_gpu_fit_width). В симуляторе и без CuPy - None. Флаг ожидания без занятого ядра
    (_blocking_sync) ставится до первого обращения к контексту, как при создании луча"""
    if SIM or xp is None:
        return None
    _blocking_sync()
    return int(xp.cuda.Device().mem_info[1])


def release():
    """Возвращает драйверу свободные блоки кэша памяти CuPy (после ошибки видеокарты, solver._release_gpu).
    Занятые массивы не трогаются. В симуляторе кэша нет. Возвращает список ошибок освобождения блоков.
    Когда ОЗУ занято подкачкой видеопамяти (Windows, Sysmem Fallback), драйвер отказывает в освобождении каждого
    блока, а CuPy сообщает об этом из деструктора полной трассировкой на блок: на MX350 - сотни строк. Здесь
    отказы собираются в список, а сообщить о них коротко - дело вызывающего."""
    failures = []
    if xp is None or xp is np:
        return failures
    # Деструктор Cython печатает ошибку через sys.excepthook и затем передаёт её в sys.unraisablehook,
    # деструктор Python (__del__) - только в sys.unraisablehook. Обработчики подменяются лишь на время освобождения.
    hooks = sys.excepthook, sys.unraisablehook
    sys.excepthook = lambda kind, value, traceback: None
    sys.unraisablehook = lambda unraisable: failures.append(unraisable.exc_value)
    try:
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()
    finally:
        sys.excepthook, sys.unraisablehook = hooks
    return failures


@cuda.jit(device=True, inline=True)
def _zob(q, t, nu):
    return ((np.uint64(q) * nu + np.uint64(t)) * _M1 + _A1) * _M2


@cuda.jit(device=True, inline=True)
def _mix(c):
    k = c ^ (c >> _S33)
    k *= _X1
    k ^= k >> _S33
    k *= _X2
    return k ^ (k >> _S33)


@cuda.jit(device=True, inline=True)
def _rint(v):
    """np.rint: до ближайшего целого, половина - к чётному"""
    r = math.floor(v)
    f = v - r
    if f > 0.5 or (f == 0.5 and r % 2 != 0):
        r += 1.0
    return np.int64(r)


@cuda.jit(device=True, inline=True)
def _dist(k, q, geo, cu, cd, cl, cr, far, fu, unit, reach):
    dr = geo[G_HOME_R, k] - geo[G_CELL_R, q]
    dc = geo[G_HOME_C, k] - geo[G_CELL_C, q]
    d = (dr * cd if dr > 0 else -dr * cu) + (dc * cr if dc > 0 else -dc * cl)
    if reach > 0:
        if d > reach:
            d = reach
    elif far != 0.0:
        x = d / unit
        d += _rint(fu * (x * x))
    return d


@cuda.jit(device=True, inline=True)
def _contains(tables, g, shift, key):
    mask = tables.shape[1] - 1
    i = np.int64(key >> shift)
    while True:
        t = tables[g, i]
        if t == key:
            return True
        if t == 0:
            return False
        i = (i + 1) & mask


@cuda.jit(device=True)
def _out_of_line(S, rp, base, stride, length, line, pos, put, geo, g_line, g_pos, blank):
    """Сколько своих фишек выйдут из линии (fastbeam._out_of_line): на позиции pos - put"""
    tails = cuda.local.array(MAXLINE, np.int32)
    own = 0
    size = 0
    for x in range(length):
        if x == pos:
            t = put
        else:
            t = np.int64(S[rp, base + x * stride])
        if t != blank and geo[g_line, t] == line:
            own += 1
            v = geo[g_pos, t]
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


@cuda.jit(cache=not SIM)
def k_begin(info, stall, generation):
    """Начало хода: поиск кончился (как в fastbeam.levels) или новое поколение бывших расположений"""
    if cuda.grid(1) != 0 or info[DONE] != 0:
        return
    if info[BEST_H] <= 0 or info[LEVEL] - info[BEST_LEVEL] > stall:
        info[DONE] = 1
        return
    if info[LEVEL] > 0 and info[LEVEL] % generation == 0:
        info[CUR] = 1 - info[CUR]


@cuda.jit(cache=not SIM)
def k_expand(S, LR, LC, RK, CK, SI, SC, tables, memo, info, valid, geo, zob_blank, prm, fprm, CI, CU, CB, n):
    """Оценивает слот t из n; после корня три слота на родителя сохраняют порядок допустимых направлений."""
    t = cuda.grid(1)
    if t >= n:
        return
    CI[C_R, t] = BIG
    CI[C_G, t] = BIG
    CU[U_C, t] = np.uint64(0)
    CB[B_FLAG, t] = 0
    root = info[LEVEL] == 0
    p = 0 if root else t // 3
    if info[DONE] != 0 or p >= info[SIZE]:
        return
    d = t if root else t % 3
    if not root and d >= SI[S_REVERSE, p]:
        d += 1
    z = SI[S_Z, p]
    if valid[z, d] == 0:
        return
    j = z + prm[P_OFFS + d]
    rows, cols = prm[P_ROWS], prm[P_COLS]
    cu, cd, cl, cr, unit = prm[P_CU], prm[P_CD], prm[P_CL], prm[P_CR], prm[P_UNIT]
    blank = prm[P_BLANK]
    far, fu, pu = fprm[0], fprm[1], fprm[2]
    nu = np.uint64(prm[P_N])
    rp = SI[S_ROW, p]
    k = np.int64(S[rp, j])
    CI[C_LINK, t], CI[C_J, t], CI[C_K, t] = (p << 2) | d, j, k
    zJ = _zob(j, k, nu)
    zZ = _zob(z, k, nu)
    nc = SC[p] ^ zJ ^ zZ ^ zob_blank[z] ^ zob_blank[j]
    CU[U_C, t] = nc
    g = SI[S_G, p] + prm[P_STEP + d]
    CI[C_G, t] = g
    reach = prm[P_REACH]
    dJ = _dist(k, j, geo, cu, cd, cl, cr, far, fu, unit, reach)
    dZ = _dist(k, z, geo, cu, cd, cl, cr, far, fu, unit, reach)
    h = SI[S_H, p] - dJ + dZ
    hr, hc = geo[G_HOME_R, k], geo[G_HOME_C, k]
    zr, zc = geo[G_CELL_R, z], geo[G_CELL_C, z]
    jr, jc = geo[G_CELL_R, j], geo[G_CELL_C, j]
    conf = -1
    line = -1
    code = np.uint64(0)
    if d < 2:
        if hr == zr or hr == jr:
            line = hr
            code = RK[rp, line] ^ (zZ if line == zr else zJ)
    elif hc == zc or hc == jc:
        line = hc
        code = CK[rp, line] ^ (zZ if line == zc else zJ)
    if line >= 0:
        key = _mix(code)
        if key == 0:
            conf = 0
        else:
            at = np.int64(key >> np.uint64(prm[P_MEMO_SHIFT]))
            e = memo[at]
            if e != 0 and (e & _HIGH56) == (key & _HIGH56):
                conf = np.int64(e & _LOW8)
            else:
                if d < 2:
                    put = k if line == zr else blank
                    conf = _out_of_line(S, rp, line * cols, 1, cols, line, zc, put, geo, G_HOME_R, G_HOME_C, blank)
                else:
                    put = k if line == zc else blank
                    conf = _out_of_line(S, rp, line, cols, rows, line, zr, put, geo, G_HOME_C, G_HOME_R, blank)
                memo[at] = (key & _HIGH56) | np.uint64(conf)
        if d < 2:
            h += (cu + cd) * (conf - LR[rp, line])
        else:
            h += (cl + cr) * (conf - LC[rp, line])
    CI[C_H, t] = h
    CI[C_CF, t] = conf
    rank = h + g if prm[P_EVEN] != 0 else h
    if prm[P_PULL] != 0:
        wb = 1 if dJ > 0 else 0
        wa = 1 if dZ > 0 else 0
        sx = SI[S_SX, p] + wa * zc - wb * jc
        sy = SI[S_SY, p] + wa * zr - wb * jr
        mm = SI[S_M, p] + wa - wb
        off = (abs(jc * mm - sx) + abs(jr * mm - sy)) / max(mm, 1)
        rank += _rint(pu * off)
        CI[C_SX, t], CI[C_SY, t], CI[C_M, t] = sx, sy, mm
    CI[C_R, t] = rank
    key = _mix(nc)
    CU[U_MIX, t] = key
    shift = np.uint64(prm[P_SHIFT])
    cur = info[CUR]
    CB[B_FLAG, t] = 2 if _contains(tables, cur, shift, key) or _contains(tables, 1 - cur, shift, key) else 1


@cuda.jit(cache=not SIM)
def k_copy_key(src, dst, n):
    i = cuda.grid(1)
    if i < n:
        dst[i] = src[i]


@cuda.jit(cache=not SIM)
def k_gather(src, order, dst, n):
    """Ключи сортировки в порядке order (первые n)"""
    i = cuda.grid(1)
    if i < n:
        dst[i] = src[order[i]]


@cuda.jit(cache=not SIM)
def k_compose(order, idx, out, n):
    """Порядок order, переставленный сортировкой (idx; первые n)"""
    i = cuda.grid(1)
    if i < n:
        out[i] = order[idx[i]]


@cuda.jit(cache=not SIM)
def k_group_first(order, CU, CB, n):
    """order - по (хеш, стоимость, номер): первый из одинаковых хешей - лучший из одинаковых расположений"""
    i = cuda.grid(1)
    if i < n:
        c = order[i]
        CB[B_KEEP, c] = 1 if i == 0 or CU[U_C, c] != CU[U_C, order[i - 1]] else 0


@cuda.jit(cache=not SIM)
def k_group_min(order, CI, CU, CB, n):
    """order - по (хеш, номер): из новых кандидатов с одинаковым хешем годится (B_KEEP) тот, у кого наименьшие
    (стоимость, номер), - как первый по (хеш, стоимость, номер) у k_group_first. Одинаковые расположения - соседи
    в order, и их обычно нет или единицы. У кандидатов без хода и бывших B_KEEP не читается (k_ok, k_divert)"""
    i = cuda.grid(1)
    if i >= n:
        return
    c = order[i]
    if CB[B_FLAG, c] != 1:
        CB[B_KEEP, c] = 0
        return
    h, g = CU[U_C, c], CI[C_G, c]
    keep = 1
    j = i - 1
    while keep and j >= 0 and CU[U_C, order[j]] == h:
        o = order[j]
        if CB[B_FLAG, o] == 1 and (CI[C_G, o] < g or (CI[C_G, o] == g and o < c)):
            keep = 0
        j -= 1
    j = i + 1
    while keep and j < n and CU[U_C, order[j]] == h:
        o = order[j]
        if CB[B_FLAG, o] == 1 and (CI[C_G, o] < g or (CI[C_G, o] == g and o < c)):
            keep = 0
        j += 1
    CB[B_KEEP, c] = keep


@cuda.jit(cache=not SIM)
def k_rank_range(CI, CB, RNG, n):
    """Наименьшие и наибольшие ранг и стоимость новых кандидатов (B_FLAG = 1) из первых n - по блокам в RNG[:, блок]
    (ранг: строки 0 и 1, стоимость: 2 и 3; без новых - BIG и SMALL)"""
    tid = cuda.threadIdx.x
    rlo = cuda.shared.array(1024, np.int64)
    rhi = cuda.shared.array(1024, np.int64)
    glo = cuda.shared.array(1024, np.int64)
    ghi = cuda.shared.array(1024, np.int64)
    a, b, c, d = BIG, SMALL, BIG, SMALL
    i = cuda.grid(1)
    while i < n:
        if CB[B_FLAG, i] == 1:
            r, g = CI[C_R, i], CI[C_G, i]
            a, b, c, d = min(a, r), max(b, r), min(c, g), max(d, g)
        i += cuda.gridsize(1)
    rlo[tid], rhi[tid], glo[tid], ghi[tid] = a, b, c, d
    cuda.syncthreads()
    w = cuda.blockDim.x // 2
    while w > 0:
        if tid < w:
            rlo[tid], rhi[tid] = min(rlo[tid], rlo[tid + w]), max(rhi[tid], rhi[tid + w])
            glo[tid], ghi[tid] = min(glo[tid], glo[tid + w]), max(ghi[tid], ghi[tid + w])
        cuda.syncthreads()
        w >>= 1
    if tid == 0:
        k = cuda.blockIdx.x
        RNG[0, k], RNG[1, k], RNG[2, k], RNG[3, k] = rlo[0], rhi[0], glo[0], ghi[0]


@cuda.jit(cache=not SIM)
def k_rank_key(order, CI, CB, keys, n, rmin, gmin, rshift):
    """Ключ сортировки места p в order: (ранг - rmin, стоимость - gmin) в одном числе (Beam._rank_cost_order);
    у кандидатов без хода и бывших - наибольший"""
    p = cuda.grid(1)
    if p < n:
        c = order[p]
        if CB[B_FLAG, c] == 1:
            keys[p] = (np.uint64(CI[C_R, c] - rmin) << np.uint64(rshift)) | np.uint64(CI[C_G, c] - gmin)
        else:
            keys[p] = _ALL64


@cuda.jit(cache=not SIM)
def k_ok(order, CI, CB, geo, n):
    """CI[C_OK, i] - i-й по порядку отбора кандидат годится: ход есть, расположение не бывшее и первое
    из одинаковых; CI[C_ZK, i] - зона годного кандидата (свободной клетки после хода)"""
    i = cuda.grid(1)
    if i < n:
        c = order[i]
        ok = CB[B_FLAG, c] == 1 and CB[B_KEEP, c] != 0
        CI[C_OK, i] = 1 if ok else 0
        CI[C_ZK, i] = geo[G_ZONE, CI[C_J, c]] if ok else BIG


@cuda.jit(cache=not SIM)
def k_zone_hist(CI, hist, n):
    """Считает годные места по зонам в каждом последовательном отрезке уже упорядоченного уровня."""
    counts = cuda.shared.array(ZONE_BINS, np.int32)
    lane, segment = cuda.threadIdx.x, cuda.blockIdx.x
    for z in range(lane, hist.shape[1], cuda.blockDim.x):
        counts[z] = 0
    cuda.syncthreads()
    start = segment * ZONE_SEGMENT
    for i in range(start + lane, min(start + ZONE_SEGMENT, n), cuda.blockDim.x):
        z = CI[C_ZK, i]
        if z != BIG:
            cuda.atomic.add(counts, z, 1)
    cuda.syncthreads()
    for z in range(lane, hist.shape[1], cuda.blockDim.x):
        hist[segment, z] = counts[z]


@cuda.jit(cache=not SIM)
def k_zone_allow(hist, segments, cap):
    """Пишет для каждой зоны число разрешённых мест отрезка, −1 означает весь отрезок."""
    z = cuda.grid(1)
    if z < hist.shape[1]:
        left = cap
        for segment in range(segments):
            count = hist[segment, z]
            hist[segment, z] = -1 if count <= left else left
            left = max(0, left - count)


@cuda.jit(cache=not SIM)
def k_zone_filter(CI, hist, n):
    """В отрезке, где заканчивается квота, оставляет первые годные места зоны в исходном порядке. Места идут частями
    по числу потоков блока: сколько мест зоны было в прошлых частях - в counts, внутри части - перебором. Прежде
    каждое место перебирало все прошлые места отрезка (квадратичная работа: 103-125 мкс за ход на axes15 и in90)"""
    zones = cuda.shared.array(ZONE_SEGMENT, np.int32)
    counts = cuda.shared.array(ZONE_BINS, np.int32)
    lane, segment, T = cuda.threadIdx.x, cuda.blockIdx.x, cuda.blockDim.x
    start = segment * ZONE_SEGMENT
    length = min(ZONE_SEGMENT, n - start)
    for pos in range(lane, length, T):
        z = CI[C_ZK, start + pos]
        zones[pos] = -1 if z == BIG else z
    for z in range(lane, hist.shape[1], T):
        counts[z] = 0
    cuda.syncthreads()
    for first in range(0, length, T):
        pos = first + lane
        z = zones[pos] if pos < length else -1
        left = hist[segment, z] if z >= 0 else -1
        mine = 0       # у последнего места зоны в части - сколько их в части (иначе 0)
        if left > 0:
            before = counts[z]
            mine = 1
            for j in range(first, min(first + T, length)):
                if zones[j] == z:
                    if j < pos:
                        before += 1
                        mine += 1
                    elif j > pos:
                        mine = 0
                        break
            if before >= left:
                CI[C_OK, start + pos] = 0
        elif left == 0:
            CI[C_OK, start + pos] = 0
        cuda.syncthreads()
        if mine:
            counts[z] += mine
        cuda.syncthreads()


@cuda.jit(cache=not SIM)
def k_zone_start(by_zone, CI, zstart, n):
    """by_zone - по зонам годных кандидатов (в зоне - по порядку отбора): начало каждой зоны"""
    j = cuda.grid(1)
    if j < n:
        z = CI[C_ZK, by_zone[j]]
        if z != BIG and (j == 0 or CI[C_ZK, by_zone[j - 1]] != z):
            zstart[z] = j


@cuda.jit(cache=not SIM)
def k_zone_cap(by_zone, CI, zstart, cap, n):
    """В каждой зоне - первые cap годных по порядку отбора"""
    j = cuda.grid(1)
    if j < n:
        i = by_zone[j]
        z = CI[C_ZK, i]
        if z != BIG and j - zstart[z] >= cap:
            CI[C_OK, i] = 0


@cuda.jit(cache=not SIM)
def k_select(order, CI, WI, info, n):
    """Первые info[LIMIT] годных по порядку (из n кандидатов) - в WI[W_SEL]; сколько взято - info[TAKEN]; ничего -
    поиск кончился. Заодно - чистые W_FIRST, W_USED для k_settle и k_used (потоков - не меньше строк WI)"""
    i = cuda.grid(1)
    width = info[LIMIT]
    if i < WI.shape[1]:
        WI[W_FIRST, i] = BIG
        WI[W_USED, i] = 0
    if i >= n:
        return
    cum = CI[C_CUM, i]
    if CI[C_OK, i] != 0 and cum <= width:
        WI[W_SEL, cum - 1] = order[i]
        WI[W_LINK, cum - 1] = CI[C_LINK, order[i]]
    if i == n - 1:
        taken = min(cum, width)
        info[TAKEN] = taken
        if taken == 0:
            info[DONE] = 1


@cuda.jit(cache=not SIM)
def k_divert(order, CI, CB, WI, info, cap, group_size, n):
    """Один раз после штатного отбора записывает первые уникальные отсечённые пути с отдельной квотой."""
    if cuda.grid(1) != 0 or info[DONE]:
        return
    taken = 0
    for pos in range(n):
        i = order[pos]
        if CB[B_FLAG, i] != 1 or not CB[B_KEEP, i] or (CI[C_OK, pos] and CI[C_CUM, pos] <= info[LIMIT]):
            continue
        count = 0
        if cap:
            for s in range(taken):
                if CI[C_ZK, WI[W_LINK, s]] == CI[C_ZK, pos]:
                    count += 1
            if count >= cap:
                continue
        WI[W_SEL, taken], WI[W_LINK, taken] = i, pos
        taken += 1
        if taken == min(group_size, info[LIMIT]):
            break
    for s in range(taken):
        WI[W_LINK, s] = CI[C_LINK, WI[W_SEL, s]]
    info[TAKEN] = taken
    if taken:
        info[BEST_H] = BIG
    else:
        info[DONE] = 1


@cuda.jit(cache=not SIM)
def k_settle(WI, CU, tables, info, shift):
    """Взятые расположения - в нынешнее поколение множества бывших; WI[W_FIRST, p] - номер первого взятого
    потомка расположения p"""
    s = cuda.grid(1)
    if s >= info[TAKEN]:
        return
    cuda.atomic.min(WI[W_FIRST], WI[W_LINK, s] >> 2, s)
    key = CU[U_MIX, WI[W_SEL, s]]
    if key == 0:
        return
    cur = info[CUR]
    mask = tables.shape[1] - 1
    i = np.int64(key >> shift)
    while True:
        old = cuda.atomic.cas(tables[cur], i, np.uint64(0), key)
        if old == 0 or old == key:
            return
        i = (i + 1) & mask


@cuda.jit(cache=not SIM)
def k_used(WI, SI, info):
    """Строки, которые берут первые потомки (W_USED), и потомки, которым нужна копия строки (W_COPY)"""
    s = cuda.grid(1)
    if s >= WI.shape[1]:
        return
    WI[W_COPY, s] = 0
    if s < info[TAKEN]:
        p = WI[W_LINK, s] >> 2
        if WI[W_FIRST, p] == s:
            WI[W_USED, SI[S_ROW, p]] = 1
        else:
            WI[W_COPY, s] = 1


@cuda.jit(cache=not SIM)
def k_free(WI, CI):
    """Строки, не занятые первыми потомками, - по порядку в W_FREE. CI[C_OK, r] - сколько строк до r включительно
    заняты (Beam._level: префиксная сумма W_USED)"""
    r = cuda.grid(1)
    if r < WI.shape[1] and WI[W_USED, r] == 0:
        WI[W_FREE, r - CI[C_OK, r]] = r


@cuda.jit(cache=not SIM)
def k_assign(WI, SI, CI, info):
    """Потомкам, которым нужна копия строки родителя, - свободные строки по порядку (W_NEW_ROW; эти потомки подряд -
    в W_CL, их число - info[NCOPY]), остальным - строка родителя. CI[C_CUM, s] - сколько потомков до s включительно
    с копией (Beam._level: префиксная сумма W_COPY)"""
    s = cuda.grid(1)
    if s == 0:
        info[NCOPY] = CI[C_CUM, WI.shape[1] - 1]
    if s >= info[TAKEN]:
        return
    if WI[W_COPY, s] != 0:
        c = CI[C_CUM, s] - 1
        WI[W_NEW_ROW, s] = WI[W_FREE, c]
        WI[W_CL, c] = s
    else:
        WI[W_NEW_ROW, s] = SI[S_ROW, WI[W_LINK, s] >> 2]


@cuda.jit(cache=not SIM)
def k_copy(WI, SI, S64, LR, LC, RK, CK, info):
    """Копии строк родителей потомкам из W_CL (ось x - восьмибайтовые слова строки S и линии, ось y - потомки)"""
    x, k = cuda.grid(2)
    nw = S64.shape[1]
    rows = LR.shape[1]
    if x >= nw + rows + LC.shape[1]:
        return
    n = info[NCOPY]
    while k < n:
        s = WI[W_CL, k]
        src, dst = SI[S_ROW, WI[W_LINK, s] >> 2], WI[W_NEW_ROW, s]
        if x < nw:
            S64[dst, x] = S64[src, x]
        elif x < nw + rows:
            LR[dst, x - nw] = LR[src, x - nw]
            RK[dst, x - nw] = RK[src, x - nw]
        else:
            LC[dst, x - nw - rows] = LC[src, x - nw - rows]
            CK[dst, x - nw - rows] = CK[src, x - nw - rows]
        k += cuda.gridDim.y


@cuda.jit(cache=not SIM)
def k_apply(WI, S, LR, LC, RK, CK, CI, CU, geo, prm, SI2, SC2, par, slot, info, goal_hashes):
    """Применяет выбранный слот и сохраняет каноническую ссылку родитель * 4 + ход в par[slot]."""
    s = cuda.grid(1)
    if s >= info[TAKEN]:
        return
    i = WI[W_SEL, s]
    rw = WI[W_NEW_ROW, s]
    edge = WI[W_LINK, s]
    direction = edge & 3
    k, j = CI[C_K, i], CI[C_J, i]
    z = j - prm[P_OFFS + direction]
    S[rw, z] = np.uint16(k)
    S[rw, j] = np.uint16(prm[P_BLANK])
    r, c = geo[G_HOME_R, k], geo[G_HOME_C, k]
    cf = CI[C_CF, i]
    if cf >= 0:
        if direction < 2:
            LR[rw, r] = np.int8(cf)
        else:
            LC[rw, c] = np.int8(cf)
    nu = np.uint64(prm[P_N])
    zJ = _zob(j, k, nu)
    zZ = _zob(z, k, nu)
    if geo[G_CELL_R, j] == r:
        RK[rw, r] ^= zJ
    if geo[G_CELL_R, z] == r:
        RK[rw, r] ^= zZ
    if geo[G_CELL_C, j] == c:
        CK[rw, c] ^= zJ
    if geo[G_CELL_C, z] == c:
        CK[rw, c] ^= zZ
    SI2[S_Z, s], SI2[S_REVERSE, s], SI2[S_H, s], SI2[S_G, s] = j, direction ^ 1, CI[C_H, i], CI[C_G, i]
    SC2[s] = CU[U_C, i]
    if prm[P_PULL] != 0:
        SI2[S_SX, s], SI2[S_SY, s], SI2[S_M, s] = CI[C_SX, i], CI[C_SY, i], CI[C_M, i]
    SI2[S_ROW, s] = rw
    link = np.uint32(edge)
    if prm[P_PREFIX]:
        # Для выбора соседней ветви достаточно метки в возвращаемой ссылке на родителя.
        link = _mark_edge(link, k, j, z, prm[P_COLS], prm[P_PREFIX])
        if len(goal_hashes):
            link = _mark_goal(link, CU[U_C, i], z, j, prm[P_N], prm[P_COLS], goal_hashes)
    par[slot, s] = link


@cuda.jit(cache=not SIM)
def k_best(SI, info, plen, slot, pull):
    """Конец хода: размер уровня, лучшее расположение (с pull - наименьшее по (оценка, стоимость), иначе первое)"""
    tid = cuda.threadIdx.x
    bh = cuda.shared.array(1024, np.int64)
    bg = cuda.shared.array(1024, np.int64)
    bi = cuda.shared.array(1024, np.int64)
    if info[DONE] != 0:
        return
    taken = info[TAKEN]
    h, g, b = BIG, BIG, BIG
    if pull != 0:
        s = tid
        while s < taken:
            if SI[S_H, s] < h or (SI[S_H, s] == h and SI[S_G, s] < g):
                h, g, b = SI[S_H, s], SI[S_G, s], s
            s += cuda.blockDim.x
    bh[tid], bg[tid], bi[tid] = h, g, b
    cuda.syncthreads()
    w = cuda.blockDim.x // 2
    while w > 0:
        if tid < w:
            o = tid + w
            if bh[o] < bh[tid] or (bh[o] == bh[tid] and (bg[o] < bg[tid] or (bg[o] == bg[tid] and bi[o] < bi[tid]))):
                bh[tid], bg[tid], bi[tid] = bh[o], bg[o], bi[o]
        cuda.syncthreads()
        w >>= 1
    if tid == 0:
        b = bi[0] if pull != 0 else 0
        info[SIZE] = taken
        info[LEVEL] += 1
        plen[slot] = taken
        info[STEPS] += 1
        if SI[S_H, b] < info[BEST_H] or (SI[S_H, b] == info[BEST_H] and SI[S_G, b] < info[BEST_G]):
            info[BEST_H], info[BEST_G], info[BEST_LEVEL], info[BEST_I] = SI[S_H, b], SI[S_G, b], info[LEVEL], b


def _grid(n):
    return max(1, (n + TPB - 1) // TPB)


def _dev(a):
    """Вид массива для ядер numba"""
    return a if SIM else cuda.as_cuda_array(a)


def _host(a):
    return np.array(a) if SIM else xp.asnumpy(a)


def _dim3(d):
    """Размер сетки или блока ядра (число или кортеж до трёх чисел) - три числа для cuLaunchKernel"""
    d = (d,) if isinstance(d, (int, np.integer)) else tuple(d)
    return tuple(int(x) for x in d) + (1,) * (3 - len(d))


class _Direct:
    """Ядро с разобранными один раз аргументами - для запуска cuLaunchKernel. Массивы те же, что при разборе (ссылки
    держатся здесь, адреса не меняются), числа подставляются при каждом запуске"""

    def __init__(self, kernel, args):
        """kernel - ядро numba, уже запущенное обычным путём с такими же аргументами args (так выбрана
        и скомпилирована его версия). Ошибка (другая версия numba-cuda, неизвестный вид аргумента) - исключение,
        тогда _Launcher запускает это ядро обычным путём"""
        compiled = kernel.overloads[tuple(kernel.typeof_pyval(a) for a in args)]
        self.handle = compiled._codelibrary.get_cufunc().handle
        self.args = args
        self.values, self.numbers = [], []
        for i, (kind, value) in enumerate(zip(compiled.argument_types, args)):
            flat = []
            compiled._prepare_args(kind, value, 0, [], flat)    # как numba: у массива - 5 + 2 * ndim значений
            if isinstance(value, (int, float, np.number)):
                if len(flat) != 1 or not isinstance(flat[0], ctypes._SimpleCData):
                    raise TypeError(f'число {value!r} разобрано как {flat!r}')
                self.numbers.append((i, flat[0]))
            else:
                # у массива - указатели и размеры (meminfo, parent, size, itemsize, data, shape, strides) по 8 байт
                flat = [x if isinstance(x, ctypes._SimpleCData) else
                        (ctypes.c_int64 if x < 0 else ctypes.c_uint64)(x) for x in flat]
            self.values += flat
        self.params = (ctypes.c_void_p * len(self.values))(*map(ctypes.addressof, self.values))
        self.address = ctypes.addressof(self.params)

    def __call__(self, grid, block, args):
        """Ставит ядро в очередь потока по умолчанию (как numba с stream=0). Выход - удалось ли"""
        for i, value in self.numbers:
            value.value = args[i]
        (gx, gy, gz), (bx, by, bz) = _dim3(grid), _dim3(block)
        err, = _driver.cuLaunchKernel(self.handle, gx, gy, gz, bx, by, bz, 0, 0, self.address, 0)
        return err == _driver.CUresult.CUDA_SUCCESS


class _Launcher:
    """Запуск ядер луча: ядро(сетка, блок, *аргументы) вместо ядро[сетка, блок](*аргументы).
    Обычный вызов numba каждый раз заново определяет типы аргументов, выбирает версию ядра и разбирает массивы:
    около 22 мкс на запуск, а за ход их около двадцати. После синхронных сортировок thrust (и чтения разброса
    рангов) очередь видеокарты пуста, и короткие ядра ждут процессор: на axes15 и dense48 время, освобождённое
    правкой k_zone_filter, ушло в ожидание запусков. Прямой запуск через драйвер (cuLaunchKernel) с аргументами,
    разобранными один раз (_Direct), - около 6 мкс: ход при разных ценах ходов короче на 6-21 % (axes15, dense48,
    20 x 20), на остальных - на 1 %. Первый запуск ядра с данным набором массивов идёт обычным путём
    (он же компилирует ядро), следующие - напрямую. Если разбор не удался или драйвер отказал в запуске, ядро и дальше
    запускается обычным путём: numba сама сообщит об ошибке. В симуляторе и без cuda.bindings - всегда обычный путь.
    Хранит ссылки на массивы, поэтому у каждого луча свой"""

    def __init__(self):
        self.ready = {}

    def __call__(self, kernel, grid, block, *args):
        key = (kernel,) + tuple(type(a) if isinstance(a, (int, float, np.number)) else id(a) for a in args)
        direct = self.ready.get(key)
        if direct:
            try:
                if direct(grid, block, args):
                    return
            except Exception:   # отказ до запуска (вид аргумента): ядро не поставлено в очередь
                pass
            self.ready[key] = False     # дальше - обычным путём
        kernel[grid, block](*args)
        if direct is None:
            try:
                self.ready[key] = _Direct(kernel, args) if not SIM and _driver is not None else False
            except Exception:
                self.ready[key] = False


def _mix_host(c):
    with np.errstate(over='ignore'):
        k = c ^ (c >> _S33)
        k *= _X1
        k ^= k >> _S33
        k *= _X2
        return k ^ (k >> _S33)


class Beam:
    """Лучевой поиск на видеокарте от одного расположения: run(batch) - до batch ходов, как fastbeam.levels"""

    def __init__(self, start, LR0, LC0, RK0, CK0, z0, h0, c0, sums0, width, offs, valid, step, home_r, home_c,
                 cell_r, cell_c, zob_blank, zone_of, cap, costs, far, unit, pull, even, stall, generation, best,
                 table_bits, batch_max, reach=0, prefix_mode=0, goal_hashes=None, divert=(0, 0)):
        _blocking_sync()
        _limit_memory()
        n, rows, cols = len(start), len(LR0), len(LC0)
        self.width, self.cap, self.stall, self.generation = width, cap, stall, generation
        self.divert_depth, self.group_size = divert
        self.pull = 1 if pull else 0
        W, L = width, max(4, 3 * width)
        a = xp.asarray
        self.S = xp.zeros((W, (n + 3) // 4 * 4), np.uint16)   # строка - целое число восьмибайтовых слов
        self.S64 = self.S.view(np.uint64)
        self.S[0, :n] = a(start.astype(np.uint16))
        self.same_g = len(set(int(c) for c in step)) == 1    # у всех расположений уровня одна стоимость
        self.LR, self.LC = xp.zeros((W, rows), np.int8), xp.zeros((W, cols), np.int8)
        self.RK, self.CK = xp.zeros((W, rows), np.uint64), xp.zeros((W, cols), np.uint64)
        self.LR[0], self.LC[0], self.RK[0], self.CK[0] = a(LR0), a(LC0), a(RK0), a(CK0)
        self.SI = [xp.zeros((NSI, W), np.int64), xp.zeros((NSI, W), np.int64)]
        self.SC = [xp.zeros(W, np.uint64), xp.zeros(W, np.uint64)]
        si = np.zeros(NSI, np.int64)
        si[[S_Z, S_REVERSE, S_H, S_G, S_ROW]] = z0, -1, h0, 0, 0
        if pull:
            si[[S_SX, S_SY, S_M]] = sums0
        self.SI[0][:, 0] = a(si)
        self.SC[0][0] = np.uint64(c0)
        self.tables = xp.zeros((2, 1 << table_bits), np.uint64)
        self.shift = np.uint64(64 - table_bits)
        key = int(_mix_host(np.uint64(c0)))
        if key:
            self.tables[0, key >> (64 - table_bits)] = np.uint64(key)
        self.memo = xp.zeros(1 << MEMO_BITS, np.uint64)
        self.info = xp.zeros(INFO, np.int64)
        self.info[SIZE] = 1
        self.info[LIMIT] = width
        # ширина луча сейчас; до какой ширины бывает нынешний уровень (по ней - сколько кандидатов)
        self.limit = self.span = width
        # сколько расположений может быть в нынешнем уровне по квотам зон (число зон * квота при отборе прошлого
        # хода): уровень бывает намного уже луча, и кандидатов (L) тогда меньше (_level)
        self.zone_bound = width
        self.info[BEST_H], self.info[BEST_G], self.info[BEST_LEVEL], self.info[BEST_I] = best
        cu, cd, cl, cr = costs
        prm = np.zeros(PRM, np.int64)
        prm[[P_ROWS, P_COLS, P_CU, P_CD, P_CL, P_CR, P_UNIT, P_EVEN, P_SHIFT, P_MEMO_SHIFT, P_PULL, P_BLANK]] = (
            rows, cols, cu, cd, cl, cr, unit, 1 if even else 0, 64 - table_bits, 64 - MEMO_BITS, self.pull, n - 1)
        prm[P_N] = n
        prm[P_REACH] = reach
        prm[P_PREFIX] = prefix_mode
        prm[P_OFFS:P_OFFS + 4] = offs
        prm[P_STEP:P_STEP + 4] = step
        self.goal_hashes = _dev(a([] if goal_hashes is None else goal_hashes, dtype=np.uint64))
        self.prm = a(prm)
        self.fprm = a(np.array((far, far * unit, pull * unit), np.float64))
        geo = np.zeros((5, n), np.int64)
        geo[G_HOME_R], geo[G_HOME_C], geo[G_CELL_R], geo[G_CELL_C] = home_r, home_c, cell_r, cell_c
        if zone_of is not None:
            geo[G_ZONE] = zone_of
        self.geo = a(geo)
        self.valid = a(np.ascontiguousarray(valid).astype(np.int8))
        self.zob_blank = a(np.ascontiguousarray(zob_blank))
        self.zstart = xp.zeros(int(geo[G_ZONE].max()) + 1, np.int64)
        self.zone_hist = None
        if zone_of is not None and len(self.zstart) <= ZONE_BINS:
            self.zone_hist = _dev(xp.empty(((L + ZONE_SEGMENT - 1) // ZONE_SEGMENT, len(self.zstart)), np.int32))
        self.CI = xp.zeros((NCI, L), np.int64)
        self.CU = xp.zeros((2, L), np.uint64)
        self.CB = xp.zeros((2, L), np.int8)
        self.TKI = xp.zeros(L, np.int64)     # ключи сортировки (её портит thrust) и её перестановка
        self.TKU = self.TKI.view(np.uint64)
        self.IDX = xp.zeros(L, np.int64)
        self.RNG = xp.zeros((4, RANGE_BLOCKS), np.int64)     # разброс рангов и стоимостей (_rank_cost_order)
        self.WI = xp.zeros((NWI, W), np.int64)
        # префиксные суммы раздачи строк (_level) - в строках C_OK и C_CUM: после отбора они свободны до следующего хода
        self.row_sums = ((self.WI[W_USED], self.CI[C_OK, :W]), (self.WI[W_COPY], self.CI[C_CUM, :W]))
        self.par = xp.zeros((batch_max, W), np.uint32)
        self.plen = xp.zeros(batch_max, np.int64)
        self.mark = None
        self._view_cache = {}
        self.level_no = 0       # ходов запущено (как info[LEVEL], пока поиск не кончился)
        self.cur = 0
        self.d = {name: _dev(getattr(self, name)) for name in (
            'S', 'S64', 'LR', 'LC', 'RK', 'CK', 'tables', 'memo', 'info', 'prm', 'fprm', 'geo', 'valid', 'zob_blank',
            'zstart', 'CI', 'CU', 'CB', 'WI', 'par', 'plen', 'TKI', 'TKU', 'IDX', 'RNG')}
        # строки таблиц кандидатов для сортировок: (массив, вид для ядер)
        self.rows = {name: (x, _dev(x)) for name, x in (
            ('C', self.CU[U_C]), ('G', self.CI[C_G]), ('R', self.CI[C_R]), ('ZK', self.CI[C_ZK]),
            ('ORD', self.CI[C_ORD]), ('BYZ', self.CI[C_BYZ]), ('O1', self.CI[C_O1]))}
        self.dSI = [_dev(x) for x in self.SI]
        self.dSC = [_dev(x) for x in self.SC]
        self._go = _Launcher()     # запуск ядер луча (своих массивов у каждого луча)

    def set_limit(self, limit, cap):
        """Ширина луча со следующего хода - limit (не больше той, на которую отведена память), в зоне - не больше cap
        расположений: как fastbeam.levels(..., cap, ..., limit). Кандидатов (и сортировок) - по нынешней ширине,
        поэтому узкий луч идёт быстрее"""
        limit = max(1, min(int(limit), self.width))
        if limit != self.limit:
            self.span = max(self.span, limit)   # нынешний уровень - ещё по прежней ширине
            self.limit = limit
            self.info[LIMIT] = limit
        self.cap = cap

    def _views(self, L):
        """Первые L кандидатов: строки C_OK и C_CUM для cumsum"""
        v = self._view_cache.get(L)
        if v is None:
            v = self._view_cache[L] = (self.CI[C_OK, :L], self.CI[C_CUM, :L])
        return v

    def _level(self, slot):
        # Кандидатов - по три на расположение уровня: не больше нынешней ширины и квот зон. Места сверх 3 * размера
        # уровня пустые (k_expand) и порядок остальных не меняют, а сортировки и ядра по ним шли зря: на axes15
        # уровень - 25 зон * квота 3 992 = 99 800 при ширине 255 499, и две трети мест были пустыми
        W, L, d = self.width, 3 * min(self.span, self.zone_bound) if self.level_no else 4, self.d
        self.span = self.limit
        mark = self.mark     # замер по шагам (tools/gpuprofile.py), обычно None
        A, B = self.level_no % 2, 1 - self.level_no % 2
        SI, SI2, SC, SC2 = self.dSI[A], self.dSI[B], self.dSC[A], self.dSC[B]
        info, CI, CU, CB, WI = d['info'], d['CI'], d['CU'], d['CB'], d['WI']
        self._go(k_begin, 1, 1, info, self.stall, self.generation)
        if mark: mark('begin')
        if self.level_no > 0 and self.level_no % self.generation == 0:
            # новое поколение (k_begin): то же, что info[CUR], пока поиск не кончился
            self.cur = 1 - self.cur
            self.tables[self.cur].fill(0)
            if mark: mark('generation')
        self._go(k_expand, _grid(L), TPB, d['S'], d['LR'], d['LC'], d['RK'], d['CK'], SI, SC, d['tables'], d['memo'],
                 info, d['valid'], d['geo'], d['zob_blank'], d['prm'], d['fprm'], CI, CU, CB, L)
        if mark: mark('expand')
        # порядок отбора - по (оценка, стоимость, хеш, номер); до него - по (хеш, стоимость, номер): первые
        # из одинаковых хешей. Если стоимость у всех одна, по ней не сортируется
        rw = self.rows
        if self.same_g:
            self._sort('C', None, 'O1', L)
            if mark: mark('sort C')
            self._go(k_group_first, _grid(L), TPB, rw['O1'][1], CU, CB, L)
            if mark: mark('group_first')
            self._sort('R', 'O1', 'ORD', L)
            if mark: mark('sort R')
        else:
            # Стоимости разные: порядок по (хешу, номеру), из одинаковых хешей - наименьшие (стоимость, номер), затем
            # по (рангу, стоимости) - одной сортировкой составного ключа, если он умещается в 63 бита. Прежде здесь
            # было четыре сортировки (стоимость, хеш, стоимость, ранг), а каждая стоит thrust не меньше 130-150 мкс
            self._sort('C', None, 'O1', L)
            if mark: mark('sort C')
            self._go(k_group_min, _grid(L), TPB, rw['O1'][1], CI, CU, CB, L)
            if mark: mark('group_first')
            if not self._rank_cost_order(L):
                self._sort('G', 'O1', 'BYZ', L)
                self._sort('R', 'BYZ', 'ORD', L)
            if mark: mark('sort R')
        order = rw['ORD'][1]
        self._go(k_ok, _grid(L), TPB, order, CI, CB, d['geo'], L)
        if mark: mark('ok')
        if self.cap > 0:
            if self.zone_hist is None:
                self._sort('ZK', None, 'BYZ', L)
                self._go(k_zone_start, _grid(L), TPB, rw['BYZ'][1], CI, d['zstart'], L)
                self._go(k_zone_cap, _grid(L), TPB, rw['BYZ'][1], CI, d['zstart'], self.cap, L)
            else:
                segments = (L + ZONE_SEGMENT - 1) // ZONE_SEGMENT
                self._go(k_zone_hist, segments, TPB, CI, self.zone_hist, L)
                self._go(k_zone_allow, _grid(len(self.zstart)), TPB, self.zone_hist, segments, self.cap)
                self._go(k_zone_filter, segments, TPB, CI, self.zone_hist, L)
            if mark: mark('zones')
        ok, cum = self._views(L)
        xp.cumsum(ok, out=cum)
        if mark: mark('cumsum ok')
        self._go(k_select, _grid(max(L, W)), TPB, order, CI, WI, info, L)
        if self.level_no + 1 == self.divert_depth:
            self._go(k_divert, 1, 1, order, CI, CB, WI, info, self.cap, self.group_size, L)
        self.zone_bound = len(self.zstart) * self.cap if self.cap > 0 else W
        if mark: mark('select')
        self._go(k_settle, _grid(W), TPB, WI, CU, d['tables'], info, self.shift)
        if mark: mark('settle')
        # строки потомков: первый берёт строку родителя, остальные - копии в свободных строках
        self._go(k_used, _grid(W), TPB, WI, SI, info)
        if mark: mark('used')
        # Раздача строк - префиксные суммы W_USED и W_COPY по всей карте и два ядра. Прежний k_rows шёл одним блоком
        # (на одном мультипроцессоре) и занимал до четверти хода: axes15 - 536 мкс из 2 010, 20 x 20 - 1 792 из 7 153
        for flags, sums in self.row_sums:
            xp.cumsum(flags, out=sums)
        self._go(k_free, _grid(W), TPB, WI, CI)
        self._go(k_assign, _grid(W), TPB, WI, SI, CI, info)
        if mark: mark('rows')
        lines = self.S64.shape[1] + self.LR.shape[1] + self.LC.shape[1]
        self._go(k_copy, (_grid(lines), min(W, COPY_BLOCKS)), (TPB, 1), WI, SI, d['S64'], d['LR'], d['LC'], d['RK'],
                 d['CK'], info)
        if mark: mark('copy')
        self._go(k_apply, _grid(W), TPB, WI, d['S'], d['LR'], d['LC'], d['RK'], d['CK'], CI, CU, d['geo'], d['prm'],
                 SI2, SC2, d['par'], slot, info, self.goal_hashes)
        if mark: mark('apply')
        self._go(k_best, 1, BEST_TPB, SI2, info, d['plen'], slot, self.pull)
        if mark: mark('best')
        self.level_no += 1

    def _rank_cost_order(self, L):
        """Порядок отбора (ранг, стоимость, хеш, номер) первых L кандидатов в строке ORD одной устойчивой сортировкой
        порядка O1 (по хешу, номеру) по ключу из ранга и стоимости за вычетом наименьших у новых кандидатов. У
        кандидатов без хода и бывших место в порядке не важно (k_ok, k_divert). Выход: True - готово, False - разброс
        не умещается в 63 бита (тогда - две сортировки). На dense48 ранги - около 7e11 с разбросом 2^29, стоимости -
        тоже 2^29: ключ - 58 бит"""
        blocks = min(_grid(L), 4 if SIM else RANGE_BLOCKS)
        self._go(k_rank_range, blocks, TPB, self.d['CI'], self.d['CB'], self.d['RNG'], L)
        part = _host(self.RNG[:, :blocks])
        rmin, rmax, gmin, gmax = int(part[0].min()), int(part[1].max()), int(part[2].min()), int(part[3].max())
        if rmin > rmax:     # новых кандидатов нет: порядок не важен
            rmin = rmax = gmin = gmax = 0
        rshift = (gmax - gmin).bit_length()
        if rshift + (rmax - rmin).bit_length() > 63:
            return False
        o1, ordr = self.rows['O1'], self.rows['ORD']
        self._go(k_rank_key, _grid(L), TPB, o1[1], self.d['CI'], self.d['CB'], self.d['TKU'], L, rmin, gmin, rshift)
        if SIM:
            ordr[0][:L] = o1[0][:L][np.argsort(self.TKU[:L], kind='stable')]
        else:
            thrust.argsort(np.uint64, self.IDX.data.ptr, self.TKU.data.ptr, 0, [L])
            self._go(k_compose, _grid(L), TPB, o1[1], self.d['IDX'], ordr[1], L)
        return True

    def _sort(self, key, order, out, L):
        """Первые L из out - устойчивый порядок первых L кандидатов по ключу key (строка из self.rows), продолжающий
        порядок order (None - номера)"""
        k, dk = self.rows[key]
        o, do = self.rows[out]
        if SIM:
            src = self.rows[order][0][:L] if order is not None else None
            idx = np.argsort(k[:L] if src is None else k[src], kind='stable')
            o[:L] = idx if src is None else src[idx]
            return
        tmp, dtmp = (self.TKU, self.d['TKU']) if k.dtype == np.uint64 else (self.TKI, self.d['TKI'])
        if order is None:
            self._go(k_copy_key, _grid(L), TPB, dk, dtmp, L)
            thrust.argsort(tmp.dtype, o.data.ptr, tmp.data.ptr, 0, [L])
        else:
            self._go(k_gather, _grid(L), TPB, dk, self.rows[order][1], dtmp, L)
            thrust.argsort(tmp.dtype, self.IDX.data.ptr, tmp.data.ptr, 0, [L])
            self._go(k_compose, _grid(L), TPB, self.rows[order][1], self.d['IDX'], do, L)

    def run(self, batch):
        """До batch ходов (не больше batch_max). Возвращает (сделано ходов, поиск кончился, родители * 4 + ходы
        по ходам - массив numpy [ходов, ширина], размеры уровней)"""
        self.info[STEPS] = 0
        for slot in range(batch):
            self._level(slot)
        info = _host(self.info)
        steps = int(info[STEPS])
        return steps, bool(info[DONE]), _host(self.par[:steps]), _host(self.plen[:steps])

    def best(self):
        info = _host(self.info)
        return tuple(int(v) for v in info[BEST_H:BEST_I + 1])
