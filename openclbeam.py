"""Широкий луч на GPU через OpenCL 1.2 с детерминированным порядком отбора."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pyopencl as cl


MAXLINE = 128
SIM = False
MEMO_BITS = 20
# Номера сохраняют формат info в ядрах, включая поля без отдельного имени на хосте.
SIZE, BEST_H, BEST_I, DONE, STEPS, LIMIT = 0, 2, 5, 7, 8, 11
HASH_ORDER, RANK_ORDER, ZONE_ORDER = range(3)
SAME_COST = 4
STATE_BUFFERS = 8
TABLE_BUFFERS = 4
ZONE_SEGMENT = 1024
ZONE_BINS = 2048

# Последние аргументы каждого ядра — скалярные параметры типа OpenCL int.
_SCALARS = {
    'k_divert': 4,
    'k_zone_hist': 3, 'k_zone_allow': 3, 'k_zone_filter': 3,
    'k_begin': 2, 'k_expand': 2, 'k_group_first': 2, 'k_ok': 3,
    'k_zone_start': 2, 'k_zone_cap': 3, 'k_select': 2, 'k_settle': 2,
    'k_used': 1, 'k_rows_scan': 1, 'k_free': 1, 'k_assign': 1, 'k_copy': 3, 'k_best': 3,
    'sort_chunks': 3, 'merge_chunks': 4, 'scan_flags': 2, 'scan_totals': 1, 'add_totals': 2,
}
# На сколько частей для ядра разделены S и таблица посещённых. Для каждой из них в конце аргументов идут все части,
# кроме первой, и размер части.
_SPLIT = {'k_expand': (STATE_BUFFERS, TABLE_BUFFERS), 'k_settle': (TABLE_BUFFERS,),
          'k_copy': (STATE_BUFFERS,), 'k_apply': (STATE_BUFFERS,)}
_EXTENSIONS = {'cl_khr_fp64', 'cl_khr_int64_base_atomics', 'cl_khr_int64_extended_atomics'}
_selector = None


@lru_cache(maxsize=1)
def _devices():
    """Возвращает подходящие GPU с номерами платформы и устройства установленного драйвера."""
    result = {}
    for pi, platform in enumerate(cl.get_platforms()):
        for di, device in enumerate(platform.get_devices()):
            if (device.type & cl.device_type.GPU and device.available and device.compiler_available
                    and _EXTENSIONS.issubset(device.extensions.split())):
                result[f'{pi}:{di}'] = device
    return result


def devices():
    """Перечисляет тройки (селектор, производитель, имя) для поддерживаемых видеокарт."""
    try:
        return [(key, dev.vendor, dev.name) for key, dev in _devices().items()]
    except cl.Error:
        return []


def select_device(selector):
    """Назначает GPU текущему процессу по селектору "платформа:устройство" или None для первого GPU."""
    global _selector
    _device(selector)
    _selector = selector


def _device(selector):
    """Возвращает явно выбранный GPU либо первый подходящий; контекст создаётся при первом поиске."""
    candidates = _devices()
    if selector is None and candidates:
        return next(iter(candidates.values()))
    if selector not in candidates:
        raise ValueError(f'Устройство OpenCL {selector!r} недоступно. Доступны: {", ".join(candidates) or "нет"}')
    return candidates[selector]


def available():
    """Возвращает True, если драйвер предоставляет выбранный GPU с нужными расширениями."""
    try:
        _device(_selector)
        return True
    except (ValueError, cl.Error):
        return False


def release():
    """Интерфейс gpubeam.release: своего кэша памяти здесь нет, буферы PyOpenCL освобождаются вместе с лучом.
    Ошибок освобождения поэтому тоже нет: пустой список."""
    return []


def device_name():
    """Возвращает производителя и модель выбранного GPU для журнала решения."""
    dev = _device(_selector)
    return f'{dev.vendor} {dev.name}'


def memory_bytes():
    """Объём памяти выбранного GPU в байтах (CL_DEVICE_GLOBAL_MEM_SIZE) - тот же предел, что у Beam._buffer. По нему
    solver сужает луч, который не помещается (_gpu_fit_width); на NVIDIA он равен объёму в CUDA, и ширина та же"""
    return int(_device(_selector).global_mem_size)


@lru_cache(maxsize=2)
def _program(selector):
    """Компилирует программу один раз в процессе на выбранном GPU и возвращает контекст и программу."""
    ctx = cl.Context([_device(selector)])
    files = ('openclbeam.cl', 'openclorder.cl')
    source = '\n'.join(Path(__file__).with_name(name).read_text(encoding='utf-8') for name in files)
    return ctx, cl.Program(ctx, source).build(options=['-cl-std=CL1.2'])


def _mixed(value):
    """Начальный 64-битный ключ таблицы посещённых состояний, как в ядре mix_hash."""
    mask = (1 << 64) - 1
    for factor in (0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53):
        value = ((value ^ (value >> 33)) * factor) & mask
    return value ^ (value >> 33)


def _rounded(count, group):
    """Округляет число потоков вверх до целого числа рабочих групп."""
    return (count + group - 1) // group * group


def _table_part(slots, limit):
    """Возвращает число мест в одной части таблицы из slots мест (степень двойки): наибольшую степень двойки
    не больше slots, при которой буфер части занимает не больше limit байт."""
    while slots * 8 > limit:
        slots //= 2
    return slots


class Beam:
    """Хранит состояние одного луча; интерфейс пакетов и родителей совпадает с gpubeam.Beam."""

    def __init__(self, start, LR0, LC0, RK0, CK0, z0, h0, c0, sums0, width, offs, valid, step,
                 home_r, home_c, cell_r, cell_c, zob_blank, zone_of, cap, costs, far, unit, pull,
                 even, stall, generation, best, table_bits, batch_max, reach=0, prefix_mode=0,
                 goal_hashes=None, divert=(0, 0)):
        """Загружает начальное поле, геометрию, цены и параметры, резервирует width строк и batch_max слоёв."""
        self.ctx, program = _program(_selector)
        self.queue = cl.CommandQueue(self.ctx)
        self.dev = self.queue.device
        self.copy_groups = self.dev.max_compute_units * 32
        self.kernels = {}
        groups = [256, self.dev.max_work_item_sizes[0]]
        for kernel in program.all_kernels():
            name = kernel.function_name
            if name == 'k_apply':
                # slot передаётся перед info и goal_hashes. За ними — width и has_goal.
                types = [None] * 13 + [np.int32, None, None, np.int32, np.int32]
            else:
                scalar_count = _SCALARS[name]
                types = [None] * (kernel.num_args - scalar_count) + [np.int32] * scalar_count
            split = _SPLIT.get(name, ())
            if split:
                # Первые части S и таблицы передаём на прежнем месте, остальные — после параметров уровня.
                if name != 'k_apply':
                    types = types[sum(split):]
                for parts in split:
                    types += [None] * (parts - 1) + [np.int32]
            kernel.set_scalar_arg_dtypes(types)
            groups.append(kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, self.dev))
            self.kernels[name] = kernel
        self.group = 1 << (int(min(groups)).bit_length() - 1)

        self.n, self.rows, self.cols = len(start), len(LR0), len(LC0)
        self.width = self.limit = self.span = int(width)
        self.zone_bound = self.width     # не больше расположений уровня по квотам зон (как в gpubeam)
        self.divert_depth, self.group_size = divert
        self.capacity = max(4, 3 * self.width)
        self.cap, self.stall, self.generation = int(cap), int(stall), int(generation)
        self.same_cost = len(set(map(int, step))) == 1
        self.batch_max, self.pull, self.level_no = int(batch_max), int(bool(pull)), 0
        self.table_slots = 1 << table_bits
        self.shift = 64 - table_bits
        self.has_goal = int(goal_hashes is not None and len(goal_hashes) > 0)
        self.allocated_bytes = 0
        w, l = self.width, self.capacity
        if max(self.rows, self.cols) > MAXLINE or not 0 < l < 1 << 30:
            raise ValueError('Размер поля или ширина луча выходят за пределы ядер OpenCL')

        self.row_bytes = _rounded(self.n, 4) * 2
        self.chunk_rows = min((w + STATE_BUFFERS - 1) // STATE_BUFFERS,
                              self.dev.max_mem_alloc_size // self.row_bytes)
        if self.chunk_rows * STATE_BUFFERS < w:
            raise MemoryError(f'Таблица поля ширины {w} не помещается в {STATE_BUFFERS} буферов OpenCL')
        self.state_buffers = []
        self._reserve_rows(1)
        self.lr, self.lc = self._buffer(w*self.rows), self._buffer(w*self.cols)
        self.rk, self.ck = self._buffer(w*self.rows*8), self._buffer(w*self.cols*8)
        for buf, row, dtype in ((self.state_buffers[0], start, np.uint16), (self.lr, LR0, np.int8),
                                (self.lc, LC0, np.int8), (self.rk, RK0, np.uint64),
                                (self.ck, CK0, np.uint64)):
            cl.enqueue_copy(self.queue, buf, np.ascontiguousarray(row, dtype=dtype))

        self.si = [self._buffer(8*w*8) for _ in range(2)]
        self.sc = [self._buffer(w*8) for _ in range(2)]
        sx, sy, mass = (0, 0, 0) if sums0 is None else sums0
        for i, value in enumerate((z0, -1, h0, 0, sx, sy, mass, 0)):
            self._fill(self.si[0], np.int64(value), i*w*8, 8)
        self._fill(self.sc[0], np.uint64(c0), 0, 8)

        # Предел одного буфера меньше памяти карты (RTX 5070 Ti: 3,97 и 15,9 ГиБ), а таблица луча шире 624 268
        # занимает от 4 ГиБ. Без деления такие поиски выполняла только CUDA, и ответы могли различаться.
        total = 2 * self.table_slots
        self.table_part = _table_part(total, self.dev.max_mem_alloc_size)
        if total // self.table_part > TABLE_BUFFERS:
            raise MemoryError(f'Таблица посещённых расположений ширины {w} не помещается '
                              f'в {TABLE_BUFFERS} буферов OpenCL')
        self.tables = [self._buffer(self.table_part * 8, zero=True) for _ in range(total // self.table_part)]
        # Ни одно ядро не обращается к отсутствующим частям, но аргумент нужен и для них.
        padding = [self.tables[0]] * (TABLE_BUFFERS - len(self.tables))
        self.table_args = (*self.tables[1:], *padding, self.table_part.bit_length() - 1)
        key = _mixed(int(c0))
        if key:
            self._fill_table(key, key >> self.shift, 1)
        self.memo = self._buffer((1 << MEMO_BITS)*8, zero=True)
        self.host_info = np.zeros(12, np.int64)
        self.host_info[SIZE], self.host_info[LIMIT] = 1, w
        self.host_info[BEST_H:BEST_I+1] = best
        self.info = self._upload(self.host_info, np.int64)
        self.prm = self._upload([self.rows, self.cols, *costs, unit, even, self.shift, 64-MEMO_BITS,
                                 self.pull, self.n-1, 0, *offs, *step, self.n, reach, prefix_mode], np.int64)
        self.fprm = self._upload([far, far*unit, pull*unit], np.float64)
        zones = np.zeros(self.n, np.int64) if zone_of is None else zone_of
        self.geo = self._upload(np.stack((home_r, home_c, cell_r, cell_c, zones)), np.int64)
        self.valid = self._upload(valid, np.int8)
        self.zob_blank = self._upload(zob_blank, np.uint64)
        self.goal_hashes = self._upload(goal_hashes if self.has_goal else [0], np.uint64)
        self.zstart = self._buffer((int(np.max(zones))+1)*8)
        self.zone_count = int(np.max(zones)) + 1
        self.zone_hist = None
        if zone_of is not None and self.zone_count <= ZONE_BINS:
            self.zone_hist = self._buffer(((l + ZONE_SEGMENT - 1)//ZONE_SEGMENT)*self.zone_count*4)

        self.ci = self._buffer(13*l*8)
        self.cu = self._buffer(2*l*8)
        self.cb = self._buffer(2*l)
        self.wi = self._buffer(8*w*8)
        self.orders = [self._buffer(l*8) for _ in range(3)]
        self.totals = self._buffer(_rounded(l, self.group)//self.group*4)
        self.copy_totals = self._buffer(_rounded(w, self.group)//self.group*4)   # суммы групп W_COPY (_level)
        self.parents = self._buffer(self.batch_max*w*4)
        self.lengths = self._buffer(self.batch_max*8)
        self.queue.finish()

    def _buffer(self, byte_count, zero=False):
        """Выделяет byte_count байт с проверкой лимитов драйвера; при zero обнуляет их в очереди."""
        if (byte_count > self.dev.max_mem_alloc_size
                or self.allocated_bytes + byte_count > self.dev.global_mem_size):
            raise MemoryError(f'Недостаточно памяти OpenCL на {self.dev.name}: буфер {byte_count} байт, '
                              f'уже выделено {self.allocated_bytes} байт')
        result = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, byte_count)
        self.allocated_bytes += byte_count
        if zero:
            self._fill(result, np.uint64(0), 0, byte_count)
        return result

    def _fill(self, buf, value, offset, size):
        """Заполняет size байт буфера начиная с offset без копирования с хоста."""
        # Драйвер NVIDIA Windows зависает на заполнении 2 ГиБ одной командой,
        # хотя такой буфер укладывается в CL_DEVICE_MAX_MEM_ALLOC_SIZE.
        chunk = 128 << 20
        for position in range(offset, offset + size, chunk):
            cl.enqueue_fill_buffer(self.queue, buf, value, position, min(chunk, offset + size - position))

    def _fill_table(self, value, first, count):
        """Записывает value в count мест таблицы посещённых начиная с first, в том числе через границы частей."""
        for k, buf in enumerate(self.tables):
            start = max(first - k * self.table_part, 0)
            stop = min(first + count - k * self.table_part, self.table_part)
            if start < stop:
                self._fill(buf, np.uint64(value), start * 8, (stop - start) * 8)

    def _reserve_rows(self, count):
        """Обеспечивает первые count строк; существующие строки сохраняют номера и адреса."""
        while len(self.state_buffers) * self.chunk_rows < count:
            remaining = self.width - len(self.state_buffers) * self.chunk_rows
            self.state_buffers.append(self._buffer(min(remaining, self.chunk_rows) * self.row_bytes))
        # Ни одно ядро не читает неназначенную часть. OpenCL 1.2 требует аргумент и для неё.
        padding = [self.state_buffers[0]] * (STATE_BUFFERS - len(self.state_buffers))
        self.state_args = (*self.state_buffers[1:], *padding, self.chunk_rows)

    def _upload(self, values, dtype):
        """Выделяет буфер требуемого типа и копирует начальные значения на GPU."""
        a = np.ascontiguousarray(values, dtype=dtype)
        buf = self._buffer(a.nbytes)
        cl.enqueue_copy(self.queue, buf, a)
        return buf

    def _launch(self, name, threads, *args):
        """Ставит одномерное ядро в очередь; хвост последней группы проверяется внутри ядра."""
        self.kernels[name](self.queue, (_rounded(threads, self.group),), (self.group,), *args)

    def _sort(self, n, mode, target, scratch):
        """Сортирует n кандидатов по полному ключу mode; возвращает буфер отсортированных номеров."""
        if self.same_cost and mode != ZONE_ORDER:
            mode |= SAME_COST
        self._launch('sort_chunks', n, self.ci, self.cu, target, self.capacity, n, mode)
        run = self.group
        while run < n:
            self._launch('merge_chunks', n, self.ci, self.cu, target, scratch, self.capacity, n, run, mode)
            target, scratch = scratch, target
            run *= 2
        return target

    def _level(self, slot, upper):
        """Запускает уровень с не более upper родителями; возвращает верхнюю границу размера нового уровня."""
        width, group = self.width, self.group
        # Кандидатов - не больше трёх на расположение, которое допускают ширина и квоты зон (gpubeam.Beam._level)
        n = 3 * min(self.span, upper, self.zone_bound) if self.level_no else 4
        self.span = self.limit
        possible = min(self.limit, n)
        # k_rows выдаёт копиям наименьшие свободные номера. Даже если некоторые
        # родительские строки выше possible, все новые номера строго ниже possible.
        if possible > len(self.state_buffers) * self.chunk_rows:
            self._reserve_rows(possible)
        curr = self.level_no % 2
        si, sc, next_si, next_sc = self.si[curr], self.sc[curr], self.si[1-curr], self.sc[1-curr]
        self.kernels['k_begin'](self.queue, (1,), (1,), self.info, self.stall, self.generation)
        if self.level_no and self.level_no % self.generation == 0:
            self._fill_table(0, (self.level_no // self.generation % 2) * self.table_slots, self.table_slots)
        launch = self._launch
        launch('k_expand', n, self.state_buffers[0], self.lr, self.lc, self.rk, self.ck, si, sc, self.tables[0],
               self.memo, self.info, self.valid, self.geo, self.zob_blank, self.prm, self.fprm,
               self.ci, self.cu, self.cb, n, width, *self.state_args, *self.table_args)
        first, second, third = self.orders
        by_hash = self._sort(n, HASH_ORDER, first, second)
        launch('k_group_first', n, by_hash, self.cu, self.cb, n, width)
        order = self._sort(n, RANK_ORDER, first, second)
        launch('k_ok', n, order, self.ci, self.cb, self.geo, n, width, self.n)
        if self.cap:
            if self.zone_hist is None:
                spare = second if order is first else first
                by_zone = self._sort(n, ZONE_ORDER, spare, third)
                launch('k_zone_start', n, by_zone, self.ci, self.zstart, n, width)
                launch('k_zone_cap', n, by_zone, self.ci, self.zstart, self.cap, n, width)
            else:
                segments = (n + ZONE_SEGMENT - 1)//ZONE_SEGMENT
                launch('k_zone_hist', segments*group, self.ci, self.zone_hist, self.zone_count, n, width)
                launch('k_zone_allow', self.zone_count, self.zone_hist, self.zone_count, segments, self.cap)
                launch('k_zone_filter', segments*group, self.ci, self.zone_hist, self.zone_count, n, width)

        launch('scan_flags', n, self.ci, self.totals, self.capacity, n)
        if n > group:
            launch('scan_totals', group, self.totals, _rounded(n, group)//group)
            launch('add_totals', n, self.ci, self.totals, self.capacity, n)
        launch('k_select', max(width, n), order, self.ci, self.wi, self.info, n, width)
        if self.level_no + 1 == self.divert_depth:
            launch('k_divert', 1, order, self.ci, self.cb, self.wi, self.info, self.cap, self.group_size, n, width)
        self.zone_bound = self.zone_count * self.cap if self.cap > 0 else width
        launch('k_settle', possible, self.wi, self.cu, self.tables[0], self.info, self.shift, width,
               *self.table_args)
        launch('k_used', width, self.wi, si, self.info, width)
        # Раздача строк: суммы W_USED и W_COPY по группам, начала групп и два ядра (как в gpubeam.Beam._level)
        launch('k_rows_scan', width, self.wi, self.ci, self.totals, self.copy_totals, width)
        groups = _rounded(width, group) // group
        launch('scan_totals', group, self.totals, groups)
        launch('scan_totals', group, self.copy_totals, groups)
        launch('k_free', width, self.wi, self.ci, self.totals, width)
        launch('k_assign', width, self.wi, si, self.ci, self.copy_totals, self.info, width)
        row_threads = _rounded((self.n+3)//4 + self.rows + self.cols, group)
        # Ограничиваем пустые группы копирования, особенно на встроенном GPU с общей памятью.
        copy_rows = min(possible, max(1, self.copy_groups // (row_threads//group)))
        self.kernels['k_copy'](self.queue, (row_threads, copy_rows), (group, 1), self.wi, si,
                               self.state_buffers[0], self.lr, self.lc, self.rk, self.ck, self.info,
                               width, self.rows, self.cols, *self.state_args)
        launch('k_apply', possible, self.wi, self.state_buffers[0], self.lr, self.lc, self.rk, self.ck,
               self.ci, self.cu, self.geo, self.prm, next_si, next_sc, self.parents, slot,
               self.info, self.goal_hashes, width, self.has_goal, *self.state_args)
        launch('k_best', group, next_si, self.info, self.lengths, slot, self.pull, width)
        self.level_no += 1
        return possible

    def set_limit(self, limit, cap):
        """Задаёт допустимое число потомков на следующий уровень и квоту на зону."""
        limit = max(1, min(int(limit), self.width))
        if self.limit != limit:
            self.span = max(self.span, limit)
            self.limit = limit
            self._fill(self.info, np.int64(limit), LIMIT*8, 8)
        self.cap = int(cap)

    def run(self, batch):
        """Возвращает число шагов, завершённость поиска, ссылки на родителей и размеры уровней."""
        if not 0 <= batch <= self.batch_max:
            raise ValueError('Пачка OpenCL превышает выделенное число уровней')
        upper = int(self.host_info[SIZE])
        self._fill(self.info, np.int64(0), STEPS*8, 8)
        for slot in range(batch):
            upper = self._level(slot, upper)
        cl.enqueue_copy(self.queue, self.host_info, self.info)
        steps = int(self.host_info[STEPS])
        parents = np.empty((steps, self.width), np.uint32)
        lengths = np.empty(steps, np.int64)
        if steps:
            cl.enqueue_copy(self.queue, parents, self.parents)
            cl.enqueue_copy(self.queue, lengths, self.lengths)
        return steps, bool(self.host_info[DONE]), parents, lengths

    def best(self):
        """Возвращает оценку, стоимость, номер уровня и индекс лучшего состояния последней пачки."""
        return tuple(map(int, self.host_info[BEST_H:BEST_I+1]))
