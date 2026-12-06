"""Оценка видеопамяти поисков main.py -f на видеокарте и проверка, хватит ли её ПК из профиля.

Если памяти не хватает, решатель пропускает вариант на видеокарте и решает поле одними задачами процессора
(gpubeam: предел кэша CuPy, openclbeam: проверка буферов). Тогда F заметно ниже прогноза по профилю, снятого
на полях, где этот вариант работал. Поэтому планировщик не выдаёт такое поле этому ПК."""
from contextlib import contextmanager

import numpy as np

import checker
import solver
from main import process_input_data


GIB = 1024 ** 3
# Видеопамять, занятая не лучом, - запас 0,25 ГиБ: контекст CUDA решателя (на RTX 5070 Ti, 15,9 ГиБ, 06.12.2026 -
# около 0,2 ГиБ) и временная память сортировки. Рабочий стол и другие программы не учитываются: на ноутбуках
# рабочий стол обычно рисует встроенная графика. Когда монитор подключён к этой карте, рабочий стол занимает ещё
# около 1,1 ГиБ: при поиске patch100_02 -f процесс занимал около 13,9 ГиБ (оценка beam_bytes - 13,85), а вся
# карта - 15,07 ГиБ. Тогда поле, которое по оценке помещается впритык, может не поместиться, и вариант
# на видеокарте пропускается
RESERVE_BYTES = GIB // 4
# Варианты плана, от которых зависит набор поисков на видеокарте: несколько процессов или один и долгий ли предел
PLAN_KEYS = ('parallel_long', 'parallel_short', 'single_long', 'single_short')
# Размеры таблиц gpubeam.Beam. Сам gpubeam на ПК планировщика может не импортироваться (нет numba-cuda),
# поэтому числа повторены здесь; совпадение с gpubeam проверяет tests/test_exam.py
NSI, NWI, NCI = 8, 8, 16
INFO, PRM = 12, 24
MEMO_BITS = 20
ZONE_SEGMENT, ZONE_BINS = 1024, 2048
MAX_LINE = 128      # gpubeam.MAXLINE и openclbeam.MAXLINE: поле с более длинной линией ищется на процессоре
RANGE_BLOCKS = 128  # gpubeam.RANGE_BLOCKS: разброс рангов и стоимостей по блокам (RNG)


def plan_key(workers, limit):
    """Ключ набора поисков для числа процессов workers и мягкого лимита -t limit. Предел больше
    ROUNDS_FORCE_MIN_SECONDS считается долгим (long_budget в solver._solve), хотя к началу плана решатель уже
    потратил несколько секунд: долгий план не меньше короткого по набору поисков, ошибка - только в запас."""
    return (f"{'parallel' if workers > 1 else 'single'}_"
            f"{'long' if limit > solver.ROUNDS_FORCE_MIN_SECONDS else 'short'}")


def beam_bytes(cells, rows, cols, width, zones=None):
    """Байты массивов одного луча на видеокарте, как их выделяет gpubeam.Beam.__init__ (у openclbeam.Beam
    таблицы кандидатов чуть меньше, а строки расположений выделяются по мере надобности, так что для OpenCL
    это оценка сверху). Вход: клеток, строк и столбцов поля, ширина луча, число зон разнообразия (None - без
    spread). Выход: целое число байт без контекста CUDA и временной памяти сортировки (их покрывает запас
    RESERVE_BYTES)"""
    W, L = width, max(4, 3 * width)
    bits = 16       # таблицы бывших расположений, как в solver._gpu_levels
    while (1 << bits) * solver._CodeSet.LOAD < (solver.BEAM_SEEN_GENERATION + 1) * W:
        bits += 1
    per_state = (2 * ((cells + 3) // 4 * 4)       # S: строка расположения, uint16
                 + 9 * (rows + cols)             # LR, LC (int8) и RK, CK (uint64)
                 + 2 * NSI * 8 + 2 * 8           # SI и SC двух уровней
                 + NWI * 8                       # WI
                 + solver.GPU_BEAM_BATCH * 4)    # par: родители пачки ходов
    per_candidate = NCI * 8 + 2 * 8 + 2 + 8 + 8     # CI, CU, CB, TKI, IDX
    total = W * per_state + L * per_candidate + 2 * (1 << bits) * 8 + (1 << MEMO_BITS) * 8
    total += cells * (5 * 8 + 4 + 8)                # geo, valid, zob_blank
    total += (INFO + PRM + 3 + solver.GPU_BEAM_BATCH) * 8      # info, prm, fprm, plen
    total += (zones or 1) * 8                       # zstart (без spread - одна зона)
    total += 4 * RANGE_BLOCKS * 8                   # RNG
    if zones is not None and zones <= ZONE_BINS:
        total += (L + ZONE_SEGMENT - 1) // ZONE_SEGMENT * zones * 4    # zone_hist
    return total


@contextmanager
def _solver_globals(**values):
    """Временно подменяет глобальные имена solver и возвращает прежние даже при ошибке."""
    saved = {name: getattr(solver, name) for name in values}
    try:
        for name, value in values.items():
            setattr(solver, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(solver, name, value)


def gpu_beams(field, costs, workers, long):
    """Поиски на видеокарте в плане main.py -f для поля field с ценами costs при workers процессах; long - предел
    больше ROUNDS_FORCE_MIN_SECONDS. План строит сам solver._solve_candidates с теми же признаками, что в _solve,
    но без запуска задач и как будто видеокарта есть. Выход: список байт по поискам на видеокарте в порядке плана"""
    solvable = checker.is_solvable(field)
    full, edge, spread, first, auto = solver._plan_modes(field, solvable, True, True, True)
    mean = (sum(map(int, costs)) + 2) // 4      # средние цены плана, как в solver._solve
    parallel = workers > 1 and field.size >= solver.PARALLEL_MIN_CELLS
    plan = []

    def capture(_field, _costs, tasks, *args, **options):
        """Запоминает задачи плана вместо их запуска."""
        plan.extend(tasks)
        return []

    with _solver_globals(_force=True, all_methods=False, gpu_ready=lambda: True, _run_candidate_plan=capture):
        solver._solve_candidates(field, np.asarray(costs, dtype=np.int64), full, True,
                                 object() if parallel else None, edge, spread, first, auto,
                                 search_costs=np.full(4, mean, dtype=np.int64), long_budget=long,
                                 short_winner=True, keep=workers if parallel else 1)
    rows, cols = map(int, field.shape)
    cells = rows * cols
    # зоны разнообразия (spread) - квадраты BEAM_ZONE x BEAM_ZONE, как в solver.beam
    zones = -(-rows // solver.BEAM_ZONE) * -(-cols // solver.BEAM_ZONE)
    found = []
    for _, kind, param in plan:
        if kind == 'reach_gpu':
            # луч по близким фишкам - сразу на всю ширину (states без предела), с разнообразием REACH_SPREAD
            width = max(solver.REACH_MIN_WIDTH, solver.GPU_REACH_STATES // cells)
            spread = solver.REACH_SPREAD
        elif kind == 'rounds' and len(param) == 7 and param[6] is True:
            # первый поиск по очереди (solve_rounds): память - на самую большую ширину first, срок только сужает луч
            _, start, _, _, spread, first_k, _ = param
            width = first_k * solver.ROUNDS_MAX_WIDTH
            if start >= cells:
                # поиск идёт по всему полю: ширина - как в solver.beam по сумме расстояний фишек
                width = min(width, first_k * solver.BEAM_STATES_PER_CELL * cells
                            // (2 * solver._manhattan(field) + 10))
            width = max(1, width)
        else:
            continue
        if width >= solver.GPU_BEAM_MIN_WIDTH and max(rows, cols) <= MAX_LINE:
            found.append(beam_bytes(cells, rows, cols, width, zones if spread else None))
    return found


def board_gpu_beams(path):
    """Поиски на видеокарте поля из файла path для каждого ключа PLAN_KEYS: {ключ: [байт, ...]}"""
    field, costs, _ = process_input_data(path)
    return {key: gpu_beams(field, costs, 2 if key.startswith('parallel') else 1, key.endswith('long'))
            for key in PLAN_KEYS}


def need_bytes(board, settings, limit):
    """Видеопамять запуска поля board (описание с gpu_beams) на ПК с настройками settings и лимитом limit;
    None - на процессоре или без оценки. Поиски плана на видеокарте идут по очереди (пара - второй после первого),
    а память луча освобождается после каждой задачи (CUDA - solver._task отдаёт кэш CuPy драйверу, OpenCL - вместе
    с буферами), поэтому нужен самый большой из них."""
    beams = (board.get('gpu_beams') or {}).get(plan_key(settings['workers'], limit))
    if settings['backend'] == 'cpu' or not beams:
        return None
    return max(beams)


def fits(profile, board, limit):
    """Хватит ли видеопамяти ПК с профилем profile на запуск поля board с лимитом limit. Без оценки поля или
    объёма памяти в профиле ответ - да: решатель всё равно пропустит не поместившийся вариант"""
    need = need_bytes(board, profile['settings'], limit)
    memory = (profile.get('hardware') or {}).get('gpu_memory_bytes')
    return need is None or not memory or need <= memory - RESERVE_BYTES


def shortage_notes(boards, machines):
    """Предупреждения для вывода plan: каким ПК не выдаются измеренные лимиты поля из-за видеопамяти и какие поля
    не помещаются ни на один ПК (их запуски выдаются без учёта памяти, planning.choices_for). Вход: описания полей
    {имя: описание с gpu_beams} и {имя ПК: model.MachineModel}. Выход: список строк"""
    def gib(value, digits=1):
        """ГиБ с digits знаками после запятой (по умолчанию одним), как в остальном русском выводе"""
        return f'{value / GIB:.{digits}f}'.replace('.', ',')

    notes = []
    for name, board in boards.items():
        limits = {host: sorted({p.limit for p in model.predict(board)}) for host, model in machines.items()}
        short = {host: [t for t in found if not fits(machines[host].profile, board, t)]
                 for host, found in limits.items()}
        if not any(short.values()):
            continue
        if not any(set(limits[host]) - set(short[host]) for host in machines):
            notes.append(f'{name}: видеопамяти не хватает ни на одном ПК. Запуски выдаются без её учёта, '
                         f'вариант на видеокарте решатель пропустит')
            continue
        for host, bad in short.items():
            if bad:
                profile = machines[host].profile
                need = need_bytes(board, profile['settings'], bad[-1])
                memory = profile['hardware']['gpu_memory_bytes']
                notes.append(f'{name}: ПК {host} не получает запуски с -t {", ".join(map(str, bad))}: нужно около '
                             f'{gib(need)} ГиБ видеопамяти, у карты {gib(memory)} ГиБ, из них '
                             f'{gib(RESERVE_BYTES, 2)} ГиБ - запас')
    return notes
