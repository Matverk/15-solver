"""Проверка gpubeam без видеокарты: те же ходы лучевого поиска, что у fastbeam.
Запуск: NUMBA_ENABLE_CUDASIM=1 python tools/gpucheck.py (ядра идут в симуляторе numba, медленно)
или на машине с видеокартой: python tools/gpucheck.py [семя] [номера случаев через запятую]"""
import argparse
from contextlib import ExitStack
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import warnings
from unittest import mock
import numpy as np
import beamprefix
import checker as ch
import defines as ud
import solver as sv


def random_field(rows, cols, rng, shuffle_moves=None):
    if shuffle_moves is None:
        a = rng.permutation(rows * cols)
        return np.where(a == 0, sv.EMPTY, a).reshape(rows, cols)
    a = list(range(1, rows * cols)) + [sv.EMPTY]
    z = rows * cols - 1
    for _ in range(shuffle_moves):
        r, c = divmod(z, cols)
        opts = [(r + dr) * cols + c + dc for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= r + dr < rows and 0 <= c + dc < cols]
        j = opts[rng.integers(len(opts))]
        a[z], a[j] = a[j], a[z]
        z = j
    return np.array(a).reshape(rows, cols)


def require_backend():
    """Возвращает название выбранной реализации и отклоняет подмену проверки GPU поиском на CPU."""
    backend = sv.gpu_backend()
    if sv.opencl_device is not None:
        if not backend.available():
            raise RuntimeError(f'Устройство OpenCL {sv.opencl_device} недоступно')
        return f'OpenCL {sv.opencl_device}, {backend.device_name()}'
    if backend is None or not backend.available():
        raise RuntimeError('CUDA недоступна: сравнение CPU/GPU не выполнено')
    return 'симулятор CUDA' if backend.SIM else 'настоящая CUDA'


def run(field, costs, gpu, **kw):
    completed, errors = [], []
    original = None
    if gpu:
        require_backend()
        backend = sv.gpu_backend()
        original = backend.Beam.run

        def checked(self, batch):
            try:
                result = original(self, batch)
                completed.append(int(result[0]))
                return result
            except Exception as exc:
                errors.append(exc)
                raise

        backend.Beam.run = checked
    sv.GPU_BEAM, sv.GPU_BEAM_MIN_WIDTH = gpu, 0
    try:
        board = sv.Board(field, costs)
        t = time.perf_counter()
        sv.beam(board, gpu=gpu, **kw)
    finally:
        if original is not None:
            backend.Beam.run = original
    if gpu and (not sum(completed) or errors):
        raise RuntimeError('GPU-поиск не выполнен или завершился ошибкой; ответ CPU не подтверждает работу GPU')
    return [tuple(m) for m in board.moves], time.perf_counter() - t


CASES = [   # (строк, столбцов, цены, перемешивание ходами или None, параметры beam)
    (4, 4, (1, 1, 1, 1), None, dict(max_width=16)),
    (5, 5, (2, 1, 1, 1), None, dict(max_width=24)),
    (6, 6, (1, 1, 1, 1), None, dict(max_width=32, far=0.1, pull=1.0, even=True)),
    (6, 7, (1, 2, 3, 1), None, dict(max_width=32, far=0.2, pull=0.5, even=True, spread=4)),
    (5, 6, (1, 1, 1, 1), None, dict(max_width=24, defect=None)),
    (8, 8, (1, 1, 1, 1), 300, dict(max_width=20, spread=2, far=0.1, pull=0.25, even=True)),
    (3, 9, (3, 1, 2, 2), None, dict(max_width=30, far=0.3)),
]


class TracePrefix(beamprefix.BeamPrefix):
    """Сохраняет перед распаковкой точные ссылки, направления и метки каждого кандидата уровня."""

    def __init__(self, field, costs, force, level_times=None):
        """Готовит трассу корневого луча поля field с исходными ценами costs и режимом полноты force."""
        super().__init__(field, costs, force, beamprefix.BY_BOUND if force else beamprefix.BY_SCORE)
        self.history = []
        self.level_times = level_times

    def retain(self, encoded, kind, depth):
        """Сохраняет копию encoded уровня depth и возвращает штатные ссылки типа kind."""
        self.history.append(encoded.copy())
        links = super().retain(encoded, kind, depth)
        if self.level_times is not None:
            self.level_times.append(time.perf_counter())
        return links


def trace_backend(label, selector, field, costs, options, force, levels, adapt=False, level_times=None):
    """Возвращает ссылки, пути и время для реализации label на одном поле при фиксированном объёме работы."""
    trace = TracePrefix(field, costs, force, level_times)
    use_gpu = label in ('CUDA', 'OpenCL')
    if label == 'Numba' and sv.fastbeam is None:
        raise RuntimeError('Для сравнения требуется Numba')
    with ExitStack() as stack:
        stack.enter_context(mock.patch.multiple(sv, opencl_device=selector, FAST_BEAM=label != 'NumPy',
                            GPU_BEAM=False, GPU_BEAM_MIN_WIDTH=0, GPU_BEAM_BATCH=1, FAST_BEAM_BATCH=1,
                            BEAM_SEEN_GENERATION=7, deadline=None))
        # Параметр levels запрещает штатный GPU. Останавливаем общий цикл после заданного числа
        # пройденных уровней; пачка из одного уровня даёт всем устройствам одинаковый объём работы.
        stack.enter_context(mock.patch.object(sv, '_late', side_effect=lambda *args: len(trace.history) >= levels))
        if use_gpu:
            require_backend()
        if use_gpu and sv.gpu_backend().SIM:
            raise RuntimeError('Для сравнения требуется настоящая видеокарта')
        if adapt:
            def change_width(self, depth, states):
                """Задаёт следующий предел по глубине depth; число состояний states на расписание не влияет."""
                self.limit = min(self.width, (24, 9, 17, 3, 32, 12)[depth // 5 % 6])
                return self.limit
            stack.enter_context(mock.patch.object(sv._WidthAdapt, 'step', change_width))
            options = dict(options, until=(time.monotonic() + 10**6, 20, 2))
        token = beamprefix.current.set(trace)
        stack.callback(beamprefix.current.reset, token)
        moves, elapsed = run(field, costs, use_gpu, **options)
    if not trace.history:
        raise RuntimeError(f'{label}: не выполнено ни одного уровня')
    ch.check_order(field, costs, moves)
    return trace.history, (moves, trace.path, trace.goal_path), elapsed


def compare_trace(reference, result, name):
    """Сверяет историю и пути result с reference, указывает первый отличающийся уровень и кандидата."""
    expected, actual = reference[0], result[0]
    for depth, (a, b) in enumerate(zip(expected, actual), 1):
        if len(a) != len(b):
            raise ValueError(f'{name}, уровень {depth}: выбрано {len(b)} вместо {len(a)}')
        if not np.array_equal(a, b):
            i = int(np.flatnonzero(a != b)[0])
            raise ValueError(f'{name}, уровень {depth}, кандидат {i}: ссылка {int(b[i]):#x} вместо {int(a[i]):#x}')
    if len(expected) != len(actual) or reference[1] != result[1]:
        raise ValueError(f'{name}: различаются число уровней или восстановленные пути')


def compare_devices(args):
    """Сравнивает CPU, настоящую CUDA и выбранные в args устройства OpenCL на одинаковых полях.
    Без CUDA, например на ПК только с видеокартой AMD, устройства OpenCL сверяются с NumPy и Numba."""
    if not args.opencl:
        raise ValueError(f'Для сравнения укажите хотя бы одно устройство через {ud.OPENCL_ARG[0]} ПЛАТФОРМА:УСТРОЙСТВО')
    backends = [('NumPy', None), ('Numba', None)]
    if sv.gpubeam is not None and sv.gpubeam.available():
        backends.append(('CUDA', None))
    else:
        print('CUDA недоступна, OpenCL сверяется с NumPy и Numba', flush=True)
    for selector in dict.fromkeys(args.opencl):
        print(f'{selector}: {sv._opencl_backend(selector).device_name()}', flush=True)
        backends.append(('OpenCL', selector))
    cases = CASES + [(3, 70, (0, 2, 0, 7), None, dict(max_width=17, reach=4, spread=4, even=True)),
                     (4, 4, (0, 0, 0, 0), 1, dict(max_width=9)),
                     (8, 8, (0, 0, 3, 8), 50, dict(max_width=32, spread=4, far=0.1, even=True))]
    adaptive_case = len(cases) - 1
    # При ширине один корню всё ещё нужны четыре слота. Добавление в конец сохраняет
    # номера и случайные поля уже существующих проверок.
    cases += [(4, 5, (0, 7, 1, 2), None, dict(max_width=1)),
              (5, 4, (3, 3, 3, 3), None, dict(max_width=2, even=True, spread=4))]
    cases += [(6, 7, (2, 2, 2, 2), None, dict(max_width=32, spread=8, even=True, pull=1., divert=(8, 4))),
              (5, 6, (0, 3, 1, 0), None, dict(max_width=5, divert=(7, 3)))]
    rng = np.random.default_rng(args.seed)
    selected = set(range(len(cases))) if args.cases is None else {int(i) for i in args.cases.split(',')}
    if selected - set(range(len(cases))):
        raise ValueError('Номер случая за пределами набора')
    for index, (rows, cols, prices, mix, options) in enumerate(cases):
        field = random_field(rows, cols, rng, mix)
        if index not in selected:
            continue
        costs = np.array(prices)
        options = dict(options, states=10**9)
        if 'defect' in options and not ch.is_solvable(field):
            options['defect'] = sv.defect_cells(field, costs)[0]
        for adapt in ((False, True) if index == adaptive_case else (False,)):
            reference = None
            for label, selector in backends:
                # NumPy оставляет стартовую ширину постоянной, изменение ширины проверяем по Numba.
                if adapt and label == 'NumPy':
                    continue
                name = label if selector is None else f'{label} {selector}'
                result = trace_backend(label, selector, field, costs, options, bool(index % 2), args.levels, adapt)
                if reference is None:
                    reference = result
                else:
                    compare_trace(reference, result, name)
                print(f'{index} {rows}x{cols} {prices}, {name}, смена ширины {int(adapt)}: '
                      f'{len(result[0])} уровней, {len(result[1][0])} ходов, {result[2]:.3f} с', flush=True)

if __name__ == '__main__':
    if '--compare' in sys.argv:
        parser = argparse.ArgumentParser(description='Сверка ходов и родителей луча на реальных видеокартах')
        parser.add_argument('--compare', action='store_true')
        parser.add_argument(*ud.OPENCL_ARG, dest='opencl', action='append')
        parser.add_argument('--seed', type=int, default=1)
        parser.add_argument('--levels', type=int, default=48)
        parser.add_argument('--cases')
        options = parser.parse_args()
        if options.levels < 1:
            parser.error('Число уровней должно быть положительным')
        compare_devices(options)
        print('Ходы, родители и префиксы совпали')
        sys.exit(0)
    print(f'Проверяется: {require_backend()}', flush=True)
    warnings.simplefilter('ignore', RuntimeWarning)    # переполнения uint64 в хешах симулятора - так и задумано
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    picked = [int(i) for i in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(len(CASES))
    bad = 0
    for rows, cols, costs, mix, kw in (CASES[i] for i in picked):
        field = random_field(rows, cols, rng, mix)
        kw = dict(kw, states=10**9)
        if not ch.is_solvable(field) and 'defect' in kw:
            kw['defect'] = sv.defect_cells(field, np.array(costs))[0]
        cpu, tc = run(field, np.array(costs), False, **kw)
        gpu, tg = run(field, np.array(costs), True, **kw)
        same = cpu == gpu
        bad += not same
        print(f'{rows}x{cols} {costs} {kw}: ходов {len(cpu)} / {len(gpu)}, {"те же" if same else "РАЗНЫЕ"}'
              f' ({tc:.1f} с / {tg:.1f} с)', flush=True)
    print('всё сошлось' if not bad else f'разошлось: {bad}')
    sys.exit(1 if bad else 0)
