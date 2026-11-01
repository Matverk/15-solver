"""Проверка gpubeam без видеокарты: те же ходы лучевого поиска, что у fastbeam.
Запуск: NUMBA_ENABLE_CUDASIM=1 python tools/gpucheck.py (ядра идут в симуляторе numba, медленно)
или на машине с видеокартой: python tools/gpucheck.py [семя] [номера случаев через запятую]"""
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import warnings
import numpy as np
import checker as ch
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
    """Проверка CUDA не должна молча сравнивать CPU с ним же после подмены."""
    if sv.gpubeam is None or not sv.gpubeam.available():
        raise RuntimeError('CUDA недоступна: сравнение CPU/GPU не выполнено')
    return 'симулятор CUDA' if sv.gpubeam.SIM else 'настоящая CUDA'


def run(field, costs, gpu, **kw):
    completed, errors = [], []
    original = None
    if gpu:
        require_backend()
        original = sv.gpubeam.Beam.run

        def checked(self, batch):
            try:
                result = original(self, batch)
                completed.append(int(result[0]))
                return result
            except Exception as exc:
                errors.append(exc)
                raise

        sv.gpubeam.Beam.run = checked
    sv.GPU_BEAM, sv.GPU_BEAM_MIN_WIDTH = gpu, 0
    try:
        board = sv.Board(field, costs)
        t = time.perf_counter()
        sv.beam(board, gpu=gpu, **kw)
    finally:
        if original is not None:
            sv.gpubeam.Beam.run = original
    if gpu and (not sum(completed) or errors):
        raise RuntimeError('GPU-поиск не выполнен или завершился ошибкой; ответ CPU не подтверждает CUDA')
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

if __name__ == '__main__':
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
