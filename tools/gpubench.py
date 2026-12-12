"""Опыт: лучевой поиск на видеокарте (gpubeam) против процессора (fastbeam).

speed - первый поиск варианта "поиски по очереди с широким первым поиском" (как ROUNDS_WIDE_FIRST_RUNS) на поле
из файла: на процессоре и на видеокарте с лучом в 1, 2, 4, ... раз шире, по --secs секунд каждый. Выводит ширину
луча, ходов за секунду, время хода и насколько уменьшилась сумма расстояний фишек до мест. Ходов у поиска примерно
столько же при любой ширине, так что "во сколько раз шире луч за то же время" - наибольший множитель, при котором
ход на видеокарте не дольше хода на процессоре.
    python tools/gpubench.py speed in70.txt [--secs 60] [--scales 1,2,4,8,16,32]

f - весь вариант (_big_variant) с пределом времени, как в main.py: F лучшего его решения. --scale - во сколько раз
шире первый поиск на видеокарте (0 - на процессоре, как сейчас; с --cpu - шире, но на процессоре). Вариант на процессоре и на видеокарте можно
запускать одновременно (в двух окнах): на видеокарте процессу нужно одно ядро.
    python tools/gpubench.py f in70.txt --scale 8 [--minutes 30]"""
import argparse
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import checker as ch
import defines as ud
import main
import solver as sv


def first_run(field):
    """(во сколько раз шире луч, spread, first) самого широкого первого поиска на этом поле (_wide_first_runs или
    _first_runs)"""
    start = min(field.size, sv.ROUNDS_FIRST_MAX_CELLS)
    runs = sv._wide_first_runs(start) + sv._first_runs(start)
    return max(runs, key=lambda r: r[2])


def gpu_info():
    import gpubeam
    if not gpubeam.available():
        return 'видеокарты нет (или нет numba-cuda / cupy)'
    from numba import cuda
    dev = cuda.get_current_device()
    free, total = gpubeam.xp.cuda.runtime.memGetInfo()
    return f'{dev.name.decode() if isinstance(dev.name, bytes) else dev.name}, память {free / 2**30:.1f} из {total / 2**30:.1f} ГБ свободна'


def warm_up():
    """Компиляция ядер (numba кэширует их на диске, но первый вызов всё равно дольше)"""
    sv.GPU_BEAM, sv.GPU_BEAM_MIN_WIDTH = True, 0
    rng = np.random.default_rng(0)
    a = rng.permutation(36)
    board = sv.Board(np.where(a == 0, sv.EMPTY, a).reshape(6, 6), np.array((1, 1, 1, 1)))
    sv.deadline, sv.reserve = time.monotonic() + 30, 0.0
    t = time.perf_counter()
    sv.beam(board, max_width=64, states=10**9, far=0.1, pull=1.0, even=True, spread=4, gpu=True)
    print(f'видеокарта готова за {time.perf_counter() - t:.1f} с', flush=True)


def speed(args):
    field, costs, _ = main.process_input_data(args.board)
    k, spread, first = first_run(field)
    print(f'поле {field.shape[0]} x {field.shape[1]}, первый поиск: first {first}, spread {spread}', flush=True)
    import fastbeam
    import gpubeam
    stat = dict(t=0.0, steps=0, width=0)
    orig_levels, orig_run = fastbeam.levels, gpubeam.Beam.run

    def levels(*a):
        t = time.perf_counter()
        orig_levels(*a)
        stat['t'] += time.perf_counter() - t
        stat['steps'] += int(a[24][fastbeam.STEPS])
        stat['width'] = a[0].shape[0]

    def run(self, batch):
        t = time.perf_counter()
        res = orig_run(self, batch)
        stat['t'] += time.perf_counter() - t
        stat['steps'] += res[0]
        stat['width'] = self.width
        return res
    fastbeam.levels, gpubeam.Beam.run = levels, run
    if not args.gpu_only:
        configs = [(False, 1)]
    else:
        configs = []
    if gpubeam.available():
        print(gpu_info(), flush=True)
        warm_up()
        configs += [(True, m) for m in args.scales]
    else:
        print(gpu_info())
    rows = []
    for gpu, m in configs:
        sv.GPU_BEAM, sv.GPU_BEAM_MIN_WIDTH = gpu, 0
        board = sv.Board(field, costs)
        before = board.route_distance() // sv.COST_SCALE
        stat.update(t=0.0, steps=0, width=0)
        sv.deadline, sv.reserve = time.monotonic() + args.secs, 0.0
        sv.interrupted = False
        t = time.perf_counter()
        sv.beam(board, states=m * first * k * sv.BEAM_STATES_PER_CELL * board.size, far=sv.ROUNDS_VARIANTS[0][0],
                pull=sv.ROUNDS_VARIANTS[0][1], even=True, max_width=m * first * k * sv.ROUNDS_MAX_WIDTH,
                spread=spread if not args.scale_spread else spread * m, gpu=gpu)
        total = time.perf_counter() - t
        after = board.route_distance() // sv.COST_SCALE
        steps = max(1, stat['steps'])
        ms = 1000 * stat['t'] / steps
        rows.append((gpu, m, stat['width'], steps, ms))
        print(f'{"видеокарта" if gpu else "процессор "} x{m:<3} луч {stat["width"]:>7}: ходов {steps:>7} за {total:5.1f} с,'
              f' {ms:7.3f} мс на ход, сумма расстояний {before} -> {after} (-{before - after},'
              f' {(before - after) / total:.0f} в секунду)', flush=True)
    cpu = [r for r in rows if not r[0]]
    if cpu and len(cpu) < len(rows):
        base = cpu[0][4]
        fit = [r[1] for r in rows if r[0] and r[4] <= base]
        print(f'ход на процессоре {base:.3f} мс; на видеокарте не дольше - при луче до x{max(fit)}' if fit else
              f'ход на процессоре {base:.3f} мс; на видеокарте все ходы дольше')


def f_run(args):
    field, costs, _ = main.process_input_data(args.board)
    k, spread, first = first_run(field)
    sv.GPU_BEAM = args.scale > 0 and not args.cpu
    if sv.GPU_BEAM:
        print(gpu_info(), flush=True)
        warm_up()
        sv.GPU_BEAM_MIN_WIDTH = args.min_width
    m = max(1, args.scale)
    start = min(field.size, sv.ROUNDS_FIRST_MAX_CELLS)
    print(f'поле {field.shape[0]} x {field.shape[1]}: вариант (луч x{k}, spread {spread}, first {first} x{m}),'
          f' предел {args.minutes} мин, {"видеокарта" if sv.GPU_BEAM else "процессор"}', flush=True)
    t0 = time.monotonic()
    sv.deadline, sv.reserve = t0 + 60 * args.minutes, args.reserve
    sv.interrupted = False
    found = sv._big_variant('rounds', field, costs, (k, start, sv.ROUNDS_SWEEPS, True, spread, first * m, sv.GPU_BEAM))
    best = None
    for moves in found:
        if moves is None:
            continue
        moves = sv.best_prefix(field, costs, moves)
        F = sv._score(field, costs, moves)
        if best is None or F > best[0]:
            best = (F, moves)
    res = ch.check_order(field, costs, best[1])
    print(f'F = {res.target} (проверено), ходов {len(best[1])}, {time.monotonic() - t0:.0f} с,'
          f' предел времени {"оборвал поиски" if sv.interrupted else "не понадобился"}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=('speed', 'f'))
    ap.add_argument('board')
    ap.add_argument('--secs', type=float, default=60, help='speed: секунд на каждый замер')
    ap.add_argument('--scales', default='1,2,4,8,16,32', help='speed: во сколько раз шире луч на видеокарте')
    ap.add_argument('--gpu-only', action='store_true', help='speed: без замера на процессоре')
    ap.add_argument('--scale-spread', action='store_true', help='speed: spread тоже шире (зон больше, в зоне - столько же)')
    ap.add_argument('--scale', type=int, default=0, help='f: во сколько раз шире первый поиск на видеокарте; 0 - процессор')
    ap.add_argument(*ud.CPU_SOLVE_ARG, dest='cpu', action='store_true', help='f: первый поиск шире в --scale раз, но на процессоре')
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--reserve', type=float, default=40, help='f: запас на доделку, с (как reserve в solver)')
    ap.add_argument('--min-width', type=int, default=sv.GPU_BEAM_MIN_WIDTH, help='f: луч уже - на процессоре')
    args = ap.parse_args()
    args.scales = [int(x) for x in args.scales.split(',')]
    speed(args) if args.mode == 'speed' else f_run(args)
