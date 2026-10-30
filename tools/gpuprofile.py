"""Где уходит время хода лучевого поиска на видеокарте: по шагам gpubeam.Beam._level - сколько стоит запуск
из Python (без ожидания видеокарты) и сколько шаг идёт целиком (с ожиданием видеокарты после каждого шага).
    python tools/gpuprofile.py in70.txt [--scales 1,16,64] [--secs 20]"""
import argparse
import os
import sys
import time
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import main
import solver as sv
import gpubeam
import gpubench


def profile(field, costs, m, secs):
    k, spread, first = gpubench.first_run(field)
    host, full = defaultdict(float), defaultdict(float)
    levels = {'host': 0, 'full': 0}
    orig = gpubeam.Beam.run
    calls = [0]

    def run(self, batch):
        calls[0] += 1
        if calls[0] <= 10:
            self.mark = None
            return orig(self, batch)
        mode = 'host' if calls[0] % 2 else 'full'
        acc = host if mode == 'host' else full
        sync = gpubeam.xp.cuda.Device().synchronize
        sync()
        last = [time.perf_counter()]

        def mark(name):
            if mode == 'full':
                sync()
            t = time.perf_counter()
            acc[name] += t - last[0]
            last[0] = t
        self.mark = mark
        t0 = time.perf_counter()
        res = orig(self, batch)
        acc['всего (с ожиданием в конце)'] += time.perf_counter() - t0
        levels[mode] += batch
        return res
    gpubeam.Beam.run = run
    try:
        sv.GPU_BEAM, sv.GPU_BEAM_MIN_WIDTH = True, 0
        board = sv.Board(field, costs)
        sv.deadline, sv.reserve = time.monotonic() + secs, 0.0
        sv.beam(board, states=m * first * k * sv.BEAM_STATES_PER_CELL * board.size, far=sv.ROUNDS_VARIANTS[0][0],
                pull=sv.ROUNDS_VARIANTS[0][1], even=True, max_width=m * first * k * sv.ROUNDS_MAX_WIDTH, spread=spread, gpu=True)
    finally:
        gpubeam.Beam.run = orig
    print(f'x{m}: ходов с замером {levels["host"]} (запуск) и {levels["full"]} (целиком), мкс на ход:')
    names = list(dict.fromkeys(list(full) + list(host)))
    for name in names:
        h = 1e6 * host[name] / max(1, levels['host'])
        f = 1e6 * full[name] / max(1, levels['full'])
        print(f'  {name:28s} запуск {h:8.1f}   целиком {f:8.1f}')
    sys.stdout.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('board')
    ap.add_argument('--scales', default='1,16,64')
    ap.add_argument('--secs', type=float, default=20)
    args = ap.parse_args()
    field, costs, _ = main.process_input_data(args.board)
    print(gpubench.gpu_info(), flush=True)
    gpubench.warm_up()
    for m in [int(x) for x in args.scales.split(',')]:
        profile(field, costs, m, args.secs)
