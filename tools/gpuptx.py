"""Проверка без видеокарты, что ядра gpubeam компилируются для неё (типы, PTX): лучевой поиск на малом поле
с ядрами-заглушками, каждое ядро компилируется с типами своих аргументов. Нужен numba-cuda с NVVM
(pip install numba-cuda[cu12]). Запуск: python tools/gpuptx.py"""
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import numba
from numba import cuda
import numba.cuda.dispatcher
import gpubeam


class FakeDevice:   # устройства нет: вспомогательные функции ядер компилируются для sm_89 (RTX 40xx)
    compute_capability = (8, 9)


numba.cuda.dispatcher.get_current_device = FakeDevice
import solver as sv

done = {}


class Stub:
    def __init__(self, name, kernel):
        self.name, self.kernel = name, kernel

    def __getitem__(self, config):
        def launch(*args):
            if self.name not in done:
                types = tuple(numba.typeof(a) for a in args)
                t = time.perf_counter()
                ptx, _ = cuda.compile_ptx(self.kernel.py_func, types, cc=(8, 9))
                done[self.name] = len(ptx)
                print(f'{self.name}: PTX {len(ptx)} байт, {time.perf_counter() - t:.1f} с', flush=True)
        return launch


gpubeam.xp = np
gpubeam._dev = lambda a: a
gpubeam._host = np.array
gpubeam.available = lambda: True
gpubeam._limit_memory = lambda: None    # предел кэша памяти CuPy: у numpy вместо CuPy его нет
for name in dir(gpubeam):
    if name.startswith('k_'):
        setattr(gpubeam, name, Stub(name, getattr(gpubeam, name)))
sv.GPU_BEAM, sv.GPU_BEAM_MIN_WIDTH = True, 0


def sort_stub(self, key, order, out, n):
    """Сортировка без thrust: только ядра вокруг неё"""
    k, dk = self.rows[key]
    tmp = self.TKU if k.dtype == np.uint64 else self.TKI
    if order is None:
        gpubeam.k_copy_key[1, 1](dk, tmp, n)
    else:
        gpubeam.k_gather[1, 1](dk, self.rows[order][1], tmp, n)
        gpubeam.k_compose[1, 1](self.rows[order][1], self.IDX, self.rows[out][1], n)


gpubeam.Beam._sort = sort_stub
for spread in (0, 4):
    board = sv.Board(np.where(np.arange(36).reshape(6, 6)[::-1] == 0, sv.EMPTY, np.arange(36).reshape(6, 6)[::-1]),
                     np.array((1, 1, 1, 1)))
    sv.deadline = time.monotonic() + 1
    sv.reserve = 0
    sv.beam(board, max_width=16, states=10**9, far=0.1, pull=1.0, even=True, spread=spread, gpu=True,
            until=(time.monotonic() + 1, 8, 2) if spread else None)   # с разнообразием - и ширина к сроку
missing = [n for n in dir(gpubeam) if n.startswith('k_') and n not in done]
print('не вызваны:', missing)
