"""Диагностическая оболочка main.py; алгоритмы и параметры решателя не меняет.

Обычно вызывается из measure.py. Подробные замеры включаются отдельно от
измерения скорости: синхронизация CUDA меняет время выполнения поиска.
"""
from __future__ import annotations

import atexit
from collections import defaultdict
from contextlib import contextmanager
import functools
import json
import os
from pathlib import Path
import runpy
import sys
import time

_installed = False
_quiet_original = None
_stats = defaultdict(lambda: {'calls': 0, 'seconds': 0.0, 'exclusive_seconds': 0.0})
_stack = []
_used_gpu = False
_profile = False
_events = None


def emit(kind, **data):
    if _events is not None:
        with _events.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'kind': kind, 'pid': os.getpid(), 'time': time.time(), **data},
                                    ensure_ascii=False) + '\n')


def snapshot():
    emit('stats', functions=dict(_stats))
    try:
        if os.name == 'nt':
            import psutil
            rss = psutil.Process().memory_info().peak_wset / 2**20
        else:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == 'darwin' else 1024)
        emit('memory_self', peak_rss_mib=rss)
    except (ImportError, AttributeError, OSError):
        emit('memory_self', peak_rss_mib=None)


@contextmanager
def span(name, timeline=False):
    frame = [time.perf_counter(), 0.0]
    _stack.append((name, frame))
    if timeline:
        emit('begin', name=name)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - frame[0]
        _stack.pop()
        stat = _stats[name]
        stat['calls'] += 1
        stat['seconds'] += elapsed
        stat['exclusive_seconds'] += max(0.0, elapsed - frame[1])
        if _stack:
            _stack[-1][1][1] += elapsed
        if timeline:
            emit('end', name=name, seconds=elapsed)


def init_worker(*args):
    """Сохраняет исходный initializer и его аргументы, включая режим полной сборки."""
    import solver as sv
    (_quiet_original or sv._quiet)(*args)
    install()


def install():
    global _installed, _quiet_original, _events, _profile
    if _installed:
        return
    _installed = True
    import solver as sv
    _events = Path(os.environ['SOLVER_MEASURE_EVENTS']) / f'{os.getpid()}.jsonl'
    _profile = os.environ.get('SOLVER_MEASURE_PROFILE') == '1'
    _quiet_original, sv._quiet = sv._quiet, init_worker
    atexit.register(snapshot)

    if _profile:
        def wrap(name, original):
            @functools.wraps(original)
            def measured(*args, **kwargs):
                # _solve_general применяется также к остаткам после поиска.
                label = 'initial' if name == '_solve_general' and _stack and _stack[-1][0] == 'solve' else name
                with span(label, timeline=name in ('solve', '_solve_general', '_task')):
                    result = original(*args, **kwargs)
                if name in ('solve', '_task'):
                    snapshot()
                return result
            return measured

        for name in ('solve', '_solve_general', '_task', 'construct', 'polish', 'deep_polish',
                     'beam', 'exact_search', 'unwind'):
            setattr(sv, name, wrap(name, getattr(sv, name)))
        if sv.fastbeam is not None:
            from numba.core.dispatcher import Dispatcher
            Dispatcher._compile_for_args = wrap('jit_or_cache_load', Dispatcher._compile_for_args)

    gpu = sv.gpubeam
    if gpu is not None:
        original_run = gpu.Beam.run

        def sync():
            if not gpu.SIM:
                with span('gpu_wait'):
                    gpu.xp.cuda.Device().synchronize()

        def gpu_run(self, batch):
            global _used_gpu
            try:
                if _profile:
                    sync()
                    with span('gpu_search'):
                        result = original_run(self, batch)
                else:
                    result = original_run(self, batch)
                if result[0] > 0 and not _used_gpu:
                    _used_gpu = True
                    device = None
                    if not gpu.SIM:
                        try:
                            props = gpu.xp.cuda.runtime.getDeviceProperties(gpu.xp.cuda.runtime.getDevice())
                            device = props['name']
                            if isinstance(device, bytes):
                                device = device.decode(errors='replace')
                        except Exception as exc:
                            emit('gpu_identity_error', error=str(exc))
                    emit('gpu_used', steps=int(result[0]), simulation=bool(gpu.SIM), device=device)
                return result
            except Exception as exc:
                emit('gpu_error', error=f'{type(exc).__name__}: {exc}')
                raise

        original_init = gpu.Beam.__init__

        def gpu_init(self, *args, **kwargs):
            try:
                if _profile:
                    with span('gpu_setup'):
                        original_init(self, *args, **kwargs)
                        sync()
                else:
                    original_init(self, *args, **kwargs)
            except Exception as exc:
                emit('gpu_error', error=f'{type(exc).__name__}: {exc}')
                raise

        gpu.Beam.run, gpu.Beam.__init__ = gpu_run, gpu_init
        if _profile:
            original_host = gpu._host

            def host(array):
                # Ожидание предыдущих ядер отделено от копирования массива.
                sync()
                with span('d2h_copy'):
                    result = original_host(array)
                _stats['d2h_copy']['bytes'] = _stats['d2h_copy'].get('bytes', 0) + int(array.nbytes)
                return result

            gpu._host = host
    try:
        import psutil
        observed_exe = psutil.Process().exe()
        visible = os.path.normcase(os.path.realpath(observed_exe)) == os.path.normcase(os.path.realpath(sys.executable))
    except Exception:
        observed_exe, visible = None, False
    emit('ready', profile=_profile, numba=sv.fastbeam is not None,
         simulation=os.environ.get('NUMBA_ENABLE_CUDASIM') == '1', process_memory_visible=visible,
         observed_executable=observed_exe, python_executable=sys.executable)


def main():
    repo, events, profile, *arguments = sys.argv[1:]
    sys.path.insert(0, repo)
    os.environ['SOLVER_MEASURE_EVENTS'] = events
    os.environ['SOLVER_MEASURE_PROFILE'] = profile
    # Каноническое имя модуля необходимо для initializer при spawn.
    import measure_run
    measure_run.install()
    sys.argv = [str(Path(repo) / 'main.py'), *arguments]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
