"""main.py с выводом F каждого способа решения (не только лучшего): какие способы что дали в пределе времени.
Аргументы - те же, что у main.py, и ещё --trace ФАЙЛ: в файл - когда каждая задача в процессах началась и кончилась,
пробные поиски варианта по скорости (_probe_state: секунд на расположение), что выбрал _auto_first и сколько шли
первые поиски на видеокарте и по скорости (и сколько времени процессора заняли).
    python tools/methods.py in88.txt out88.txt [--cpu] [-t 1800] [--trace trace88.txt]"""
import os
import runpy
import sys
import time
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, root)
import solver as sv

start = time.monotonic()
candidates = sv._solve_candidates


def report(field, costs, *args, **kwargs):
    """Возвращает лучший ответ для field и costs, печатая оценки всех вариантов без хранения их путей."""
    scored = []
    # Для полного отчёта достаточно оценок: сами проигравшие пути могут занимать гигабайты.
    found = candidates(field, costs, *args, scores=scored, **kwargs)
    scored.sort(reverse=True)
    print(f'\n[СПОСОБЫ] к {time.monotonic() - start:.0f} с дали решения ({len(scored)}):', flush=True)
    for value, name in scored:
        print(f'[СПОСОБЫ] F = {value}: {name}', flush=True)
    return found


def trace(text):
    """Строка в файл METHODS_TRACE: секунды от начала (METHODS_T0, по time.time() - общие часы процессов), номер
    процесса, текст"""
    with open(os.environ['METHODS_TRACE'], 'a', encoding='utf-8') as f:
        f.write(f'{time.time() - float(os.environ["METHODS_T0"]):8.1f} {os.getpid():6d} {text}\n')


def sync():
    """Как процесс ждёт видеокарту (флаги контекста: 4 - засыпает, BLOCKING_SYNC; 0 - сам решает драйвер, обычно
    опрос в цикле)"""
    try:
        from cuda.bindings import driver as cd
        err, flags = cd.cuCtxGetFlags()
        return f', флаги контекста видеокарты {int(flags) & 7}'
    except Exception as e:
        return f', флаги контекста видеокарты не узнать: {type(e).__name__}'


def traced(gpu, force=False):
    """Начало процесса для способов решения (как solver._quiet) с записью задач и выбора варианта по скорости"""
    sv._quiet(gpu, force)
    task, probe, auto, beam = sv._task, sv._probe_state, getattr(sv, '_auto_first', None), sv.beam

    def _task(until, share, begin, func, field, costs, *args):
        what = repr(args)[:120]
        trace(f'начало {what}')
        t, cpu = time.monotonic(), time.process_time()
        result = task(until, share, begin, func, field, costs, *args)
        trace(f'конец за {time.monotonic() - t:.0f} с (процессора {time.process_time() - cpu:.0f} с) {what}')
        return result

    def _probe_state(*args, **kwargs):
        t = time.monotonic()
        state = probe(*args, **kwargs)
        trace(f'проба за {time.monotonic() - t:.1f} с: {state} с на расположение')
        return state

    def _auto_first(*args, **kwargs):
        chosen = auto(*args, **kwargs)
        shown = chosen if chosen is None else tuple(round(v - time.monotonic(), 1) if isinstance(v, float) else v
                                                    for v in chosen)
        trace(f'_auto_first (срок - секунд от сейчас): {shown}')
        return chosen

    def _beam(board, *args, **kwargs):
        first = kwargs.get('gpu') or kwargs.get('until') is not None    # первый поиск на видеокарте или по скорости
        t, cpu = time.monotonic(), time.process_time()
        levels = beam(board, *args, **kwargs)
        if first:
            trace(f'первый поиск {"на видеокарте" if kwargs.get("gpu") else "по скорости"} {board.rows} x '
                  f'{board.cols}: {levels} ходов за {time.monotonic() - t:.0f} с (процессора '
                  f'{time.process_time() - cpu:.0f} с){sync() if kwargs.get("gpu") else ""}')
        return levels

    sv._task, sv._probe_state, sv.beam = _task, _probe_state, _beam
    if auto is not None:
        sv._auto_first = _auto_first


def pool(n):
    return sv.ProcessPoolExecutor(n, sv.multiprocessing.get_context('spawn'), initializer=traced,
                                  initargs=(sv.GPU_BEAM, sv._force))


if __name__ == '__main__':   # процессы способов решения (spawn) загружают этот файл не как __main__
    sv._solve_candidates = report
    args = sys.argv[1:]
    if '--trace' in args:
        k = args.index('--trace')
        os.environ['METHODS_TRACE'], os.environ['METHODS_T0'] = os.path.abspath(args[k + 1]), str(time.time())
        del args[k:k + 2]
        # задачи процессам передаются по имени функции: initializer - из модуля methods, а не __main__ (его на время
        # main.py подменяет runpy)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import methods
        sv._pool = methods.pool
    sys.argv = [os.path.join(root, 'main.py')] + args
    runpy.run_path(sys.argv[0], run_name='__main__')
