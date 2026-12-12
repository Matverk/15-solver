"""main.py с оценками вариантов в рабочих ценах, временем задач и итогами доводки в исходных ценах.
Аргументы - те же, что у main.py, и ещё --trace ФАЙЛ: в файл - когда каждая задача в процессах началась и кончилась,
пробные поиски варианта по скорости (_probe_state: секунд на расположение), что выбрал _auto_first и сколько шли
первые поиски на видеокарте и по скорости (и сколько времени процессора заняли).
    python tools/methods.py in88.txt out88.txt [--cpu] [-t 1800] [--trace trace88.txt]"""
import os
import runpy
import sys
import time
from functools import partial
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, root)
import defines as ud
import solver as sv

start = time.monotonic()
solve = sv.solve
run_plan = sv._run_candidate_plan
run_tasks = sv._run
outer_field = None
outer_costs = None
stage_running = False   # сейчас идёт этап, который печатает report_polish


def numbered_plan(costs, plan):
    """Нумерует задачи одного плана и возвращает их вместе с подписью рабочих цен для журнала."""
    prices = tuple(map(int, costs))
    stage = 'выровненные цены' if outer_costs is not None and prices != outer_costs else 'исходные цены'
    print(f'\n[ПОИСК] {stage}, U/D/L/R = {prices}, задач в плане {len(plan)}', flush=True)
    # Номер связывает каждую оценку с параметрами задачи, в том числе при совпадающих названиях и F.
    numbered = [(f'#{k} {title}', kind, param) for k, (title, kind, param) in enumerate(plan, 1)]
    return numbered, f'{stage} {prices}'


def unnumbered(found):
    """Возвращает победивший путь с исходным названием способа без диагностического номера."""
    return [(moves, name.split(' ', 1)[1]) for moves, name in found]


def report_winner(label, scored, found, scores, short_plan=None):
    """Печатает оценки и подробный вариант. Для short_plan возвращает исходный заголовок задачи победителя."""
    print(f'\n[СПОСОБЫ] {label}, к {time.monotonic() - start:.0f} с дали решения ({len(scored)}):',
          flush=True)
    for value, name in sorted(scored, reverse=True):
        print(f'[СПОСОБЫ] F = {value}: {name}', flush=True)
    if scores is not None:
        scores.extend((value, name.split(' ', 1)[1]) for value, name in scored)
    if not found:
        return found
    moves, name = found[0]
    print(f'[ПОИСК] Победитель плана до общей доводки: {name}, ходов {len(moves)}', flush=True)
    if short_plan is not None:
        # С -f решатель доводит и следующие пути, поэтому названия задач нужны всем.
        return [(moves, short_plan[int(name.split(' ', 1)[0][1:]) - 1][0]) for moves, name in found]
    return unnumbered(found)


def report(field, costs, plan, pool, scores=None, gpu_pair=None, **options):
    """Нумерует задачи единственного плана, печатает оценки и возвращает победителя без номера."""
    if outer_field is not None and field is not outer_field:
        return run_plan(field, costs, plan, pool, scores, gpu_pair, **options)
    numbered, label = numbered_plan(costs, plan)
    if options.get('score_costs') is not None:
        label += f", оценка в исходных ценах {tuple(map(int, options['score_costs']))}"
    scored = []
    short_plan = plan if options.pop('short_winner', False) else None
    found = run_plan(field, costs, numbered, pool, scored, gpu_pair, **options)
    return report_winner(label, scored, found, scores, short_plan)


def task_parameters(kind, param, score_costs=None, mob=0.0):
    """Форматирует параметры задачи для журнала, опуская содержимое готового пути для доводки.
    mob - подвижность поисков по очереди (ключ функции задачи, solver._run_candidate_plan), в журнале - если есть."""
    text = f'finish, исходных ходов {len(param)}' if kind == 'finish' else f'{kind} {param!r}'
    if score_costs is not None:
        text += f', оценка U/D/L/R = {tuple(map(int, score_costs))}'
    if mob:
        text += f', подвижность {mob:g}'
    return text


def timed_candidates(field, costs, kind, param, score_costs=None, mob=0.0):
    """Выполняет задачу луча или другого способа и добавляет к штатному пакету время её работы в секундах.
    mob - подвижность поисков по очереди, как у штатной задачи (solver._run_candidate_plan)."""
    begun = time.monotonic()
    scoring = {} if score_costs is None else {'score_costs': score_costs}
    if mob:
        scoring['mob'] = mob
    result = sv._best_candidates(field, costs, kind, param, **scoring)
    return (*result, time.monotonic() - begun)


def report_tasks(field, costs, tasks, pool=None, on_result=None, **options):
    """Передаёт пакеты задач внешнего плана штатному обработчику, печатая замер работника и его лучшую F."""
    # Задачи поисков по очереди с подвижностью - partial(_best_candidates, mob=...) (solver._run_candidate_plan)
    if field is not outer_field or on_result is None or any(getattr(func, 'func', func) is not sv._best_candidates
                                                           for _, func, _ in tasks):
        return run_tasks(field, costs, tasks, pool, on_result=on_result, **options)

    def accept(index, packet):
        """Передаёт результат задачи index без диагностического поля и без копирования массива ходов."""
        title, func, args = tasks[index]
        label = f'{title} [{task_parameters(*args, **getattr(func, "keywords", {}))}]'
        if packet is None:
            print(f'\n[ЗАДАЧА] {label}: не начата', flush=True)
            on_result(index, None)
            return
        moves, winner, values, elapsed = packet
        value = next((value for variant, value in values if variant == winner), 'нет решения')
        print(f'\n[ЗАДАЧА] {label}: {elapsed:.3f} с, F работника = {value}', flush=True)
        on_result(index, (moves, winner, values))

    # Из работника возвращается одно дополнительное число. Ходы проигравших не пересылаются.
    timed = [(title, partial(timed_candidates, **getattr(func, 'keywords', {})), args)
             for title, func, args in tasks]
    return run_tasks(field, costs, timed, pool, on_result=accept, **options)


def print_polish(title, before, after, old_length, new_length, elapsed, details=''):
    """Печатает исходную и итоговую F, прибавку, длины пути и время одного этапа в секундах."""
    delta = f'{after - before:+d}' if after != before else '0'
    seconds = f'{elapsed:.3f}'.replace('.', ',')
    print(f'\n[ДОВОДКА] {title} | F {before} -> {after} ({delta}) | ходов {old_length} -> {new_length} '
          f'| {seconds} с{details}', flush=True)


def report_polish(operation, title, field, costs, moves, *args, **kwargs):
    """Применяет operation к moves, печатает F внешней доски до и после доводки в исходных ценах.

    Этап, вызванный из другого, отдельно не печатается: окна по всему пути много раз переставляют обходы."""
    global stage_running
    if stage_running or field is not outer_field or kwargs.get('shifted_offset') is not None:
        return operation(field, costs, moves, *args, **kwargs)
    before = sv._score(field, costs, moves, allow_partial=True)
    begun = time.monotonic()
    stage_running = True
    try:
        result = operation(field, costs, moves, *args, **kwargs)
    finally:
        stage_running = False
    elapsed = time.monotonic() - begun
    after = before if result is moves else sv._score(field, costs, result, allow_partial=True)
    print_polish(title, before, after, len(moves), len(result), elapsed)
    return result


def report_finalists(operation, field, costs, paths, pool):
    """Печатает F путей до общей доводки в процессах и итог лучшего. Этапы там не разделяются: известны только
    повысившие F."""
    if field is not outer_field:
        return operation(field, costs, paths, pool)
    before = [sv._score(field, costs, moves) for moves, _ in paths]
    begun = time.monotonic()
    result = operation(field, costs, paths, pool)
    elapsed = f'{time.monotonic() - begun:.3f}'.replace('.', ',')
    print(f'\n[ДОВОДКА] Доводка лучших путей | F до доводки {", ".join(map(str, before))} | {elapsed} с', flush=True)
    if result is None:
        print('[ДОВОДКА] Общая доводка не удалась, лучший путь доводится в основном процессе', flush=True)
    else:
        moves, method, stages = result
        print(f'[ДОВОДКА] Лучший после доводки: {method} | F {sv._score(field, costs, moves)} | ходов {len(moves)} '
              f'| этапы: {", ".join(stages) or "нет"}', flush=True)
    return result


def report_column_order(operation, field, costs, moves, force, until=None, stats=None):
    """Печатает подробности поиска окончания внешней доски и возвращает его штатный ORDER."""
    if field is not outer_field:
        return operation(field, costs, moves, force, until, stats=stats)
    if stats is None:
        stats = sv.columnorder.TailStats()
    begun = time.monotonic()
    result = operation(field, costs, moves, force, until, stats=stats)
    elapsed = time.monotonic() - begun
    if stats.skipped is not None:
        reasons = {'deadline': 'по времени', 'replay_deadline': 'по времени при воспроизведении ORDER',
                   'partial': 'при неполном исходном ORDER'}
        print(f'\n[ДОВОДКА] {sv.STAGE_COLUMN_ORDER} пропущен {reasons[stats.skipped]}', flush=True)
        return result
    points = ','.join(f'{rewind}/{states}/{stop}' for rewind, states, stop in stats.anchors) or 'нет'
    print_polish(sv.STAGE_COLUMN_ORDER, stats.before, stats.after, len(moves), len(result), elapsed,
                 f' | точки={points}')
    if stats.cut is not None:
        # По сохранённому префиксу и прежнему хвосту можно независимо перепроверить прибавку F.
        tail = ' '.join(f'{tile}{ud.intdir2str[d]}' for tile, d in moves[stats.cut:])
        print(f'[ДОВОДКА] {sv.STAGE_COLUMN_ORDER} | исходный хвост от {stats.cut} [{tail}]', flush=True)
    return result


def report_solve(field, costs, *args, **kwargs):
    """Возвращает штатный ORDER и печатает его фактическую F и источник, в том числе при раннем выходе."""
    global outer_field, outer_costs
    if outer_field is not None:
        return solve(field, costs, *args, **kwargs)
    outer_field, outer_costs = field, tuple(map(int, costs))
    try:
        moves = solve(field, costs, *args, **kwargs)
        print(f'[ИТОГ] F = {sv._score(field, costs, moves, allow_partial=True)}, ходов {len(moves)}, метод: {sv.answer_method}',
              flush=True)
        return moves
    finally:
        outer_field = outer_costs = None


def trace(text):
    """Строка в файл METHODS_TRACE: секунды от начала (METHODS_T0, по time.time() - общие часы процессов), номер
    процесса, текст"""
    with open(os.environ['METHODS_TRACE'], 'a', encoding='utf-8') as f:
        f.write(f'{time.time() - float(os.environ["METHODS_T0"]):8.1f} {os.getpid():6d} {text}\n')


def sync():
    """Как процесс ждёт видеокарту (флаги контекста: 4 - засыпает, BLOCKING_SYNC; 0 - сам решает драйвер, обычно
    опрос в цикле)"""
    if sv.opencl_device is not None:
        return f', устройство OpenCL {sv.opencl_device}'
    try:
        from cuda.bindings import driver as cd
        err, flags = cd.cuCtxGetFlags()
        return f', флаги контекста видеокарты {int(flags) & 7}'
    except Exception as e:
        return f', флаги контекста видеокарты не узнать: {type(e).__name__}'


def traced(gpu, force=False, gpu_event=None, device=None):
    """Настраивает работника как solver._quiet с общим событием, выбором GPU и записью задач."""
    sv._quiet(gpu, force, gpu_event, device)
    task, probe, auto, beam = sv._task, sv._probe_state, getattr(sv, '_auto_first', None), sv.beam

    def _task(until, share, begin, func, field, costs, *args):
        what = task_parameters(*args) if len(args) in (2, 3) and isinstance(args[0], str) else repr(args)[:120]
        what += f', U/D/L/R = {tuple(map(int, costs))}'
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
    """Создаёт n процессов с трассировкой и теми же настройками GPU и полноты, что у решателя."""
    return sv.ProcessPoolExecutor(n, sv.multiprocessing.get_context('spawn'), initializer=traced,
                                  initargs=(sv.GPU_BEAM, sv._force, sv.gpu_started, sv.opencl_device))


def main():
    """Запускает обычный CLI с наблюдением за планами, задачами и финальной доводкой внешней доски."""
    args = sys.argv[1:]
    if '--trace' in args:
        k = args.index('--trace')
        os.environ['METHODS_TRACE'], os.environ['METHODS_T0'] = os.path.abspath(args[k + 1]), str(time.time())
        del args[k:k + 2]
        sv._pool = pool
    sv.solve, sv._run_candidate_plan, sv._run = report_solve, report, report_tasks
    sv._polish_finalists = partial(report_finalists, sv._polish_finalists)
    sv._final_polish = partial(report_polish, sv._final_polish, sv.STAGE_DIRECT)
    sv._reverse_polish = partial(report_polish, sv._reverse_polish, sv.STAGE_REVERSE)
    sv._free_tail = partial(report_polish, sv._free_tail, sv.STAGE_FREE_TAIL)
    # Печатаем вклад каждого завершающего этапа только на внешней доске в исходных ценах.
    sv.endsearch.improve_full_tail = partial(report_polish, sv.endsearch.improve_full_tail, sv.STAGE_FULL_TAIL)
    sv.endsearch.improve_inner_windows = partial(report_polish, sv.endsearch.improve_inner_windows, sv.STAGE_INNER_WINDOWS)
    sv.endsearch.improve_closed_loops = partial(report_polish, sv.endsearch.improve_closed_loops, sv.STAGE_LOOP_SWAP)
    sv._rebuild_answer = partial(report_polish, sv._rebuild_answer, sv.STAGE_REBUILD)
    sv._window_answer = partial(report_polish, sv._window_answer, sv.STAGE_PATH_WINDOWS)
    sv._improve_long_windows = partial(report_polish, sv._improve_long_windows, sv.STAGE_LONG_WINDOWS)
    sv.columnorder.improve_tail = partial(report_column_order, sv.columnorder.improve_tail)
    sys.argv = [os.path.join(root, ud.MAIN_SCRIPT)] + args
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    # При spawn измеряемая задача должна импортироваться по имени даже во время подмены __main__ внутри runpy.
    from tools.methods import main
    main()
