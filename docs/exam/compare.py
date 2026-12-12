"""Два независимых часовых зачёта на одном ПК с уже снятым профилем."""
import argparse
from argparse import Namespace
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from defines import DEFAULT_OUT_FNAME_SUFFIX
from tools.solve_all import _kill, cells_of, tests_in
from tools.exam.calibration import watched
from tools.exam.common import CASES, INPUTS, describe, machine_id, write_json
from tools.exam.planning import load_models, plan_exam
from tools.measure import validate_answer
import defines as ud


HOLDOUT = ('split22', 'dense64', 'patch100_02')


def area_groups(sources, hosts):
    """Распределяет поля по убыванию площади на ПК с наименьшим суммарным числом клеток."""
    total = {host: 0 for host in hosts}
    groups = {host: [] for host in hosts}
    for cells, source in sorted(((cells_of(p), p) for p in sources), key=lambda pair: (-pair[0], pair[1].name)):
        host = min(total, key=lambda h: (total[h], h))
        groups[host].append(source)
        total[host] += cells
    return groups


def baseline_args(inputs, settings):
    """Строит аргументы часового solve_all с теми же работниками и устройством, что в профиле."""
    command = ['tools/solve_all.py', str(inputs), '-T', '3600', ud.FORCE_SOLVE_ARG[0],
               ud.PROC_NUM_ARG[0], str(settings['workers'])]
    if settings['backend'] == 'cpu':
        command.append(ud.CPU_SOLVE_ARG[0])
    elif settings['backend'] == 'opencl':
        command.extend([ud.OPENCL_ARG[0], settings['device']])
    return command


def record(source, answer, start, deadline, events):
    """Принимает строго лучшее полное решение поля, если независимая проверка успела к сроку."""
    try:
        result = validate_answer(source, answer, force=True)
    except OSError:
        return None
    except (ValueError, IndexError):
        return False
    now = time.monotonic()
    if now > deadline:
        return False
    if all(e['field'] != source.name or e['F'] < result['F'] for e in events):
        events.append({'field': source.name, 'verified_s': round(now - start, 3), **result})
        print(f"{source.name}: принято F {result['F']} через {now - start:.1f} с", flush=True)
    return True


def baseline(inputs, folder, settings, start, deadline, events):
    """Запускает штатный solve_all и наблюдает опубликованные лучшие ответы до общего дедлайна."""
    cmd = [sys.executable, '-u', *baseline_args(inputs, settings)]
    sources = list(inputs.glob('*.txt'))
    seen = {}
    with (folder / 'baseline.log').open('wb') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}, start_new_session=os.name == 'posix')
        try:
            while time.monotonic() < deadline:
                finished = proc.poll() is not None
                for source in sources:
                    answer = source.with_name(source.name + DEFAULT_OUT_FNAME_SUFFIX)
                    if answer.exists():
                        stat = answer.stat()
                        stamp = stat.st_mtime_ns, stat.st_size
                        if seen.get(answer) != stamp:
                            # На Windows файл может быть временно занят даже после последней записи.
                            if record(source, answer, start, deadline, events) is not None:
                                seen[answer] = stamp
                if finished:
                    if proc.returncode:
                        raise ValueError(f'Ошибка solve_all, код {proc.returncode}')
                    break
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
        finally:
            if proc.poll() is None:
                if os.name == 'posix':
                    # solve_all создаёт отдельную группу процессов для каждого вызова main.py.
                    import psutil
                    for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                _kill(proc)


def planned(inputs, folder, profile, start, deadline, events):
    """Исполняет первый пункт очереди и пересчитывает план после каждой завершённой попытки."""
    args = Namespace(inputs=inputs, state=folder / 'state', profiles=[profile], remaining=3600, answers=[],
                     busy=[], failed=[], allow_skip=False, output=None)
    count = 0
    while time.monotonic() < deadline:
        args.remaining = max(0, int(deadline - time.monotonic()))
        args.output = folder / f'plan-{count:02}.json'
        report = plan_exam(args)
        if not report['rows']:
            break
        row = report['rows'][0]
        cmd = [sys.executable, '-u', *row['argv'][1:]]
        stop = min(deadline, time.monotonic() + row['wall_s']) if row['kind'] == 'first_window' else deadline
        code, _, cut = watched(cmd, stop, folder / f'run-{count:02}.log')
        args.failed = []
        if code == 0 and not cut:
            source, answer = map(Path, row['argv'][2:4])
            if not record(source, answer, start, deadline, events):
                args.failed.append((row['host'], row['field'], row['limit']))
        else:
            args.failed.append((row['host'], row['field'], row['limit']))
        print(f"{count + 1}. {row['field']}, -t {row['limit']}, прошло {time.monotonic() - start:.0f} с", flush=True)
        count += 1


def main():
    """Проверяет отложенные расстановки и сохраняет раздельные журналы и результат каждого часа."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', '--profiles', dest='profiles', nargs='+', type=Path, required=True,
                        help='Профиль этого ПК для прогона или список ПК для разделения по площади')
    parser.add_argument('--output', type=Path, required=True, help='Новый каталог двух зачётов')
    parser.add_argument('--packet', type=Path, help='Свой каталог отложенных полей вместо трёх штатных')
    parser.add_argument('--arm', choices=('baseline', 'plan'), help='Провести только один из двух зачётов')
    parser.add_argument('--prepare-control', action='store_true', help='Подготовить очереди solve_all по числу клеток')
    args = parser.parse_args()
    args.output = args.output.resolve()
    models = load_models(args.profiles)
    sources = [Path(p) for p in tests_in(args.packet)] if args.packet else [INPUTS / (k + '.txt') for k in HOLDOUT]
    if not sources:
        raise ValueError('Пустой контрольный пакет')
    training = {describe(p)['layout'] for p in CASES.values()}
    for source in sources:
        board = describe(source)
        if not board['solvable'] or board['layout'] in training:
            raise ValueError(f'Поле {source.name} нерешаемо или его расстановка попала в калибровку')
    if args.prepare_control:
        if args.arm:
            raise ValueError('Выберите подготовку контроля или проведение зачёта')
        args.output.mkdir(parents=True, exist_ok=False)
        control = {}
        for i, (host, fields) in enumerate(area_groups(sources, models).items(), 1):
            inputs = args.output / f'pc-{i}' / 'inputs'
            inputs.mkdir(parents=True)
            for src in fields:
                shutil.copyfile(src, inputs / src.name)
            control[host] = {'fields': [p.name for p in fields],
                             'argv': ['python', *baseline_args(inputs, models[host].profile['settings'])] if fields else []}
        write_json(args.output / 'control.json', control)
        return
    if len(models) != 1:
        raise ValueError('Для реального прогона укажите один профиль этого ПК')
    model, = models.values()
    identity = machine_id()
    if (model.profile['host'].casefold() != platform.node().casefold()
            or model.profile.get('machine_id', identity) != identity):
        raise ValueError('Для двух зачётов нужен один профиль того ПК, на котором запускается сравнение')
    args.output.mkdir(parents=True, exist_ok=bool(args.arm))
    for arm in ([args.arm] if args.arm else ('baseline', 'plan')):
        folder = args.output / arm
        folder.mkdir(exist_ok=False)
        inputs = folder / 'inputs'
        inputs.mkdir()
        for src in sources:
            shutil.copyfile(src, inputs / src.name)
        events = []
        start = time.monotonic()
        if arm == 'baseline':
            baseline(inputs, folder, model.profile['settings'], start, start + 3600, events)
        else:
            planned(inputs, folder, args.profiles[0], start, start + 3600, events)
        best = {row['field']: row['F'] for row in events}
        result = {'arm': arm, 'budget_s': 3600, 'elapsed_s': round(time.monotonic() - start, 3),
                  'covered': len(best), 'sum_f': sum(best.values()), 'best': best, 'events': events}
        write_json(folder / 'result.json', result)
        print(json.dumps({k: v for k, v in result.items() if k != 'events'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
