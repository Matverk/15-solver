"""Сравнение CPU/GPU на одинаковых входах без изменений алгоритмов решателя.

python tools/measure.py benchmarks/cases --seconds 60 --repeats 3 --profile
Без RTX 5070 Ti серия с GPU не начинается. Для отдельной проверки CPU:
python tools/measure.py benchmarks/cases --backends cpu --seconds 5
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import checker as ch
import defines as ud
import main as solver_main
import numpy as np


def command_info(command, cwd=None):
    try:
        p = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=5)
        return {'returncode': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'returncode': None, 'stdout': '', 'stderr': str(exc)}


def environment(repo):
    packages = {}
    for name in ('numpy', 'colorama', 'numba', 'llvmlite', 'numba-cuda', 'cupy-cuda12x', 'psutil'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': sys.version, 'executable': sys.executable, 'hostname': platform.node(),
            'platform': platform.platform(), 'processor': platform.processor(), 'packages': packages,
            'repo': str(repo), 'commit': command_info(['git', 'rev-parse', 'HEAD'], repo),
            'status': command_info(['git', 'status', '--porcelain'], repo),
            'nvidia_smi': command_info(['nvidia-smi']),
            'gpu_inventory': command_info(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
                                            '--format=csv,noheader,nounits'])}


def require_gpu(info, expected):
    if os.environ.get('NUMBA_ENABLE_CUDASIM') == '1':
        raise ValueError('Симулятор CUDA не подходит для измерения производительности')
    inventory = info['gpu_inventory']
    if inventory['returncode'] != 0 or expected.lower() not in inventory['stdout'].lower():
        raise ValueError(f'nvidia-smi не подтвердил {expected}. CPU/GPU-сравнение не начато')


def validate_answer(source, answer, force):
    """Каждый ход проверяется checker; поле, цены и записанная F — отдельно."""
    field, costs, _ = solver_main.process_input_data(source)
    text = answer.read_text(encoding='utf-8-sig')
    words = ' '.join(line.partition(ud.COMMENT)[0] for line in text.splitlines()).split()
    if words.count(ud.ORDER_BLOCK_KW) != 1 or not words or words[-1] != ud.BLOCK_END:
        raise ValueError('Отсутствует завершённый блок ORDER')
    saved_field, saved_costs, order = solver_main.process_input_data(answer)
    if not np.array_equal(field, saved_field) or not np.array_equal(costs, saved_costs):
        raise ValueError('Ответ относится к другому полю или другим ценам')
    result = ch.check_order(field, costs, order)
    header = re.search(rf'^{re.escape(ud.COMMENT)} {re.escape(ud.ANSWER_F_LABEL)}\s*(-?\d+)\s*$', text, re.M)
    if header is None or int(header[1]) != result.target:
        raise ValueError('Записанная F не совпадает с независимо вычисленной')
    full = result.placed == field.size - 1
    if force and not full:
        raise ValueError('С -f ответ должен собирать всё поле')
    return {'F': int(result.target), 'cost': int(result.cost), 'placed': int(result.placed),
            'tiles': int(field.size - 1), 'full': full, 'moves': int(result.moves_count.sum())}


def events_at(folder):
    result = []
    for path in sorted(folder.glob('*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # процесс мог быть остановлен посередине записи последней строки
    return result


def stop_process(process):
    import psutil
    if os.name == 'posix':
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        process.kill()
    process.wait()


def gpu_memory(pids):
    info = command_info(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                         '--format=csv,noheader,nounits'])
    if info['returncode'] != 0:
        return None
    samples = []
    for line in info['stdout'].splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
            try:
                samples.append(float(parts[1]))
            except ValueError:  # WDDM может возвращать N/A
                return None
    return sum(samples) if samples else None


def run_one(repo, source, destination, config, args, cache):
    import psutil
    destination.mkdir()
    trace = destination / 'events'
    trace.mkdir()
    answer = destination / 'answer.txt'
    arguments = [str(source), str(answer), ud.TIME_LIM_ARG[0], str(args.seconds),
                 ud.PROC_NUM_ARG[0], str(args.processes)]
    if config['backend'] == 'cpu':
        arguments.append(ud.CPU_SOLVE_ARG[0])
    if config['mode'] == 'force':
        arguments.append(ud.FORCE_SOLVE_ARG[0])
    command = [sys.executable, str(ROOT / 'tools/measure_run.py'), str(repo), str(trace),
               '1' if config['phase'] == 'profile' else '0', *arguments]
    env = dict(os.environ, PYTHONIOENCODING='utf-8', NUMBA_CACHE_DIR=str(cache / 'numba'),
               CUPY_CACHE_DIR=str(cache / 'cupy'))
    cache.mkdir(parents=True, exist_ok=True)
    row = dict(config, budget_seconds=args.seconds, command=command, answer=str(answer),
               peak_tree_rss_mib=0.0, peak_gpu_mib=None, timed_out=False, answer_valid=False,
               eligible=False, status='error')
    start = time.perf_counter()
    with (destination / 'stdout.log').open('w', encoding='utf-8') as out, \
         (destination / 'stderr.log').open('w', encoding='utf-8') as err:
        process = subprocess.Popen(command, cwd=repo, env=env, stdout=out, stderr=err,
                                   start_new_session=os.name == 'posix')
        row['launcher_pid'] = process.pid
        next_gpu = start
        while process.poll() is None:
            now = time.perf_counter()
            if now - start > args.seconds + args.grace:
                row['timed_out'] = True
                stop_process(process)
                break
            try:
                root = psutil.Process(process.pid)
                tree = [root, *root.children(recursive=True)]
                rss, pids = 0, set()
                for member in tree:
                    try:
                        rss += member.memory_info().rss
                        pids.add(member.pid)
                    except psutil.NoSuchProcess:
                        pass
                row['peak_tree_rss_mib'] = max(row['peak_tree_rss_mib'], rss / 2**20)
                if config['backend'] == 'gpu' and now >= next_gpu:
                    used = gpu_memory(pids)
                    if used is not None:
                        row['peak_gpu_mib'] = max(row['peak_gpu_mib'] or 0.0, used)
                    next_gpu = now + 1.0
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.05)
        row['returncode'] = process.wait()
    row['wall_seconds'] = time.perf_counter() - start
    events = events_at(trace)
    ready = [e for e in events if e['kind'] == 'ready']
    root_pid = min(ready, key=lambda e: e['time'])['pid'] if ready else None
    row['worker_pid'] = root_pid
    row['tree_memory_visible'] = root_pid == row['launcher_pid'] and all(e.get('process_memory_visible') for e in ready)
    if not row['tree_memory_visible'] or row['peak_tree_rss_mib'] <= 0:
        row['peak_tree_rss_mib'] = None
        row['peak_gpu_mib'] = None
    self_peaks = {e['pid']: e['peak_rss_mib'] for e in events if e['kind'] == 'memory_self'}
    row['root_peak_rss_mib'] = self_peaks.get(root_pid)
    row['missing_memory_pids'] = sorted({e['pid'] for e in ready} - self_peaks.keys())
    row['actual_gpu_used'] = any(e['kind'] == 'gpu_used' and not e['simulation'] for e in events)
    row['gpu_devices'] = sorted({e['device'] for e in events if e['kind'] == 'gpu_used' and e.get('device')})
    row['gpu_errors'] = [e['error'] for e in events if e['kind'] == 'gpu_error']
    try:
        row.update(validate_answer(source, answer, config['mode'] == 'force'))
        row['answer_valid'] = True
    except Exception as exc:
        row['validation_error'] = f'{type(exc).__name__}: {exc}'
    if row['timed_out']:
        row['status'] = 'watchdog'
    elif row['returncode'] == 0 and row['answer_valid']:
        row['status'] = 'ok'
        if row['gpu_errors']:
            row['status'] = 'gpu_error'
        elif config['backend'] == 'gpu':
            if not row['actual_gpu_used']:
                row['status'] = 'gpu_not_used'
            elif not row['gpu_devices']:
                row['status'] = 'gpu_device_unknown'
            elif not all(args.expect_gpu.lower() in name.lower() for name in row['gpu_devices']):
                row['status'] = 'gpu_device_mismatch'
        row['eligible'] = row['status'] == 'ok' and config['phase'] == 'measured'
    (destination / 'result.json').write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf-8')
    return row


def write_results(folder, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (folder / 'results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['| Поле | Режим | Устройство | Пригодных повторов | Полных | F, медиана | Стоимость, медиана | Время, с | RSS дерева, МиБ | Пик RSS основного процесса, МиБ |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    groups = sorted({(row['case'], row['mode'], row['backend']) for row in rows})
    for case, mode, backend in groups:
        group = [r for r in rows if (r['case'], r['mode'], r['backend']) == (case, mode, backend) and r['eligible']]
        if group:
            med = lambda key: statistics.median(r[key] for r in group)
            rss_values = [r['peak_tree_rss_mib'] for r in group if r['peak_tree_rss_mib'] is not None]
            root_rss = [r['root_peak_rss_mib'] for r in group if r.get('root_peak_rss_mib') is not None]
            values = (len(group), sum(r['full'] for r in group), f'{med("F"):g}', f'{med("cost"):g}',
                      f'{med("wall_seconds"):.3f}', f'{statistics.median(rss_values):.1f}' if rss_values else '—',
                      f'{statistics.median(root_rss):.1f}' if root_rss else '—')
        else:
            values = (0, '—', '—', '—', '—', '—', '—')
        lines.append('| ' + ' | '.join(map(str, (case, mode, backend, *values))) + ' |')
    (folder / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', type=Path, nargs='+', help='Входные файлы или папки с *.txt')
    p.add_argument('--repo', type=Path, default=ROOT, help='Проверяемая копия репозитория')
    p.add_argument('--output', type=Path, default=ROOT / 'measurements')
    p.add_argument('--backends', default='cpu,gpu')
    p.add_argument('--modes', default='free,force')
    p.add_argument('--expect-gpu', default='RTX 5070 Ti')
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--grace', type=float, default=120, help='Запас watchdog на мягкий лимит и компиляцию')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument(ud.PROC_NUM_ARG[-1], dest='processes', type=int, default=1)
    p.add_argument('--seed', type=int, default=17, help='Семя порядка запусков')
    p.add_argument('--profile', action='store_true', help='Отдельный повтор с подробными синхронными замерами')
    return p


def main():
    args = parser().parse_args()
    if (not math.isfinite(args.seconds) or args.seconds <= 0 or not math.isfinite(args.grace) or args.grace < 0
            or args.repeats < 1 or args.warmups < 0 or args.processes < 1):
        raise ValueError('Нужны положительные --seconds, --repeats, --processes; --grace и --warmups неотрицательны')
    backends, modes = args.backends.split(','), args.modes.split(',')
    if not set(backends) <= {'cpu', 'gpu'} or not set(modes) <= {'free', 'force'}:
        raise ValueError('--backends: cpu,gpu; --modes: free,force')
    repo = args.repo.resolve()
    info = environment(repo)
    if 'gpu' in backends:
        require_gpu(info, args.expect_gpu)
    if not (repo / ud.MAIN_SCRIPT).is_file():
        raise ValueError(f'В --repo отсутствует {ud.MAIN_SCRIPT}')
    sources = sorted({p.resolve() for item in args.inputs
                      for p in (item.glob('*.txt') if item.is_dir() else [item])
                      if not p.name.lower().endswith(('_solved.txt', '.part.txt'))})
    if not sources:
        raise ValueError('Не найдены входные поля')
    folder = args.output.resolve() / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    (folder / 'inputs').mkdir(parents=True)
    (folder / 'runs').mkdir()
    (folder / 'environment.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    cases = []
    for index, source in enumerate(sources):
        field, costs, order = solver_main.process_input_data(source)
        ch.validate_field(field)
        if len(order):
            raise ValueError(f'В {source} уже есть ORDER: main.py запустил бы проверку вместо поиска')
        if 'force' in modes and not ch.is_solvable(field):
            raise ValueError(f'{source}: для серии с -f нужно решаемое поле')
        copied = folder / 'inputs' / f'{index:03d}_{source.name}'
        raw = source.read_bytes()
        copied.write_bytes(raw)
        cases.append({'case': source.name, 'path': str(copied), 'sha256': hashlib.sha256(raw).hexdigest(),
                      'shape': list(field.shape), 'costs': [int(c) for c in costs]})
    plan = []
    phases = [('first', 0)] + [('warmup', i) for i in range(args.warmups)] + [('measured', i) for i in range(args.repeats)]
    if args.profile:
        phases += [('profile', 0)]
    rng = random.Random(args.seed)
    for phase, repeat in phases:
        jobs = [dict(case=case['case'], input_sha256=case['sha256'], input=case['path'],
                     backend=backend, mode=mode, phase=phase, repeat=repeat)
                for case in cases for mode in modes for backend in backends]
        rng.shuffle(jobs)
        plan.extend(jobs)
    (folder / 'plan.json').write_text(json.dumps({'args': vars(args), 'cases': cases, 'runs': plan},
                                              ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'Серия: {folder}', flush=True)
    rows = []
    for index, config in enumerate(plan):
        cache_key = f'{config["input_sha256"][:12]}_{config["backend"]}_{config["mode"]}'
        row = run_one(repo, Path(config['input']), folder / 'runs' / f'{index:04d}', config, args,
                      folder / 'cache' / cache_key)
        rows.append(row)
        write_results(folder, rows)
        print(f'{index+1}/{len(plan)} {row["case"]} {row["mode"]} {row["backend"]} '
              f'{row["phase"]}: {row["status"]}, F={row.get("F")}, {row["wall_seconds"]:.2f} с', flush=True)
    return 0 if all(row['status'] == 'ok' for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
