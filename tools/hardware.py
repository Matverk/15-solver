"""Обнаружение устройств и короткая аппаратная проба луча для окна прогонов."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from unittest.mock import patch

import numpy as np

import checker
import defines
import main as solver_main
import solver
from tools import gpucheck
from tools.run_io import input_hash, write_json


SAMPLE_LEVELS = 48
FILL_LEVELS = 16
SAMPLE_REPEATS = 3
EXAMPLES = [defines.ROOT / 'benchmarks/opencl60/inputs' / name
            for name in ('square10.txt', 'dense48.txt', 'dense100.txt')]


def inventory():
    """Перечисляет только режимы, которые доступны штатному решателю в этом окружении."""
    devices = [dict(id='cpu', name='CPU · ' + ('Numba' if solver.fastbeam is not None else 'NumPy'))]
    warnings = []
    backend = solver.gpubeam
    try:
        if backend is not None and not backend.SIM and backend.available():
            runtime = backend.xp.cuda.runtime
            mask = os.environ.get('CUDA_VISIBLE_DEVICES')
            for i in range(runtime.getDeviceCount()):
                name = runtime.getDeviceProperties(i)['name']
                if isinstance(name, bytes):
                    name = name.decode(errors='replace')
                token = mask.split(',')[i].strip() if mask else str(i)
                devices.append(dict(id=f'cuda:{i}', name=f'CUDA {i} · {name}', mask=token,
                                    driver=runtime.driverGetVersion(), maxline=backend.MAXLINE))
    except Exception as exc:
        warnings.append(f'CUDA: {exc}')
    try:
        import openclbeam
        for selector, vendor, name in openclbeam.devices():
            device = openclbeam._device(selector)
            model = name.strip()
            if vendor.startswith('Advanced Micro Devices') and 'AMD' not in model.upper():
                model = f'AMD {model}'
            devices.append(dict(id=f'opencl:{selector}', name=f'OpenCL {selector} · {model}',
                                driver=device.driver_version, vendor=vendor, maxline=openclbeam.MAXLINE))
    except ImportError:
        warnings.append('Для OpenCL установите зависимости из requirements-opencl.txt.')
    except Exception as exc:
        warnings.append(f'OpenCL: {exc}')
    identity = [platform.node(), platform.machine(), platform.processor(), sys.version, np.__version__,
                getattr(sys.modules.get('numba'), '__version__', ''), defines.solver_digest(),
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), devices]
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(devices=devices, workers=solver.worker_count(), max_workers=solver.MAX_WORKERS,
                signature=signature, warnings=warnings)


def beam_options(field, prices, costs, settings):
    """Берёт вид первого GPU-поиска из штатного плана. Ширину и число уровней ограничивает сама проба."""
    force, seconds = settings['force'], settings['seconds']
    solvable = checker.is_solvable(field)
    if force and not solvable:
        raise ValueError('Полная сборка невозможна')
    if min(field.shape) == 1 or checker.count_placed(field) == field.size - 1:
        return None
    full, edge, spread, first, auto = solver._plan_modes(field, solvable, True, force, seconds > 0)
    parallel = settings['workers'] > 1 and field.size >= solver.PARALLEL_MIN_CELLS
    budget = seconds - min(defines.TIME_LIMIT_MARGIN, seconds / defines.TIME_LIMIT_MARGIN_DIVISOR)
    # В диагностическом процессе строим план для обнаруженного GPU. Снимаем готовые задачи в точке
    # передачи исполнителю. Решатель запустится в другом процессе со своей средой и выбранными ключами.
    with patch.multiple(solver, _force=force, gpu_ready=lambda: True), \
            patch.object(solver, '_run_candidate_plan', return_value=[]) as execute:
        solver._solve_candidates(field, prices, full, True, object() if parallel else None, edge, spread, first, auto,
                                 search_costs=costs, long_budget=budget > solver.ROUNDS_FORCE_MIN_SECONDS)
        plan = execute.call_args.args[2]
    base = dict(states=2**60, max_width=solver.GPU_BEAM_MIN_WIDTH, even=True)
    for _, kind, args in plan:
        if kind == 'rounds' and args[-1] is True:
            far, pull = solver.ROUNDS_VARIANTS[0]
            return dict(base, far=far, pull=pull, spread=args[4])
        if kind == 'reach_gpu':
            reach = max(1, round(args / max(1, float(np.mean(costs)))))
            return dict(base, reach=reach, spread=solver.REACH_SPREAD)
    return None


def timed_trace(device, field, costs, options, force, reference):
    kind, _, selector = device['id'].partition(':')
    if kind == 'cuda':
        index = int(selector)
        solver.gpubeam.cuda.select_device(index)
        solver.gpubeam.xp.cuda.Device(index).use()
    backend = {'cpu': 'Numba' if solver.fastbeam is not None else 'NumPy',
               'cuda': 'CUDA', 'opencl': 'OpenCL'}[kind]

    def sample(levels, stamps=None):
        return gpucheck.trace_backend(backend, selector if kind == 'opencl' else None,
                                      field, costs, options, force, levels, level_times=stamps)

    sample(6)  # Компиляция и первый вызов вне замера.
    durations = []
    for _ in range(SAMPLE_REPEATS):
        stamps = []
        result = sample(FILL_LEVELS + SAMPLE_LEVELS, stamps)
        if reference is None:
            reference = result
        else:
            gpucheck.compare_trace(reference, result, device['name'])
        # Время между готовыми уровнями не включает выделение буферов и начальное заполнение луча.
        skipped = FILL_LEVELS if len(stamps) > FILL_LEVELS else min(1, len(stamps) - 1)
        measured = len(stamps) - skipped
        elapsed = stamps[-1] - stamps[skipped - 1] if skipped else result[2]
        durations.append(1000 * elapsed / measured)
    return reference, dict(ms=median(durations), levels=measured)


def test_field(path, devices, settings):
    """Ошибки драйвера и расхождения с CPU сохраняются в отчёте и исключаются из выбора."""
    row = dict(path=str(path), name=path.name, samples={}, choice=None)
    row['sha256'] = input_hash(path)
    field, prices, order = solver_main.process_input_data(path)
    checker.validate_field(field)
    row['shape'] = list(field.shape)
    directions = len(defines.DIRS_ORDER_KWS)
    costs = np.full(directions, (sum(map(int, prices)) + directions // 2) // directions, dtype=np.int64)
    options = None if len(order) else beam_options(field, prices, costs, settings)
    if not options or len(devices) == 1:
        row.update(choice='cpu', note='Только CPU в плане' if not options else 'Доступен только CPU')
        return row
    if all(max(field.shape) > d['maxline'] for d in devices[1:]):
        row['note'] = 'Размер превышает предел пробы на целом поле'
        return row
    reference = None
    for device in devices:
        key = device['id']
        print(f"{path.name} · {device['name']}", flush=True)
        try:
            if key != 'cpu' and max(field.shape) > device['maxline']:
                raise ValueError('Размер поля превышает предел устройства')
            reference, row['samples'][key] = timed_trace(device, field, costs, options, settings['force'], reference)
        except Exception as exc:
            row['samples'][key] = dict(error=str(exc) or type(exc).__name__)
            if key == 'cpu':
                row['note'] = 'Не получен эталон CPU'
                return row
    valid = [key for key, sample in row['samples'].items() if 'ms' in sample]
    note = 'По времени пробы луча' if len(valid) > 1 else 'Единственная успешная проба'
    row.update(choice=min(valid, key=lambda key: row['samples'][key]['ms']), note=note)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('devices', 'test'))
    parser.add_argument('output', type=Path)
    parser.add_argument('request', type=Path, nargs='?')
    args = parser.parse_args()
    info = inventory()
    if args.action == 'devices':
        write_json(args.output, info)
        return
    if args.request is None:
        parser.error('Для пробы нужен файл с настройками и полями')
    request = json.loads(args.request.read_text(encoding='utf-8'))
    settings = request['settings']
    probe_settings = {**settings, 'workers': settings['workers'] or info['workers']}
    paths = list(map(Path, request['paths'])) or EXAMPLES
    report = dict(signature=info['signature'], devices=info['devices'], settings=settings,
                  workers_at_test=probe_settings['workers'], fields=[],
                  width=solver.GPU_BEAM_MIN_WIDTH, levels=SAMPLE_LEVELS, repeats=SAMPLE_REPEATS)
    for path in paths:
        print(f'Поле {path.name}', flush=True)
        try:
            row = test_field(path, info['devices'], probe_settings)
        except Exception as exc:
            row = dict(path=str(path), name=path.name, samples={}, choice=None, note=str(exc))
        report['fields'].append(row)
        write_json(args.output, report)
        print(f"{path.name} · {row['choice'] or 'нет рекомендации'} · {row['note']}", flush=True)


if __name__ == '__main__':
    main()
