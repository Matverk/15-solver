"""Измерение фактического времени до проверенного ORDER."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from main import pop_opencl
from tools.solve_all import _kill
from solver import MAX_WORKERS, worker_count
from tools.measure import command_info, validate_answer
from .common import CASES, ROOT, SHORT, SOLVER_FILES, VERSION, describe, exclusive, machine_id, solver_args, solver_digest, write_json


STAGES = (
    ('warmup', 300, [('dense12', 30), ('cross72', 90)]),
    ('short', 480, list(SHORT.items())),
    ('medium', 300, [('dense48', 240)]),
    ('long', 1200, [('dense48', 1140)]),
    ('long', 1200, [('dense100', 1140)]),
    # Длинные опоры других видов полей: без них длинный прогноз (и plan --direct) был только у полей,
    # похожих на плотные случайные dense48 и dense100
    ('long', 1200, [('cross72', 1140)]),
    ('long', 1200, [('walk84', 1140)]),
    ('long', 1200, [('patch32', 1140)]),
)
# Общий срок калибровки - сумма окон этапов; ещё две минуты - на завершение и запись профиля
CALIBRATION_SECONDS = sum(budget for _, budget, _ in STAGES)


def processor_name():
    """Возвращает модель процессора, доступную в локальной операционной системе."""
    if os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def watched(command, deadline, log):
    """Выполняет команду до абсолютного срока. Возвращает код, пик суммы RSS и факт отсечки."""
    import psutil
    peak = 0
    if time.monotonic() >= deadline:
        return None, peak, True
    with log.open('wb') as stream:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'},
                                start_new_session=os.name == 'posix')
        try:
            while proc.poll() is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, peak, True
                try:
                    root = psutil.Process(proc.pid)
                    processes = [root, *root.children(recursive=True)]
                except psutil.NoSuchProcess:
                    processes = []
                rss = 0
                for child in processes:
                    try:
                        rss += child.memory_info().rss
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        pass
                peak = max(peak, rss)
                try:
                    proc.wait(timeout=min(left, 0.5))
                except subprocess.TimeoutExpired:
                    pass
            return proc.returncode, peak, time.monotonic() > deadline
        finally:
            if proc.poll() is None:
                _kill(proc)


def measure(source, folder, stem, settings, limit, deadline):
    """Измеряет один полный запуск до проверки, сохраняя ORDER, журнал и причину остановки."""
    start = time.monotonic()
    answer, log, check = (folder / (stem + ext) for ext in ('.txt', '.log', '.check'))
    cmd = [sys.executable, '-u', *solver_args(settings, source, answer, limit)]
    code, peak, cut = watched(cmd, deadline, log)
    finished = time.monotonic()
    message = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''
    row = {'limit': limit, 'window_s': max(0, deadline - start), 'peak_rss_bytes': peak,
           'solver_wall_s': finished - start, 'gpu_used': 'Видеокарта используется для решения этого поля' in message,
           'log': log.name, 'answer': answer.name}
    if cut:
        row.update(status='timeout', reason='Окно истекло до получения проверенного ORDER')
    elif code != 0 or not answer.is_file():
        row.update(status='error', reason=f'Решатель завершился с кодом {code}, полный ответ не получен')
    else:
        # Независимая проверка длинного ORDER тоже расходует общее время и должна быть прерываемой.
        verify = [sys.executable, '-m', 'tools.exam.calibration', str(source), str(answer)]
        status, _, late = watched(verify, deadline, check)
        if late:
            row.update(status='timeout', reason='Окно истекло во время проверки ORDER')
        elif status != 0:
            row.update(status='invalid', reason='Ошибка проверки ORDER, подробности в ' + check.name)
        else:
            reason = 'Мягкий предел решателя' if 'Предел времени: часть способов' in message else 'Штатное завершение'
            row.update(status='ok', reason=reason, **json.loads(check.read_text(encoding='utf-8')))
    row['wall_s'] = time.monotonic() - start
    if row['status'] == 'ok':
        row['verified_s'] = row['wall_s']
    return row


def calibrate(args, start=None):
    """Создаёт профиль из аргументов calibrate. Начало команды включает загрузку библиотек в общий час."""
    import psutil
    start = time.monotonic() if start is None else start
    if not args.name.strip():
        raise ValueError('Укажите непустое имя этого ПК')
    if args.opencl is not None:
        pop_opencl(['--opencl', args.opencl])
    workers = args.workers or worker_count()
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f'Число работников должно быть от 1 до {MAX_WORKERS}')
    output = args.output.resolve()
    settings = {'workers': workers, 'backend': 'cpu' if args.cpu else 'opencl' if args.opencl else 'cuda',
                'device': args.opencl}
    with exclusive(Path(tempfile.gettempdir()) / '15-solver-exam.lock'):
        if output.exists():
            raise ValueError(f'Профиль уже существует. Выберите другой путь: {output}')
        import solver
        backend = solver._opencl_backend(args.opencl) if args.opencl else solver.gpubeam
        available = bool(not args.cpu and backend and not backend.SIM and backend.available())
        if not available and args.opencl:
            raise ValueError(f'Выбранное устройство OpenCL {args.opencl} недоступно')
        if not available and args.cuda:
            raise ValueError('Для выбранной калибровки нужна доступная физическая видеокарта CUDA')
        if not available:
            settings['backend'] = 'cpu'
        device = memory = None
        if available:
            device = backend.device_name() if args.opencl else backend.cuda.get_current_device().name
            if isinstance(device, bytes):
                device = device.decode(errors='replace')
            memory = (backend._device(args.opencl).global_mem_size if args.opencl else
                      int(backend.cuda.current_context().get_memory_info()[1]))
        output.parent.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=output.stem + '-runs-', dir=output.parent))
        profile = {'version': VERSION, 'name': args.name, 'host': platform.node(), 'machine_id': machine_id(),
                   'started_utc': datetime.now(timezone.utc).isoformat(), 'solver': solver_digest(),
                   'commit': command_info(['git', 'rev-parse', 'HEAD'], ROOT)['stdout'],
                   'solver_commit': command_info(['git', 'log', '-1', '--format=%H', '--', *SOLVER_FILES], ROOT)['stdout'],
                   'settings': settings, 'hardware': {'cpu': processor_name(), 'physical_cores': psutil.cpu_count(False),
                   'logical_cores': psutil.cpu_count(), 'ram_bytes': psutil.virtual_memory().total,
                   'gpu': device, 'gpu_memory_bytes': memory, 'python': platform.python_version(),
                   'numba': solver.fastbeam is not None},
                   'cases': {key: describe(path) for key, path in CASES.items()},
                   'artifacts': folder.name, 'runs': [], 'complete': False}
        write_json(output, profile)
        for stage, budget, tasks in STAGES:
            deadline = min(start + CALIBRATION_SECONDS, time.monotonic() + budget)
            for index, (key, limit) in enumerate(tasks):
                left = deadline - time.monotonic()
                pending = sum(seconds for _, seconds in tasks[index:])
                window = (limit + (left - pending) / (len(tasks) - index) if left >= pending
                          else max(0, left * limit / pending))
                stem = f'{stage}-{key}-{limit}'
                print(f'{stage} {key}, -t {limit}, окно {window:.0f} с', flush=True)
                config = {**settings, 'backend': 'cpu'} if stage == 'warmup' and index == 0 else settings
                row = measure(CASES[key], folder, stem, config, limit, min(deadline, time.monotonic() + window))
                row.update(case=key, stage=stage)
                profile['runs'].append(row)
                profile['elapsed_s'] = time.monotonic() - start
                write_json(output, profile)
                print(f"  {row['status']}, {row['wall_s']:.1f} с, F={row.get('F', '—')}", flush=True)
        profile['complete'] = True
        profile['gpu_used'] = any(row['gpu_used'] for row in profile['runs'] if row['stage'] != 'warmup')
        profile['elapsed_s'] = time.monotonic() - start
        write_json(output, profile)
        print(f'Профиль записан в {output}', flush=True)


if __name__ == '__main__':
    source, answer = map(Path, sys.argv[1:])
    print(json.dumps(validate_answer(source, answer, force=True)))
