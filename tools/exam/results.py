"""Учёт попыток и независимая проверка лучшего ответа на каждое задание."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from defines import DEFAULT_OUT_FNAME_SUFFIX
from main import process_input_data
from solver import _full_cost_proven
from tools.measure import validate_answer
from .common import write_json


def attempt_path(state, board, machine, limit):
    """Возвращает отдельный путь ответа для поля с данными ценами, ПК и лимита."""
    host_key = hashlib.sha256(machine.encode('utf-8')).hexdigest()[:16]
    return state / 'attempts' / board['id'][:24] / host_key / (str(limit) + DEFAULT_OUT_FNAME_SUFFIX)


def fingerprint(path):
    """Вычисляет SHA-256 содержимого файла, в том числе при внешней замене ответа."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def collect(source, board, machines, state, external, failures, deadline=float('inf')):
    """Возвращает лучший проверенный ответ, историю попыток и ошибки по одному исходному полю."""
    name = source.name + DEFAULT_OUT_FNAME_SUFFIX
    best = state / 'best' / name
    best.parent.mkdir(exist_ok=True)
    ledger = state / 'history' / (board['id'] + '.json')
    cache = json.loads(ledger.read_text(encoding='utf-8')) if ledger.is_file() else {'checked': {}, 'failed': {}}
    failed = cache['failed']
    attempts = cache.setdefault('attempts', {})
    for host, limit in failures:
        failed.setdefault(host, [])
        if limit not in failed[host]:
            failed[host].append(limit)
    blocked = {(host, limit) for host, limits in failed.items() for limit in limits}
    history = {(host, int(t)): cache['checked'][digest]['F']
               for host, tried in attempts.items() for t, digest in tried.items()}
    history.update(dict.fromkeys(blocked))
    candidates = [(best, None), (source.with_name(name), None), *((folder / name, None) for folder in external)]
    for root in (state, *external):
        for host in machines:
            folder = attempt_path(root, board, host, 1).parent
            for path in sorted(folder.glob('*' + DEFAULT_OUT_FNAME_SUFFIX)):
                value = path.name.removesuffix(DEFAULT_OUT_FNAME_SUFFIX)
                if value.isascii() and value.isdigit() and (host, int(value)) not in blocked:
                    candidates.append((path, (host, int(value))))
    incumbent = None
    warnings = []
    for path, attempt in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        staged = None
        try:
            digest = fingerprint(path)
            result = cache['checked'].get(digest)
            if time.monotonic() >= deadline and (result is None or path != best):
                continue
            if result is None or (path != best and (incumbent is None or result['F'] > incumbent['F'])):
                # Проверяем именно те байты, которые затем атомарно станут лучшим ORDER.
                with tempfile.NamedTemporaryFile(dir=best.parent, delete=False) as tmp:
                    staged = Path(tmp.name)
                shutil.copyfile(path, staged)
                digest = fingerprint(staged)
                result = cache['checked'].get(digest)
                if result is None:
                    result = validate_answer(source, staged, force=True)
                    field, costs, _ = process_input_data(source)
                    result['optimal'] = _full_cost_proven(field, costs, result['cost'])
                    if time.monotonic() > deadline:
                        warnings.append(f'{path}: проверка закончилась после срока')
                        continue
                    cache['checked'][digest] = result
            if attempt and (history.get(attempt) is None or result['F'] > history[attempt]):
                history[attempt] = result['F']
                host, limit = attempt
                attempts.setdefault(host, {})[str(limit)] = digest
            if incumbent is None or result['F'] > incumbent['F']:
                if path != best:
                    os.replace(staged, best)
                incumbent = result
        except (ValueError, OSError, IndexError) as exc:
            warnings.append(f'{path}: {exc}')
        finally:
            if staged:
                staged.unlink(missing_ok=True)
    write_json(ledger, cache)
    return incumbent, history, warnings
