"""Файлы результатов и дочерние процессы запусков. Используется также лёгким окном Tk."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile

import defines as ud


def write_json(path, value):
    """Атомарно сохраняет документ рядом с его временным файлом."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def header_score(path):
    with open(path, encoding='utf-8-sig') as stream:
        match = re.search(rf'{re.escape(ud.ANSWER_F_LABEL)}\s*(-?\d+)', stream.readline())
    return int(match[1]) if match else None


def input_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stop_tree(proc):
    """Останавливает запущенный процесс и его работников. Для POSIX нужен start_new_session=True."""
    if os.name == 'nt':
        if proc.poll() is None:
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()
