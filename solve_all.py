"""Решение всех тестов папки за общий предел времени: python solve_all.py ПАПКА [-T СЕКУНДЫ] [-mp N] [--cpu]

Каждый тест решается отдельным запуском main.py с ключом -t (свой предел времени), ответ - в файле
<тест>_SOLVED.txt рядом с тестом, как у main.py. Время делится в два круга:
1. Все тесты по очереди, от малых полей к большим, с коротким пределом (QUICK_SECONDS, а если тестов много -
   меньше): у каждого теста быстро появляется ответ. Малые поля на этом и кончаются.
2. Тесты, где main.py сообщил, что упёрся в предел, решаются ещё раз: оставшееся время делится между ними
   по числу клеток, от больших полей к малым. Время, которое запуск не потратил, достаётся следующим. В ответе
   остаётся лучшая F из двух кругов.
Перед первым кругом - пробный запуск на малом случайном поле: компиляция numba. Тесты решаются по очереди, а не одновременно: каждому достаются все ядра и видеокарта. Файлы с ORDER (режим
проверки) и файлы с ошибками тоже проходят через main.py, их вывод - в журнале. Журнал всех запусков -
solve_all.log в папке тестов, итог - таблица в конце"""
import os
import math
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import defines as ud

TOTAL_SECONDS = 50 * 60     # общий предел по умолчанию: час на все тесты, с запасом на отправку ответов
QUICK_SECONDS = 60          # предел запуска первого круга
QUICK_SHARE = 0.3           # первый круг берёт не больше этой доли общего предела
MIN_SECONDS = 20            # меньше этого второй круг не запускается: не успеет ничего, кроме того, что уже есть
# запуск занимает больше своего предела: импорт numba и CUDA, проверка и запись ответа. Столько секунд
# отводится на это сверх предела (уточняется по замерам первого круга)
OVERHEAD_SECONDS = 15
# запуск, который идёт дольше своего срока в GRACE раз + GRACE_SECONDS, останавливается (без ответа; в первом круге
# такой тест идёт ещё раз во втором). Общее решение (сборка, жадная установка) - нижняя граница времени ответа:
# 100 x 100 отвечает за 25-27 с и при -t 5
# Но сборка по линиям не обрывается пределом (оборванная почти ничего не даёт), и где дешёвая полная сборка окупается,
# у ответа есть нижняя граница времени при любом -t: 100 x 100 с ценами 1 1 0 0 - 309 с на 4 ядрах облака (F 216 618),
# на ПК около 80-100 с. Поэтому запуск останавливается не раньше GRACE_FLOOR секунд на 100 x 100 клеток (по числу
# клеток), если на это хватает общего предела
GRACE = 1.2
GRACE_SECONDS = 60
GRACE_FLOOR = 300
KILLED_MARK = '(остановлен: идёт намного дольше своего предела)'
INTERRUPTED_MARK = 'Предел времени: часть способов'     # main.py пишет это, если упёрся в предел
F_LINE = re.compile(r'Значение целевой функции:\s*(-?\d+)')
HERE = os.path.dirname(os.path.abspath(__file__))
# перед первым кругом - пробный запуск на случайном поле WARMUP_SIDE x WARMUP_SIDE без предела времени: numba
# компилирует машинный код при первом запуске в новой папке (или после правки файлов), и иначе компиляция ушла бы
# в предел первых тестов: она идёт внутри общего решения, запас на доделку растёт с его временем, и способы
# не начинаются (30 x 30 при -t 60 на свежей копии: F 56 125 вместо 59 431). 15 x 15 - единственный размер, где идут
# и лучевые поиски по всему полю (до BEAM_MAX_CELLS), и поиски по очереди (от ROUNDS_MIN_CELLS), и луч шире 16 384
# (оба вида таблиц), а без предела начинаются все способы. На ПК - около минуты. Пробного запуска нет, если машинный
# код уже есть (файлы *.nbi в __pycache__ новее fastbeam.py и fastpolish.py) или общий предел меньше WARMUP_MIN_TOTAL
WARMUP_SIDE = 15
WARMUP_TIMEOUT = 600
WARMUP_MIN_TOTAL = 600


def tests_in(folder):
    """Файлы тестов папки: *.txt, кроме ответов и журнала"""
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith('.txt')
                   and not n.endswith(ud.DEFAULT_OUT_FNAME_SUFFIX) and not n.endswith('.part.txt'))
    return [os.path.join(folder, n) for n in names]


def cells_of(path):
    """Число клеток поля по строке SIZE (0, если не прочитать: такой тест - первым, main.py сообщит ошибку)"""
    try:
        with open(path, 'rt', encoding='utf-8-sig', errors='replace') as f:
            for line in f:
                words = line.upper().partition(ud.COMMENT)[0].split()
                if len(words) >= 3 and words[0] == ud.SIZE_LINE_KW:
                    return int(words[1]) * int(words[2])
    except (OSError, ValueError):
        pass
    return 0


def answer_f(path, test=None, force=False):
    """Оценка ответа. При test проверяем поле, цены и каждый ход, а не доверяем заголовку."""
    try:
        if test is not None:
            import numpy as np
            import checker as ch
            from main import process_input_data
            field, costs, _ = process_input_data(test)
            saved_field, saved_costs, order = process_input_data(path)
            if not np.array_equal(field, saved_field) or not np.array_equal(costs, saved_costs):
                return None
            result = ch.check_order(field, costs, order)
            if force and result.placed != field.size - 1:
                return None
            return result.target
        with open(path, 'rt', encoding='utf-8') as f:
            m = F_LINE.search(f.readline())
        return int(m.group(1)) if m else None
    except (OSError, ValueError, IndexError, TypeError):
        return None


def _kill(proc):
    """Остановка main.py вместе с его процессами (способы решения идут в дочерних процессах)"""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    proc.wait()


def run(test, out, seconds, extra, log, left=None, timeout=None):
    """Один запуск: (время, исчерпан ли срок, вывод, код завершения).
    left ограничивает весь дочерний процесс, включая запас на завершение."""
    if left is not None and left <= 0:
        return 0.0, True, KILLED_MARK + '\n', 2
    cmd = [sys.executable, os.path.join(HERE, 'main.py'), test, out, '-t', f'{seconds:g}'] + extra
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else dict(start_new_session=True)
    log.write(f'\n===== {os.path.basename(test)}: предел {seconds:.0f} с\n')
    log.flush()
    start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=HERE, **kw)
    try:
        grace = GRACE * seconds + GRACE_SECONDS
        floor = GRACE_FLOOR * cells_of(test) / 10000
        allowed = timeout if timeout is not None else max(grace, floor)
        if left is not None:
            allowed = min(allowed, max(0.001, left - (time.monotonic() - start)))
        text, _ = proc.communicate(timeout=allowed)
    except subprocess.TimeoutExpired:
        _kill(proc)
        text, _ = proc.communicate()
        text = (text or b'') + ('\n' + KILLED_MARK + '\n').encode('utf-8')
    spent = time.monotonic() - start
    text = text.decode('utf-8', errors='replace')
    log.write(text)
    log.flush()
    return spent, INTERRUPTED_MARK in text or KILLED_MARK in text or proc.returncode == 2, text, proc.returncode


def compiled():
    """Машинный код numba уже есть: в __pycache__ файлы *.nbi fastbeam и fastpolish новее самих модулей"""
    cache = os.path.join(HERE, '__pycache__')
    for module in ('fastbeam', 'fastpolish'):
        try:
            source = os.path.getmtime(os.path.join(HERE, module + '.py'))
            if not any(n.startswith(module + '.') and n.endswith('.nbi')
                       and os.path.getmtime(os.path.join(cache, n)) >= source for n in os.listdir(cache)):
                return False
        except OSError:
            return False
    return True


def warm_up(extra, log, left=None):
    """Пробный запуск main.py этой папки без предела времени на случайном поле (компиляция numba в её __pycache__),
    секунд по часам"""
    cells = [str(t) for t in range(1, WARMUP_SIDE ** 2)] + [ud.EMPTY_CELL_KW[-1]]
    random.Random(WARMUP_SIDE).shuffle(cells)
    rows = [' '.join(cells[r * WARMUP_SIDE:(r + 1) * WARMUP_SIDE]) for r in range(WARMUP_SIDE)]
    with tempfile.TemporaryDirectory() as folder:
        test = os.path.join(folder, 'warmup.txt')
        with open(test, 'wt', encoding='utf-8') as f:
            f.write(f'{ud.DATA_BLOCK_KW}\n{ud.SIZE_LINE_KW} {WARMUP_SIDE} {WARMUP_SIDE}\n' + '\n'.join(rows)
                    + f'\n{ud.BLOCK_END}\n')
        # Прогрев не проверяет --force: случайное поле может быть нерешаемым.
        warm_extra = [a for a in extra if a not in ('-f', '--force')]
        spent, _, _, _ = run(test, test + ud.DEFAULT_OUT_FNAME_SUFFIX, 0, warm_extra, log,
                             left=left, timeout=WARMUP_TIMEOUT)
    return spent


def status(f, text):
    """Итог запуска для вывода: F ответа, а без ответа - что сообщил main.py"""
    if f is not None:
        return f'F {f}'
    if 'ORDER корректен' in text:
        return 'ORDER проверен, корректен'
    errors = [line for line in text.splitlines() if 'ОШИБКА' in line]
    return 'нет ответа' + (': ' + errors[0].split(']', 1)[-1].strip() if errors else '')


def main(args):
    if any(a in ('-h', '--help') for a in args):
        print(__doc__)
        print('\nДополнительно: -f/--force, --gpu-rounds limited|full|spread, --gpu-budget fixed|adaptive.')
        return
    total, extra, folder = TOTAL_SECONDS, [], None
    k = 0
    while k < len(args):
        a = args[k]
        if a in ('-T', '--total') and k + 1 < len(args):
            total, k = float(args[k+1]), k + 2
        elif a in ud.PROC_NUM_ARG and k + 1 < len(args):
            extra += [a, args[k+1]]
            k += 2
        elif a in ud.CPU_SOLVE_ARG or a in ('-f', '--force'):
            extra.append(a)
            k += 1
        elif a in ('--gpu-rounds', '--gpu-budget') and k + 1 < len(args):
            choices = ('limited', 'full', 'spread') if a == '--gpu-rounds' else ('fixed', 'adaptive')
            if args[k + 1] not in choices:
                sys.exit(f'Для {a} допустимы: {", ".join(choices)}')
            extra += [a, args[k + 1]]
            k += 2
        elif folder is None and not a.startswith('-'):
            folder, k = a, k + 1
        else:
            sys.exit(f'Неизвестный аргумент: {a}\n{__doc__}')
    if folder is None or not os.path.isdir(folder):
        sys.exit(__doc__)
    if not math.isfinite(total) or total <= 0:
        sys.exit('Общий предел -T должен быть конечным положительным числом секунд')
    folder = os.path.abspath(folder)
    force = '-f' in extra or '--force' in extra
    start = time.monotonic()

    def left():
        return total - (time.monotonic() - start)

    tests = sorted(tests_in(folder), key=cells_of)
    if not tests:
        sys.exit(f'В папке {folder} нет тестов (*.txt)')
    print(f'Тестов: {len(tests)}, общий предел: {total:.0f} с')
    # Существующие ответы сохраняются, только если подходят исходному полю и текущему режиму.
    best = {}
    for test in tests:
        value = answer_f(test + ud.DEFAULT_OUT_FNAME_SUFFIX, test, force)
        if value is not None:
            best[test] = value
    first = {}      # тест -> F первого круга
    again = []      # тесты, где первый круг упёрся в предел
    overhead = OVERHEAD_SECONDS

    def attempt(test, seconds, log):
        """Новый запуск никогда не пишет поверх лучшего ответа до независимой проверки."""
        out = test + ud.DEFAULT_OUT_FNAME_SUFFIX
        with tempfile.TemporaryDirectory(prefix='.solver-', dir=folder) as temp:
            candidate = os.path.join(temp, 'answer.txt')
            spent, cut, text, code = run(test, candidate, seconds, extra, log, left())
            value = answer_f(candidate, test, force) if code == 0 else None
            if value is not None and (test not in best or value > best[test]):
                os.replace(candidate, out)
                best[test] = value
        return spent, cut, text, value

    with open(os.path.join(folder, 'solve_all.log'), 'at', encoding='utf-8') as log:
        if total >= WARMUP_MIN_TOTAL and not compiled():
            print(f'[{time.monotonic() - start:6.0f} с] пробный запуск (компиляция numba) за {warm_up(extra, log, left()):.0f} с')
        # первый круг: от малых полей к большим, у каждого - доля ещё не потраченного первым кругом времени
        quick_budget = QUICK_SHARE * total
        for i, test in enumerate(tests):
            if left() <= 0:
                print('Общий предел времени исчерпан; новые тесты не запускаются')
                break
            share = min(QUICK_SECONDS, (quick_budget - (time.monotonic() - start)) / (len(tests) - i) - overhead)
            seconds = min(left(), max(5.0, share))
            spent, cut, text, f = attempt(test, seconds, log)
            overhead = max(overhead, spent - seconds) if cut and KILLED_MARK not in text else overhead
            first[test] = f
            if cut:
                again.append(test)
            print(f'[{time.monotonic() - start:6.0f} с] круг 1: {os.path.basename(test)} - '
                  f'{status(f, text)}{", упёрся в предел" if cut else ""} за {spent:.0f} с')
        # второй круг: от больших полей к малым, время - по числу клеток среди ещё не решённых
        again.sort(key=cells_of, reverse=True)
        for i, test in enumerate(again):
            if left() <= 0:
                break
            weights = [max(1, cells_of(t)) for t in again[i:]]
            seconds = left() * weights[0] / sum(weights) - overhead
            if seconds < MIN_SECONDS:
                print(f'[{time.monotonic() - start:6.0f} с] круг 2: {os.path.basename(test)} - не хватило времени')
                continue
            spent, cut, text, f = attempt(test, seconds, log)
            print(f'[{time.monotonic() - start:6.0f} с] круг 2: {os.path.basename(test)} - '
                  f'{status(f, text)} (предел {seconds:.0f} с, за {spent:.0f} с), в ответе F {best.get(test)}')
    print(f'\nИтог за {time.monotonic() - start:.0f} с (ответы - <тест>{ud.DEFAULT_OUT_FNAME_SUFFIX}):')
    for test in sorted(tests, key=cells_of):
        c = cells_of(test)
        size = f'{c} клеток' if c else 'поле не прочитано'
        print(f'  {os.path.basename(test):24s} {size:>14s}  F круг 1: {first.get(test)!s:>8s}  в ответе: {best.get(test)!s:>8s}')
    print(f'  Сумма F: {sum(best.values())}')


if __name__ == '__main__':
    main(sys.argv[1:])
