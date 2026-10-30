import math
import os
import tempfile
import shutil
import sys
import time
import numpy as np
from colorama import init
import defines as ud    # константы и типы хранить здесь
import checker as ch    # проверка ORDER и подсчёт целевой функции
import solver as sv     # построение ORDER


class ConsoleProgress:
    """Ход решения в консоль, в поток ошибок (stderr), чтобы не мешать выводу результатов.
    Каждый этап решения - строка со временем от начала. В терминале строка этапа обновляется на месте
    не чаще раза в секунду; если вывод не в терминал (файл, консоль среды разработки), о ходе этапа
    выводится новая строка не чаще раза в 10 секунд"""

    def __init__(self, stream=sys.stderr):
        self.stream = stream
        self.inplace = stream.isatty()
        self.period = ud.PROGRESS_TTY_PERIOD if self.inplace else ud.PROGRESS_FILE_PERIOD
        self.start = self.shown = time.monotonic()
        self.stage = ''         # название текущего этапа
        self.pending = None     # последнее ещё не выведенное сообщение о ходе этапа
        self.width = 0          # длина строки, которая обновляется на месте (0 - такой строки нет)

    def __call__(self, text, stage=False):
        """Функция для solver.progress: начало этапа (stage=True) или сообщение о его ходе"""
        if stage:
            self._end_stage()
            self.stage = text
            self._show(text)
        else:
            self.pending = text
            if time.monotonic() - self.shown >= self.period:
                self._show(f'{self.stage}: {text}')

    def done(self):
        """Решение закончено: последнее состояние этапа и общее время"""
        self._end_stage()
        self._show('Решение готово')
        self._end_stage()

    def _end_stage(self):
        if self.pending is not None:
            self._show(f'{self.stage}: {self.pending}')
        if self.width:
            self.stream.write('\n')
            self.width = 0

    def _show(self, text):
        self.shown = time.monotonic()
        self.pending = None
        seconds = int(self.shown - self.start)
        line = f'[{seconds // 60:2d}:{seconds % 60:02d}] {text}'
        if self.inplace:    # длиннее ширины окна строку на месте не обновить: она переносится
            line = line[:shutil.get_terminal_size().columns - 1]
            self.stream.write('\r' + line.ljust(self.width))
            self.width = len(line)
        else:
            self.stream.write(line + '\n')
        self.stream.flush()


def process_input_data(in_fpath):
    """Парсит входные данные из файла. Возвращает 3 NDarray из целых чисел для быстрого выполнения:
    1. поле фишек
    2. стоимость в том порядке, как в файле
    3. order (порядок перемещений фишек), как задано в файле"""
    init_field = []
    rows, cols = 0, 0   # размеры поля фишек
    init_costs = []
    init_order = []
    state = ud.parser_state.BLOCK_AWAIT  # состояние конечного автомата парсера

    def raise_invalid_input(idx, l):
        """Вызывает исключение о неправильной строке"""
        raise ValueError(f'Неверный формат входа в строке {idx+1}: \'{' '.join(l)}\'')

    processed_blocks = []   # список уже обработанных блоков
    # utf-8-sig: файл из Блокнота может начинаться с метки BOM; errors='replace': русские комментарии
    # в кодировке Windows-1251 не ломают чтение (комментарии всё равно отбрасываются)
    with open(in_fpath, 'rt', encoding='utf-8-sig', errors='replace') as fin:
        for l_idx, line in enumerate(fin):
            line = line.upper().partition(ud.COMMENT)[0].strip().split()    # приводим строку к списку "слов"
            # print(f'{state} {line}')
            for word_idx, word in enumerate(line):  # смотрим на каждое слово в отдельности
                if state == ud.parser_state.BLOCK_AWAIT:    # автомат ждёт новый блок, проверяем на ключевое слово и переходим в соотв. состояние
                    if word == ud.DATA_BLOCK_KW:
                        state = ud.parser_state.DATA
                    elif word == ud.COST_BLOCK_KW:
                        state = ud.parser_state.COST
                    elif word == ud.ORDER_BLOCK_KW:
                        state = ud.parser_state.ORDER
                    else:   # не встретили правильного ключевого слова
                        raise_invalid_input(l_idx, line)

                elif state == ud.parser_state.DATA:  # обработка поля (размер и расположение фишек)
                    if word != ud.SIZE_LINE_KW:
                        raise_invalid_input(l_idx, line)
                    else:
                        state = ud.parser_state.SIZE

                elif state == ud.parser_state.SIZE:  # читаем размер поля
                    int_val_cnt = word_idx-1
                    if int_val_cnt == 0:    # всего может быть ровно 2 размерности после ключевого слова
                        rows = int(word)
                    elif int_val_cnt == 1:
                        cols = int(word)
                    else:
                        raise_invalid_input(l_idx, line)
                    if int_val_cnt >= 1:
                        state = ud.parser_state.FIELD

                elif state == ud.parser_state.FIELD:    # читаем фишки
                    if not word_idx:
                        # кол-во целых неотриц. чисел или пустых
                        numbers_cnt = [i for i in map(lambda s: s.isdigit() or s in ud.EMPTY_CELL_KW, line)].count(1)
                        if (len(line) < cols or abs(numbers_cnt-len(line)) > 1) and word != ud.BLOCK_END:  # слишком мало чисел в строке
                            raise_invalid_input(l_idx, line)
                    if word.isdigit():
                        init_field.append(int(word))    # записываем число в конец списка
                        if word_idx >= cols:
                            raise_invalid_input(l_idx, line)   # слишком много чисел в строке
                    elif word in ud.EMPTY_CELL_KW:  # пустая клетка
                        init_field.append(ud.EMPTY_CELL_VALUE)

                elif state == ud.parser_state.COST:  # чтение стоимостей
                    if not word_idx:
                        numbers_cnt = [i for i in map(lambda s: s.isdigit(), line)].count(1)    # кол-во неотриц. чисел в строке
                        if numbers_cnt != 4 and word != ud.BLOCK_END:   # неправильное кол-во чисел
                            raise_invalid_input(l_idx, line)
                    if word.isdigit():
                        init_costs.append(int(word))

                elif state == ud.parser_state.ORDER:    # чтение решения (порядка перемещений)
                    if word_idx == 0 and word.isdigit():    # сначала идёт неотр. целое число (номер фишки)
                        init_order.append([int(word), -1])
                    elif word_idx == 1 and word in ud.DIRS_ORDER_KWS:   # потом ключевое слово направления
                        init_order[-1][1] = ud.strdir2int[word]
                    elif word != ud.BLOCK_END:  # если идёт третье слово (не конец), то это ошибка
                        raise_invalid_input(l_idx, line)

                if word.find(ud.BLOCK_END) != -1:   # любой блок здесь завершается, если встречен символ конца
                    if state not in processed_blocks:
                        processed_blocks.append(state)  # добавляем в обработанные, чтобы каждый блок был только 1 раз в файле
                    else:
                        raise_invalid_input(l_idx, line)       # блок встречен не 1 раз - ошибка
                    state = ud.parser_state.BLOCK_AWAIT  # всё ок, ожидаем след. блок

        # проверки на правильность исходных данных
        if rows*cols != len(init_field):
            raise ValueError(f'Неправильный размер поля или формат клеток. Считано {len(init_field)}, задано {rows*cols}')
        else:
            init_field = np.array(init_field, dtype=int).reshape(rows, cols)    # приводим 1-мерный список к 2-мерному массиву
        if init_field.size != np.unique(init_field).size:
            raise ValueError('Фишки на поле повторяются или есть несколько пустых мест')
        if len(init_costs) != 4:    # если стоимость не (до-)определена
            init_costs = [1 for i in range(4)]
        init_costs = np.array(init_costs, dtype=int)
        init_order = np.array(init_order, dtype=int)
    return init_field, init_costs, init_order


def writeout_result(out_fpath, target_val, field_data, costs, res_order):
    """Выгружает решение (блок данных, стоимостей и порядок) в файл. В 1 строке пишет комментарий со значением целевой функции.
    Аргументы не валидируются.
    - `target_val` - значение целевой функции, число
    - `field_data` - 2-мерный массив/список состояния поля
    - `costs` - список / 1-мерный массив стоимостей
    - `res_order` - 2-мерный массив/список порядка перемещений"""
    directory = os.path.dirname(os.path.abspath(out_fpath))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wt', encoding='utf-8', dir=directory,
                                         prefix='.solver-', suffix='.tmp', delete=False) as fout:
            temporary = fout.name
            fout.write(f'{ud.COMMENT} Значение целевой функции: {target_val}\n')    # выгрузка целевой ф.
            rows, cols = field_data.shape
            fout.write(f'{ud.DATA_BLOCK_KW}\n{ud.SIZE_LINE_KW} {rows} {cols}\n')    # запись размера в блоке data
            for field_row in field_data:        # выгрузка строк поля
                # все числа, кроме пустой клетки
                fout.write(' '.join(list(map(lambda i: ud.EMPTY_CELL_KW[-1] if i == ud.EMPTY_CELL_VALUE else str(i), field_row)))+'\n')
            fout.write(f'{ud.BLOCK_END}\n{ud.COST_BLOCK_KW}\n')  # запись начала блока стоимости
            fout.write(f'{' '.join(map(str, costs))}\n{ud.BLOCK_END}\n')    # строка стоимостей
            fout.write(f'{ud.ORDER_BLOCK_KW}\n')    # начало блока порядка перемещений
            for ord_row in res_order:           # выгрузка порядка
                fout.write(' '.join([str(ord_row[0]), ud.intdir2str[ord_row[-1]]])+'\n')    # первое значение - число, второе превращаем в ключевое слово
            fout.write(f'{ud.BLOCK_END}')
        os.replace(temporary, out_fpath)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def pop_time_limit(args):
    """Убирает из списка аргументов командной строки args предел времени решения (-t СЕКУНДЫ, --time СЕКУНДЫ
    или --time=СЕКУНДЫ) и возвращает его в секундах: 0 - без предела; None - предел не задан (тогда он
    defines.TIME_LIMIT)"""
    for k, arg in enumerate(args):
        if arg in ud.TIME_LIM_ARG or arg.startswith(f'{ud.TIME_LIM_ARG[-1]}='):
            if '=' in arg:
                value, count = arg.partition('=')[2], 1
            else:
                value, count = (args[k+1] if k + 1 < len(args) else ''), 2
            del args[k:k+count]
            try:
                seconds = float(value)
            except ValueError:
                seconds = -1.0
            if not (seconds >= 0 and math.isfinite(seconds)):
                raise ValueError(f'Предел времени решения - число секунд (0 - без предела), а задано: \'{value}\'')
            return seconds
    return None


def pop_flag(args, *names):
    """Убирает из списка аргументов командной строки args ключ без значения (любое из имён names) и возвращает,
    был ли он"""
    found = any(arg in names for arg in args)
    args[:] = [arg for arg in args if arg not in names]
    return found


def pop_workers_num(args):
    """Убирает из списка аргументов командной строки args число процессов и возвращает его: 0 - автоматически; None - не задано"""
    for k, arg in enumerate(args):
        if arg in ud.PROC_NUM_ARG or arg.startswith(f'{ud.PROC_NUM_ARG[-1]}='):
            if '=' in arg:
                value, count = arg.partition('=')[2], 1
            else:
                value, count = (args[k+1] if k + 1 < len(args) else ''), 2
            del args[k:k+count]
            try:
                workers = int(value)
            except ValueError:
                workers = -1
            if not (workers >= 0 and math.isfinite(workers)):
                raise ValueError(f'Число процессов задано неправильно: \'{value}\'')
            if workers > 0:
                return workers
    return None


def pop_choice(args, name, choices, default):
    """Читает параметр перечисления: --name VALUE или --name=VALUE."""
    value = default
    for k in range(len(args) - 1, -1, -1):
        arg = args[k]
        if arg == name or arg.startswith(name + '='):
            if '=' in arg:
                value, count = arg.partition('=')[2], 1
            else:
                value, count = (args[k+1] if k+1 < len(args) else ''), 2
            del args[k:k+count]
            if value not in choices:
                raise ValueError(f'{name}: допустимы {", ".join(choices)}, задано {value!r}')
    return value


def usage():
    return f"""Использование: python main.py <входной файл> [<выходной файл>] [параметры]
  -f, --force             Собрать все фишки; выбрать наибольшую F среди найденных полных решений.
                          Если полного решения к сроку нет — ошибка, файл не записывается.
  -t, --time СЕКУНДЫ      Предел времени (по умолчанию {ud.TIME_LIMIT:g} с; 0 — без предела).
  -mp, --processes ЧИСЛО  Число параллельных процессов (0 — автоматически).
  --cpu                   Решать только на процессоре.
  --gpu-rounds РЕЖИМ      limited, full, spread (по умолчанию spread).
  --gpu-budget РЕЖИМ      fixed, adaptive (по умолчанию fixed).
  -h, --help              Эта справка.
Без --force выбирается наибольшая F, в том числе у частично собранного поля.
Непустой ORDER во входном файле проверяется; с --force он должен собирать поле полностью.
Выход: 0 — успех; 1 — ошибка входа; 2 — с --force не найдено полного решения к сроку.
Предел проверяется между шагами поиска; отдельная операция JIT/CUDA может закончиться позже."""


# ======================== Программа начинается тут ========================
if __name__ == '__main__':
    try:
        time_start = time.monotonic()
        args = sys.argv[1:]
        if pop_flag(args, '-h', '--help'):
            print(usage())
            sys.exit(0)
        force = pop_flag(args, *ud.FORCE_SOLVE_ARG)
        sv.GPU_ROUNDS_MODE = pop_choice(args, '--gpu-rounds', sv.GPU_ROUNDS_MODES, sv.GPU_ROUNDS_MODE)
        sv.GPU_ROUNDS_BUDGET = pop_choice(args, '--gpu-budget', sv.GPU_ROUNDS_BUDGETS, sv.GPU_ROUNDS_BUDGET)
        time_limit = pop_time_limit(args)   # предел времени решения, с
        sv.workers = pop_workers_num(args)  # принудительный максимум параллельных процессов
        cpu_only = pop_flag(args, '--cpu')  # лучевой поиск только на процессоре, без видеокарты
        for i in args:
            if i.startswith('-'):
                raise ValueError(f'Неизвестный аргумент: \'{i}\'')
        if time_limit is None:
            time_limit = ud.TIME_LIMIT
        input_fpath, output_fpath = None, None
        if len(args) > 2:
            raise ValueError('Ожидаются входной и необязательный выходной файл; см. --help')
        if len(args) > 1:
            input_fpath, output_fpath = args[0], args[1]
        elif args:
            input_fpath = args[0]
            output_fpath = input_fpath + ud.DEFAULT_OUT_FNAME_SUFFIX
        init(autoreset=1)

        if input_fpath is not None:
            print(f'{ud.INFO_LOG_KW} Исходный файл: {input_fpath}')
            time_input_read_start = time.perf_counter()
            field, costs, order = process_input_data(input_fpath)
            ch.validate_field(field)
            time_validate_end = time.perf_counter()
            print(f'{ud.TIME_LOG_KW} Чтение входного файла и валидация - за {time_validate_end-time_input_read_start:f} с')
            if not ch.is_solvable(field):
                if force:
                    raise ValueError('Из этого расположения нельзя собрать поле полностью (--force)')
                print(f'{ud.WARN_LOG_KW} Из этого расположения нельзя собрать поле полностью')
            if len(order):  # задан ORDER - режим проверки
                try:
                    time_solve_end = time.perf_counter()
                    result = ch.check_order(field, costs, order)
                    if force and result.placed != field.size - 1:
                        raise ValueError('ORDER не собирает поле полностью (--force)')
                    time_chk_end = time.perf_counter()
                    print(f'{ud.TIME_LOG_KW} Проверка решения - за {time_chk_end-time_solve_end:f} с')
                except ch.OrderError as e:
                    print(f'{ud.ERROR_LOG_KW} ORDER некорректен. {e}')
                    sys.exit(1)
                print(f'{ud.INFO_LOG_KW} ORDER корректен')
            else:           # ORDER не задан - режим решения
                if field.size > ud.PROGRESS_MIN_CELLS:
                    sv.progress = ConsoleProgress()
                if sv.workers is None or sv.workers > sv.MAX_WORKERS:
                    print(f'{ud.INFO_LOG_KW} Автоматический выбор числа процессов')
                    sv.workers = sv.worker_count()  # способы решения - одновременно на всех ядрах, сколько хватит памяти
                print(f'{ud.INFO_LOG_KW} Процессов для решения всеми способами: {sv.workers}')
                if time_limit:
                    print(f'{ud.INFO_LOG_KW} Предел времени решения: {time_limit:g} с (ключ -t 0 - без предела)')
                    sv.deadline = time_start + time_limit - min(ud.TIME_LIMIT_MARGIN, time_limit / 20)
                else:
                    print(f'{ud.INFO_LOG_KW} Без предела времени решения')
                if sv.fastbeam is None:
                    print(f'{ud.WARN_LOG_KW} Лучевой поиск на numpy; на numba он будет быстрее')
                sv.GPU_BEAM = not cpu_only
                if sv.gpu_ready():
                    print(f'{ud.INFO_LOG_KW} Видеокарта с CUDA есть, один из способов решения - на ней')
                elif cpu_only:
                    print(f'{ud.INFO_LOG_KW} CUDA принудительно не используется')
                else:
                    print(f'{ud.WARN_LOG_KW} Видеокарта недоступна (нужны NVIDIA CUDA и pip install -r requirements-gpu.txt) => все способы решения на процессоре')
                time_solve_start = time.perf_counter()
                order = np.array(sv.solve(field, costs, force=force), dtype=int).reshape(-1, 2)
                time_solve_end = time.perf_counter()
                if sv.progress is not None:
                    sv.progress.done()
                print(f'{ud.TIME_LOG_KW} Решение - за {time_solve_end-time_solve_start:f} с')
                if sv.answer_method:
                    print(f'{ud.INFO_LOG_KW} Лучший ответ дал способ "{sv.answer_method}"')
                if sv.interrupted:
                    print(f'{ud.WARN_LOG_KW} Предел времени: часть способов прервана или не начата; ответ — лучший найденный' + (' полный' if force else ''))
                result = ch.check_order(field, costs, order)    # решение проверяется независимо
                if force and result.placed != field.size - 1:
                    raise sv.ForceTimeoutError('Полное решение не найдено (--force); файл не записан')
                time_chk_end = time.perf_counter()
                print(f'{ud.TIME_LOG_KW} Проверка решения - за {time_chk_end-time_solve_end:f} с')
                print(f'{ud.INFO_LOG_KW} ORDER построен')
                time_write_start = time.perf_counter()
                writeout_result(output_fpath, result.target, field, costs, order)
                time_write_end = time.perf_counter()
                print(f'{ud.TIME_LOG_KW} Выгрузка решения в {output_fpath} - за {time_write_end-time_write_start:f} с')

            moves_str = ', '.join(f'{kw}: {n}' for kw, n in zip(ud.DIRS_ORDER_KWS, result.moves_count))
            print(f'\n{ud.INFO_LOG_KW} Перемещений: {result.moves_count.sum()} ({moves_str}), стоимость: {result.cost}')
            print(f'{ud.INFO_LOG_KW} Фишек на своих местах: {result.placed} из {field.size-1}')
            print(f'{ud.INFO_LOG_KW} Целевая функция F = {ud.TILE_REWARD} * {result.placed} - {result.cost} = {result.target}')
        else:
            raise ValueError(usage())
    except sv.ForceTimeoutError as e:
        print(f'{ud.ERROR_LOG_KW} {e}', file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f'{ud.ERROR_LOG_KW} {e}', file=sys.stderr)
        sys.exit(1)
