import math
import os
import shutil
import sys
import threading
import time
import re
from contextlib import contextmanager
from multiprocessing import get_context
# Один поток OpenBLAS, до импорта numpy: решатель не вызывает BLAS, а numpy заводит поток на каждый логический
# процессор и резервирует под них около 485 МиБ памяти (commit в Windows) в каждом процессе, при -mp 8 - около 4,3 ГиБ.
# Процессы пула наследуют переменную. Значение, заданное пользователем, не меняется
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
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

    def __init__(self, stream=sys.stdout):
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
        line = f'[{seconds // 60:3d}:{seconds % 60:02d}] {text}'
        if self.inplace:    # длиннее ширины окна строку на месте не обновить: она переносится
            line = line[:shutil.get_terminal_size().columns - 1]
            self.stream.write('\r' + line.ljust(self.width))
            self.width = len(line)
        else:
            self.stream.write(line + '\n')
        self.stream.flush()


@contextmanager
def report_gpu_usage(available):
    """На время решения одного поля выводит первое подтверждение работы доступной видеокарты."""
    if not available or sv.gpu_backend().SIM:
        yield
        return
    suffix = '' if sv.opencl_device is None else f' (OpenCL {sv.opencl_device}, {sv.gpu_backend().device_name()})'
    # Работник может выполнить поиск задолго до возврата задачи. Оповещение выводит основной процесс.
    event = get_context('spawn').Event()
    finished_without_gpu = False

    def announce():
        """Ждёт первого уровня на видеокарте или окончания решения и выводит подтверждение один раз."""
        event.wait()
        if not finished_without_gpu:
            print(f'\n{ud.INFO_LOG_KW} Видеокарта используется для решения этого поля{suffix}', flush=True)

    watcher = threading.Thread(target=announce)
    watcher.start()
    previous, sv.gpu_started = sv.gpu_started, event
    try:
        yield
    finally:
        sv.gpu_started = previous
        # При быстром ответе работник мог уже подать сигнал, а поток ещё не успел его вывести.
        if not event.is_set():
            finished_without_gpu = True
            event.set()
        watcher.join()
    if finished_without_gpu:
        print(f'\n{ud.INFO_LOG_KW} Поле решено без поиска на видеокарте')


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

    def raise_invalid_input(idx, l, msg=''):
        """Вызывает исключение о неправильной строке и может вывести дополнительное непустое сообщение"""
        str_msg = f'. \"{msg}\"' if len(msg) > 0 else ''
        raise ValueError(f'Неверный формат входа в строке {idx + 1}: \'{' '.join(l)}\'{str_msg}')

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
                    int_val_cnt = word_idx - 1
                    if int_val_cnt == 0:    # всего может быть ровно 2 размерности после ключевого слова
                        try:
                            rows = int(word)
                        except ValueError as e:
                            raise_invalid_input(l_idx, line, str(e))
                    elif int_val_cnt == 1:
                        try:
                            cols = int(word)
                        except ValueError as e:
                            raise_invalid_input(l_idx, line, str(e))
                    else:
                        raise_invalid_input(l_idx, line)
                    if int_val_cnt >= 1:
                        state = ud.parser_state.FIELD

                elif state == ud.parser_state.FIELD:    # читаем фишки
                    if not word_idx:
                        # кол-во целых неотриц. чисел или пустых
                        numbers_cnt = [i for i in map(lambda s: s.isdigit() or s in ud.EMPTY_CELL_KW, line)].count(1)
                        if (len(line) < cols or abs(numbers_cnt - len(line)) > 1) and word != ud.BLOCK_END:  # слишком мало чисел в строке
                            raise_invalid_input(l_idx, line)
                    if word.isdigit():
                        try:
                            init_field.append(int(word))    # записываем число в конец списка
                        except ValueError as e:
                            raise_invalid_input(l_idx, line, str(e))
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
                        try:
                            init_costs.append(int(word))
                        except ValueError as e:
                            raise_invalid_input(l_idx, line, str(e))

                elif state == ud.parser_state.ORDER:    # чтение решения (порядка перемещений)
                    if word_idx == 0 and word.isdigit():    # сначала идёт неотр. целое число (номер фишки)
                        try:
                            init_order.append([int(word), -1])
                        except ValueError as e:
                            raise_invalid_input(l_idx, line, str(e))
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
        if state != ud.parser_state.BLOCK_AWAIT:
            raise ValueError(f'Неожиданный конец файла')
        if rows * cols != len(init_field):
            raise ValueError(f'Неправильный размер поля или формат клеток. Считано {len(init_field)}, задано {rows * cols}')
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
    with open(out_fpath, 'wt', encoding='utf-8') as fout:
        fout.write(f'{ud.COMMENT} Значение целевой функции: {target_val}\n')    # выгрузка целевой ф.
        rows, cols = field_data.shape
        fout.write(f'{ud.DATA_BLOCK_KW}\n{ud.SIZE_LINE_KW} {rows} {cols}\n')    # запись размера в блоке data
        for field_row in field_data:        # выгрузка строк поля
            # все числа, кроме пустой клетки
            fout.write(' '.join(list(map(lambda i: ud.EMPTY_CELL_KW[-1] if i == ud.EMPTY_CELL_VALUE else str(i), field_row))) + '\n')
        fout.write(f'{ud.BLOCK_END}\n{ud.COST_BLOCK_KW}\n')  # запись начала блока стоимости
        fout.write(f'{' '.join(map(str, costs))}\n{ud.BLOCK_END}\n')    # строка стоимостей
        fout.write(f'{ud.ORDER_BLOCK_KW}\n')    # начало блока порядка перемещений
        for ord_row in res_order:           # выгрузка порядка
            fout.write(' '.join([str(ord_row[0]), ud.intdir2str[ord_row[-1]]]) + '\n')    # первое значение - число, второе превращаем в ключевое слово
        fout.write(f'{ud.BLOCK_END}')


def pop_time_limit(args):
    """Убирает из списка аргументов командной строки args предел времени решения (-t СЕКУНДЫ, --time СЕКУНДЫ
    или --time=СЕКУНДЫ) и возвращает его в секундах: 0 - без предела; None - предел не задан (тогда он
    defines.TIME_LIMIT)"""
    for k, arg in enumerate(args):
        if arg in ud.TIME_LIM_ARG or arg.startswith(f'{ud.TIME_LIM_ARG[-1]}='):
            if '=' in arg:
                value, count = arg.partition('=')[2], 1
            else:
                value, count = (args[k + 1] if k + 1 < len(args) else ''), 2
            del args[k:k + count]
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
                value, count = (args[k + 1] if k + 1 < len(args) else ''), 2
            del args[k:k + count]
            try:
                workers = int(value)
            except ValueError:
                workers = -1
            if not (workers >= 0 and math.isfinite(workers)):
                raise ValueError(f'Число процессов задано неправильно: \'{value}\'')
            if workers > 0:
                return workers
    return None


def pop_opencl(args):
    """Удаляет ключ OpenCL из args и возвращает идентификатор платформы и устройства или None."""
    selector = None
    for i in reversed(range(len(args))):
        token = args[i]
        if token not in ud.OPENCL_ARG and not token.startswith(ud.OPENCL_ARG[-1] + '='):
            continue
        if selector is not None:
            raise ValueError('Укажите только одно устройство OpenCL')
        if token in ud.OPENCL_ARG:
            selector = args.pop(i + 1) if i + 1 < len(args) else ''
        else:
            selector = token.partition('=')[2]
        args.pop(i)
        parts = selector.split(':')
        if len(parts) != 2 or not all(part.isascii() and part.isdigit() for part in parts):
            raise ValueError(f'Укажите устройство как ПЛАТФОРМА:УСТРОЙСТВО, например 0:0')
    return selector


def list_opencl():
    """Выводит доступные идентификаторы GPU для передачи ключу выбора OpenCL."""
    try:
        from openclbeam import devices
    except ImportError as exc:
        raise RuntimeError('Для списка устройств установите зависимости из requirements-opencl.txt') from exc
    cards = devices()
    if not cards:
        print(f'{ud.WARN_LOG_KW} Доступные видеокарты OpenCL не найдены')
    for selector, vendor, name in cards:
        print(f'{ud.INFO_LOG_KW} {selector}\t{vendor}\t{name}')


help_msg = f"\nИспользование: <входной файл> [<выходной файл>] [<параметры>] [<флаги>]\n" +\
    'Параметры:\n' +\
    f"\t{' | '.join(ud.TIME_LIM_ARG)} <число секунд> - предел времени решения (по умолчанию {ud.TIME_LIMIT:g} с, 0 - без предела): ответ - лучший из способов решения к сроку\n" +\
    f"\t{' | '.join(ud.PROC_NUM_ARG)} <число> - принудительное задание числа параллельных процессов при проверке всех способов\n" +\
    f"\t{' | '.join(ud.OPENCL_ARG)} <устройство> - использовать выбранную видеокарту OpenCL\n" +\
    'Флаги:\n' +\
    f"\t{' | '.join(ud.LIST_OPENCL_ARG)} - вывести список устройств OpenCL и выйти\n" +\
    f"\t{' | '.join(ud.CPU_SOLVE_ARG)} - решать только на процессоре (по умолчанию несколько способов - на видеокарте CUDA, если она есть)\n" +\
    f"\t{' | '.join(ud.FORCE_SOLVE_ARG)} - собрать все фишки, выбрать наибольшую F среди найденных полных решений\n" +\
    f'\t{' | '.join(ud.ALL_METHODS_ARG)} - НЕ РЕКОМЕНДУЕТСЯ использовать; принудительно решать большинством способов, долго'


def print_start_msg(version='WIP', show_logo=True):
    """Выводит красивое название программы и версию в терминал"""

    def remove_ansi_colors(text):
        """Удаляет ANSI escape-последовательности, отвечающие за цвет и стиль текста"""
        pattern = re.compile(r'\x1b\[[0-9;]*m')
        return pattern.sub('', text)

    ver_msg = f'Версия {version[:41]:41}'
    start_msg = "    ┌─────────────────────────────────────────────────────────────────────────────────┐\n" +\
        "    |  \033[0;34m▄\033[0;94m▄▄▄▄\033[0;34m▄\033[0;37m \033[0;34m▄\033[0;94m▄▄▄▄▄▄▄▄▄\033[0;34m▄\033[0;37m                        \033[0;34m▄\033[0;94m▄▄▄\033[0;34m▄\033[0;37m                              \033[0m  |\n" +\
        "    |  \033[0;94m█\033[0;30m▀\033[0;37m   \033[0;34m█\033[0;37m \033[0;94m█\033[0;30m▀\033[0;37m        \033[0;34m█\033[0;37m                        \033[0;94m█\033[0;30m▀\033[0;37m  \033[0;34m█\033[0;37m                              \033[0m  |\n" +\
        "    |  \033[0;94m█\033[0;37m    \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m  \033[0;34m▀▀▀▀█\033[0;34;44m▄\033[0;34m▀▀\033[0;37m                        \033[0;94m█\033[0;37m   \033[0;34m█\033[0;37m                              \033[0m  |\n" +\
        "    |  \033[0;94m█\033[0;37m    \033[0;34m█\033[0;37m \033[0;34m▀▀▀▀\033[0;94;44m▄\033[0;37m   \033[0;34m▀\033[0;34;44m▀\033[0;34m▄\033[0;37m      \033[0;34;44m▀\033[0;94m▀▀▀▀▀▀▀\033[0;34;44m▀\033[0;37m \033[0;34;44m▀\033[0;94m▀▀▀▀▀\033[0;34;44m▀\033[0;37m \033[0;94m█\033[0;37m   \033[0;34m█\033[0;94m▄▄▄\033[0;34m▄\033[0;37m \033[0;34;44m▀\033[0;94m▀▀█▀▀\033[0;34;44m▀\033[0;37m \033[0;34m▄\033[0;94m▄▄▄▄▄▄▄\033[0;34m▄\033[0;37m \033[0;34;44m▀\033[0;94m▀▀▀▀▀\033[0;34;44m▀\033[0m  |\n" +\
        "    |  \033[0;94m█\033[0;37m    \033[0;34m█\033[0;37m \033[0;94;44m▄\033[0;94m▀▀▀\033[0;34m▀\033[0;37m     \033[0;34m█\033[0;37m      \033[0;94m█\033[0;37m    \033[0;34m▄▄▄\033[0;34;44m▄\033[0;37m \033[0;94m█\033[0;37m  \033[0;34m▄\033[0;37m  \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m   \033[0;34m█\033[0;37m   \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m  \033[0;94m▓\033[0;37m  \033[0;34m█\033[0;37m \033[0;94m█\033[0;30m▀\033[0;37m \033[0;94m▄\033[0;37m    \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m  \033[0;94m▄\033[0;34m▄▄\033[0;34;44m▄\033[0m  |\n" +\
        "    |  \033[0;94m█\033[0;37m    \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m         \033[0;34m█\033[0;37m      \033[0;34;44m▄\033[0;94m▄▄▄\033[0;37m    \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m  \033[0;34m▀\033[0;37m  \033[0;34m█\033[0;37m \033[0;94m█\033[0;37m       \033[0;34m█\033[0;37m \033[0;94m▀█\033[0;37m   \033[0;34m█▀\033[0;37m \033[0;94m█\033[0;37m    \033[0;34m▀▀▀█\033[0;37m \033[0;94m█\033[0;37m  \033[0;34m█\033[0;37m   \033[0m  |\n" +\
        "    |  \033[0;34;44m▄\033[0;34m▄▄▄▄\033[0;34;44m▄\033[0;37m \033[0;34;44m▄\033[0;34m▄▄▄▄▄▄▄▄\033[0;34;44m▄\033[0;34m▀\033[0;37m      \033[0;34;44m▄\033[0;34m▄▄▄▄▄▄▄\033[0;34;44m▄\033[0;37m \033[0;34;44m▄\033[0;34m▄▄▄▄▄\033[0;34;44m▄\033[0;37m \033[0;34;44m▄\033[0;34m▄▄▄▄▄▄\033[0;37m \033[0;34;44m▀\033[0;37m  \033[0;34m▀\033[0;34;44m▄\033[0;34m▄\033[0;34;44m▄\033[0;34m▀\033[0;34m  \033[0;34;44m▄\033[0;34m▄▄▄▄▄▄\033[0;37m \033[0;34m█\033[0;37m \033[0;34;44m▄\033[0;34m▄▄█\033[0;37m   \033[0m  |\n" +\
        "    |  \033[0;37m                                               \033[0;34m▀\033[0;34;44m▄▀\033[0;34m█\033[0;37m              \033[0;34m▀\033[0;34;44m▄\033[0;34m▄█\033[0;37m        \033[0m  |\n" +\
        f"    |  \033[0;37m {ver_msg} \033[0;34m▀\033[0;37m                 \033[0;34m▀\033[0;37m        \033[0m  |\n" +\
        "    └─────────────────────────────────────────────────────────────────────────────────┘"

    if not show_logo:
        print(ver_msg)
    elif sys.stdout.isatty():
        print(start_msg)
    else:
        print(remove_ansi_colors(start_msg))


# ======================== Программа начинается тут ========================
if __name__ == '__main__':
    try:
        version = ud.PROGRAM_VERSION + '-' + ud.solver_digest(15)
        try:
            print_start_msg(version)
        except UnicodeEncodeError:
            print_start_msg(version=version, show_logo=False)    # если выводится в кодировке, где нет нужных символов, то пропускаем логотип, только версия
        time_start = time.monotonic()
        args = sys.argv[1:]
        if pop_flag(args, *ud.LIST_OPENCL_ARG):  # перечисляем устройства и выходим
            list_opencl()
            sys.exit(0)
        time_limit = pop_time_limit(args)   # предел времени решения, с
        sv.workers = pop_workers_num(args)  # принудительный максимум параллельных процессов
        cpu_only = pop_flag(args, *ud.CPU_SOLVE_ARG)  # лучевой поиск только на процессоре, без видеокарты
        sv.opencl_device = pop_opencl(args)
        if cpu_only and sv.opencl_device is not None:
            raise ValueError(f'\'{ud.CPU_SOLVE_ARG[-1]}\' и \'{ud.OPENCL_ARG[-1]}\' несовместимы')
        force = pop_flag(args, *ud.FORCE_SOLVE_ARG)   # обязательно собрать поле полностью
        sv.all_methods = pop_flag(args, *ud.ALL_METHODS_ARG)
        for i in args:
            if i.startswith('-'):
                raise ValueError(f'Неизвестный аргумент: \'{i}\'')
        if time_limit is None:
            time_limit = ud.TIME_LIMIT
        input_fpath, output_fpath = None, None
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
            print(f'{ud.TIME_LOG_KW} Чтение входного файла и валидация - за {time_validate_end - time_input_read_start:f} с')
            if not ch.is_solvable(field):
                not_slvbl_msg = 'Из этого расположения нельзя собрать поле полностью'
                if force:
                    raise ValueError(not_slvbl_msg)
                print(f'{ud.WARN_LOG_KW} {not_slvbl_msg}')
            if len(order):  # задан ORDER - режим проверки
                try:
                    time_solve_end = time.perf_counter()
                    result = ch.check_order(field, costs, order)
                    if force and result.placed != field.size - 1:
                        raise ch.OrderError('ORDER не собирает поле полностью')
                    time_chk_end = time.perf_counter()
                    print(f'{ud.TIME_LOG_KW} Проверка решения - за {time_chk_end - time_solve_end:f} с')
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
                if sv.all_methods:
                    print(f'{ud.WARN_LOG_KW} Решение почти всеми реализованными способами, долго')
                if sv.fastbeam is None:
                    print(f'{ud.WARN_LOG_KW} Лучевой поиск на numpy; на numba он будет быстрее')
                sv.GPU_BEAM = not cpu_only
                gpu_available = sv.gpu_ready()
                if sv.opencl_device is not None:
                    print(f'{ud.INFO_LOG_KW} Доступна видеокарта OpenCL {sv.opencl_device}, {sv.gpu_backend().device_name()}')
                elif gpu_available:
                    device = 'Включён симулятор CUDA' if sv.gpubeam.SIM else 'Видеокарта с CUDA доступна'
                    print(f'{ud.INFO_LOG_KW} {device}')
                elif cpu_only:
                    print(f'{ud.INFO_LOG_KW} CUDA принудительно не используется')
                else:
                    print(f'{ud.WARN_LOG_KW} Видеокарта недоступна (нужны NVIDIA CUDA и pip install -r requirements-cuda.txt) => все способы решения на процессоре')
                time_solve_start = time.perf_counter()
                with report_gpu_usage(gpu_available):
                    order = np.array(sv.solve(field, costs, force=force), dtype=int).reshape(-1, 2)  # решение запускается тут
                time_solve_end = time.perf_counter()
                if sv.progress is not None:
                    sv.progress.done()
                print(f'{ud.TIME_LOG_KW} Решение - за {time_solve_end - time_solve_start:f} с')
                if sv.answer_method:
                    method = sv.answer_method
                    print(f'{ud.INFO_LOG_KW} Метод: {method[:1].lower()}{method[1:]}')  # делает маленькой только первую букву
                if sv.answer_improvements:
                    *first, last = [name[:1].lower() + name[1:] for name in sv.answer_improvements]
                    if first:
                        print(f'{ud.INFO_LOG_KW} Прирост F дали {", ".join(first)} и {last}')
                    else:
                        print(f'{ud.INFO_LOG_KW} Прирост F: {last}')
                if sv.interrupted:
                    print(f'{ud.WARN_LOG_KW} Предел времени: часть способов решения закончена раньше (остаток - сборкой) или не начата, ответ - лучший из них')
                result = ch.check_order(field, costs, order)    # решение проверяется независимо
                if force and result.placed != field.size - 1:
                    raise RuntimeError('Полное решение не найдено')
                time_chk_end = time.perf_counter()
                print(f'{ud.TIME_LOG_KW} Проверка решения - за {time_chk_end - time_solve_end:f} с')
                print(f'{ud.INFO_LOG_KW} ORDER построен')
                time_write_start = time.perf_counter()
                writeout_result(output_fpath, result.target, field, costs, order)
                time_write_end = time.perf_counter()
                print(f'{ud.TIME_LOG_KW} Выгрузка решения в {output_fpath} - за {time_write_end - time_write_start:f} с')

            moves_str = ', '.join(f'{kw}: {n}' for kw, n in zip(ud.DIRS_ORDER_KWS, result.moves_count))
            print(f'\n{ud.INFO_LOG_KW} Перемещений: {result.moves_count.sum()} ({moves_str}), стоимость: {result.cost}')
            print(f'{ud.INFO_LOG_KW} Фишек на своих местах: {result.placed} из {field.size - 1}')
            print(f'{ud.INFO_LOG_KW} Целевая функция F = {ud.TILE_REWARD} * {result.placed} - {result.cost} = {result.target}')
        else:
            raise ValueError(help_msg)
    except KeyboardInterrupt as ke:
        print(f'\n{ud.WARN_LOG_KW} Остановка решателя ...')
    except Exception as e:
        print(f'{ud.ERROR_LOG_KW} {e}')  # это уйдёт в stdout
        raise           # это уйдёт в stderr
