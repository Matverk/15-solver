"""Пользовательские настройки и ключевые слова."""
from enum import Enum
from pathlib import Path
import hashlib
from colorama import Fore

PROGRAM_VERSION = 'development'

SOLVER_FILES = ('main.py', 'solver.py', 'checker.py', 'defines.py', 'fastbeam.py', 'fastpolish.py', 'fastwindow.py',
                'gpubeam.py', 'openclbeam.py', 'openclbeam.cl', 'openclorder.cl', 'beamprefix.py', 'columnorder.py',
                'pathsplice.py', 'endsearch.py', 'axispath.py', 'striproute.py', 'fastline.py')

DEFAULT_OUT_FNAME_SUFFIX = '_SOLVED.txt'

TIME_LIM_ARG = ('-t', '--time')         # имя аргумента для задания времени решения
PROC_NUM_ARG = ('-mp', '--processes')   # имя аргумента для задания числа процессов
CPU_SOLVE_ARG = ('--cpu',)  # имя аргумента решения только на ЦП
OPENCL_ARG = ('--opencl',)  # включение OpenCL
LIST_OPENCL_ARG = ('--list-opencl',)    # вывести список устройств с OpenCL
FORCE_SOLVE_ARG = ('-f', '--force')     # обязательная полная сборка
ALL_METHODS_ARG = ('-am', '--allMethods')   # увеличенный набор способов решения

# ключеные слова/знаки в исходном файле
BLOCK_END = '/'  # конец блока
COMMENT = '--'  # комментарий

DATA_BLOCK_KW = 'DATA'
COST_BLOCK_KW = 'COST'
ORDER_BLOCK_KW = 'ORDER'
SIZE_LINE_KW = 'SIZE'

LEFT_KW = 'L'
RIGHT_KW = 'R'
UP_KW = 'U'
DOWN_KW = 'D'
DIRS_ORDER_KWS = (UP_KW, DOWN_KW, LEFT_KW, RIGHT_KW)    # порядок следования направлений в файле (блок стоимостей)

EMPTY_CELL_KW = ('=',)  # обозначения пустой клетки

# целые числа для задания направлений
LEFT_IVAL = 1
RIGHT_IVAL = 2
UP_IVAL = 3
DOWN_IVAL = 4

intdir2str = {  # конвертация из числа в строку (intdir2str[int]=str)
    LEFT_IVAL: LEFT_KW,
    RIGHT_IVAL: RIGHT_KW,
    UP_IVAL: UP_KW,
    DOWN_IVAL: DOWN_KW
}
strdir2int = {  # конвертация из строки в число (strdir2int[str]=int)
    LEFT_KW: LEFT_IVAL,
    RIGHT_KW: RIGHT_IVAL,
    UP_KW: UP_IVAL,
    DOWN_KW: DOWN_IVAL
}
intdir2costidx = {  # индекс стоимости направления в массиве стоимостей (порядок как в файле: U D L R)
    i: DIRS_ORDER_KWS.index(s) for i, s in intdir2str.items()
}
intdir2name = {     # название направления для сообщений
    LEFT_IVAL: 'влево',
    RIGHT_IVAL: 'вправо',
    UP_IVAL: 'вверх',
    DOWN_IVAL: 'вниз'
}
# смещение (строка, столбец) свободной клетки относительно фишки, которая двигается в направлении:
# фишка может уехать вверх, только если свободная клетка прямо над ней, и т.д.
intdir2blank_offset = {
    LEFT_IVAL: (0, -1),
    RIGHT_IVAL: (0, 1),
    UP_IVAL: (-1, 0),
    DOWN_IVAL: (1, 0)
}

TILE_REWARD = 100   # вклад одной фишки на своём месте в целевую функцию F = 100 * P - Σ Cd * Nd

# предел времени решения по умолчанию, с (по часам, от запуска main.py до записи ответа): долгие способы решения
# к сроку доделывают решение сборкой, ответ - лучший из них. Ключ -t СЕКУНДЫ задаёт другой предел, -t 0 - без
# предела (тогда ответ не зависит от скорости компьютера). Если на конкурсе будет предел N минут - N * 60
TIME_LIMIT = 59 * 60

# ответ готов чуть раньше предела: после решения - проверка, запись в файл и остановка процессов (с, но не больше
# двадцатой доли предела)
TIME_LIMIT_MARGIN = 10


class parser_state(Enum):   # состояния конечного автомата парсера исходных данных
    DATA = 0,
    SIZE = 1,
    FIELD = 2,
    COST = 3,
    ORDER = 4,
    BLOCK_AWAIT = 5


EMPTY_CELL_VALUE = -1   # значение пустой клетки в массиве поля

PROGRESS_MIN_CELLS = 15   # на полях больше стольких клеток в консоль выводится ход решения
PROGRESS_TTY_PERIOD = 2   # период вывода хода решения в терминал
PROGRESS_FILE_PERIOD = 10  # период вывода в файл

TIME_LOG_KW = Fore.GREEN + '[ ВРЕМЯ]'
INFO_LOG_KW = '[ИНФОРМ]'
WARN_LOG_KW = Fore.YELLOW + '[ПРЕДУП]'
ERROR_LOG_KW = Fore.RED + '[ОШИБКА]'

ROOT = Path(__file__).resolve().parents[0]  # директория со всеми исходниками решателя


def solver_digest(str_len=None):
    """Возвращает отпечаток кода штатного решателя, одинаковый для LF и CRLF"""
    digest = hashlib.sha256(usedforsecurity=False)
    for name in SOLVER_FILES:
        digest.update(name.encode() + b'\0' + (ROOT / name).read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()[:str_len]
