from enum import Enum
try:
    from colorama import Fore
except ImportError:     # без colorama вывод просто без цвета
    class Fore:
        GREEN = YELLOW = RED = ''

DEFAULT_OUT_FNAME_SUFFIX = '_SOLVED.txt'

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

EMPTY_CELL_KW = '='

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


class parser_state(Enum):   # состояния конечного автомата парсера исходных данных
    DATA = 0,
    SIZE = 1,
    FIELD = 2,
    COST = 3,
    ORDER = 4,
    BLOCK_AWAIT = 5


EMPTY_CELL_VALUE = -1   # значение пустой клетки в массиве поля

PROGRESS_MIN_CELLS = 500   # на полях больше стольких клеток в консоль выводится ход решения
PROGRESS_TTY_PERIOD = 2   # период вывода хода решения в терминал
PROGRESS_FILE_PERIOD = 10  # период вывода в файл

TIME_LOG_KW = Fore.GREEN + '[ ВРЕМЯ]'
INFO_LOG_KW = '[ИНФОРМ]'
WARN_LOG_KW = Fore.YELLOW + '[ПРЕДУП]'
ERROR_LOG_KW = Fore.RED + '[ОШИБКА]'
