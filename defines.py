from enum import Enum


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


class parser_state(Enum):   # состояния конечного автомата парсера исходных данных
    DATA = 0,
    SIZE = 1,
    FIELD = 2,
    COST = 3,
    ORDER = 4,
    BLOCK_AWAIT = 5


EMPTY_CELL_VALUE = -1   # значение пустой клетки в массиве поля
