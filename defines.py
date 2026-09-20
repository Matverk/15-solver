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

# целые значения для задания направлений
LEFT_IVAL = 1
RIGHT_IVAL = 2
UP_IVAL = 3
DOWN_IVAL = 4


class parser_state(Enum):   # состояния конечного автомата парсера исходных данных
    DATA = 0,
    SIZE = 1,
    FIELD = 2,
    COST = 3,
    ORDER = 4,
    BLOCK_AWAIT = 5


EMPTY_CELL_VALUE = -1   # значение пустой клетки в массиве поля
