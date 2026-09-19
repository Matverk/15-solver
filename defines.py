from enum import Enum


BLOCK_END = '/'
COMMENT = '--'

DATA_BLOCK_KW = 'DATA'
COST_BLOCK_KW = 'COST'
ORDER_BLOCK_KW = 'ORDER'
SIZE_LINE_KW = 'SIZE'


LEFT_KW = 'L'
RIGHT_KW = 'R'
UP_KW = 'U'
DOWN_KW = 'D'
DIRS_ORDER = (UP_KW, DOWN_KW, LEFT_KW, RIGHT_KW)

EMPTY_CELL_KW = '='


class parser_state(Enum):
    DATA = 0,
    SIZE = 1,
    FIELD = 2,
    COST = 3,
    ORDER = 4,
    BLOCK_AWAIT = 5


EMPTY_CELL_VALUE = -1
