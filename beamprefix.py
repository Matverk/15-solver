"""Выбор дополнительного пути по истории родителей первого луча на исходном поле работника."""
from contextvars import ContextVar

import numpy as np

import defines as ud
import checker as ch


current = ContextVar('beam_prefix', default=None)
PREFIX_INDEX = -3
GOAL_INDEX = -4
BY_SCORE = 1
BY_BOUND = 2
# В uint32 биты 30–31 передают изменение оценки, 28–29 — завершающий ход, остальные — родителя и направление.
LINK_MASK = (1 << 28) - 1


def mark_edge(link, tile, source, dest, cols, mode):
    """Возвращает ссылку link с изменением оценки mode для хода фишки tile из source в dest.
    Номер tile равен индексу её целевой клетки при ширине cols. Принимает скаляры или массивы.
    Та же функция компилируется для Numba и CUDA.
    """
    if mode == BY_BOUND:
        # Когда фишка удаляется, сумма затрат и манхэттенской границы растёт на цену пары встречных ходов.
        before = abs(tile // cols - source // cols) + abs(tile % cols - source % cols)
        after = abs(tile // cols - dest // cols) + abs(tile % cols - dest % cols)
        tag = np.uint32(after > before)
    else:
        tag = np.uint32(tile == dest) + np.uint32(2) * np.uint32(tile == source)
    return np.uint32(link) | (tag << np.uint32(30))


def goal_neighbours(zob, size, cols):
    """Возвращает хеши двух предшественников цели для size клеток шириной cols. Функция zob та же, что у луча."""
    tiles = np.arange(size, dtype=np.int64)
    goal = np.bitwise_xor.reduce(zob(tiles, tiles))
    last = np.full(2, size - 1, dtype=np.int64)
    positions = np.maximum(0, last - np.array([cols, 1]))
    return goal ^ zob(positions, positions) ^ zob(last, last) ^ zob(positions, last) ^ zob(last, positions)


def mark_goal(link, code, previous, blank, size, cols, hashes):
    """Возвращает ссылку link с возможным последним ходом на поле из size клеток шириной cols.
    Сравнивает хеш узла code с hashes и проверяет текущую и предыдущую позиции пустой клетки blank и previous.
    Метка нужна до отсева потомков этого узла.
    """
    last = size - 1
    above = (blank == last - cols) & (code == hashes[0])
    left = (cols > 1) & (blank == last - 1) & (code == hashes[1])
    tag = (np.uint32(above) + np.uint32(2) * np.uint32(left)) * np.uint32(previous != last)
    return link | (tag << np.uint32(28))


def directions(parents, common, depth, index):
    """Возвращает путь до узла (depth, index) по уровням parents и общему началу common в направлениях пустой клетки."""
    path = bytearray(depth)
    path[:len(common)] = common
    for level in range(depth - 1, len(common) - 1, -1):
        edge = int(parents[level][index])
        path[level] = edge & 3
        index = edge >> 2
    return path


def moves_from(field, path):
    """Восстанавливает ORDER для пути пустой клетки path от исходной доски field."""
    cells = field.ravel().tolist()
    blank = cells.index(ud.EMPTY_CELL_VALUE)
    cols = field.shape[1]
    offsets = (-cols, cols, -1, 1)
    tile_dirs = (ud.DOWN_IVAL, ud.UP_IVAL, ud.RIGHT_IVAL, ud.LEFT_IVAL)
    moves = []
    for direction in path:
        source = blank + offsets[direction]
        tile = cells[source]
        moves.append([tile, tile_dirs[direction]])
        cells[blank], cells[source] = tile, ud.EMPTY_CELL_VALUE
        blank = source
    return moves


class BeamPrefix:
    """Хранит компактный путь одного корневого луча до локального сравнения в работнике."""

    def __init__(self, field, costs, force, mode):
        """Задаёт правило оценки mode для поля field, цен фишек costs и режима полной сборки force."""
        self.field = field
        self.costs = costs
        self.goal_hashes = np.empty(0, dtype=np.uint64)
        self.pending_goals = []
        self.goal_path = None
        self.goal_cost = None
        self.force = force
        self.mode = mode
        self.started = False
        self.path = None
        self.record = None
        self.record_value = 0
        # Номер направления в родителях относится к пустой клетке. Цена относится к встречной фишке.
        up, down, left, right = map(int, costs)
        if mode == BY_BOUND:
            changes = [0]*4 + [-up-down, -up-down, -left-right, -left-right]
        else:
            changes = [gain - fee for gain in (0, ud.TILE_REWARD, -ud.TILE_REWARD) for fee in (down, up, right, left)]
        # На обычных ценах сохраняем массив int64; в экстремальном случае сумма может не поместиться уже на первом ходе.
        self.safe_depth = int(np.iinfo(np.int64).max) // max(1, *map(abs, changes))
        dtype = np.int64 if self.safe_depth else object
        self.changes = np.array(changes, dtype=dtype)
        self.values = np.zeros(1, dtype=dtype)

    def start(self, board, levels, width):
        """Возвращает True для первого луча с исходной доски board, если levels не ограничен и width помещается в ссылку."""
        if self.started or levels is not None or board.moves or width > (1 << 26):
            return False
        if (board.rows, board.cols) != self.field.shape or not np.array_equal(board.cells, self.field.ravel()):
            return False
        if any(board.locked):
            return False
        self.started = True
        if self.force and ch.count_placed(self.field) == board.size - 2:
            last = board.size - 1
            if board.blank + board.cols == last:
                self.offer_goal(bytearray([1]))
            elif board.cols > 1 and board.blank + 1 == last:
                self.offer_goal(bytearray([3]))
        return True

    def offer_goal(self, path):
        """Переигрывает направления path и сохраняет их вместе со стоимостью, если найдена более дешёвая полная сборка."""
        result = ch.check_order(self.field, self.costs, moves_from(self.field, path))
        if result.placed == self.field.size - 1 and (self.goal_cost is None or result.cost < self.goal_cost):
            self.goal_cost, self.goal_path = int(result.cost), path

    def retain(self, encoded, kind, depth):
        """Обновляет оценки уровня depth по меткам encoded и возвращает ссылки на родителей типа kind без меток."""
        links = (encoded & np.uint32(LINK_MASK)).astype(kind, copy=False)
        if len(self.goal_hashes):
            marked = encoded & np.uint32(3 << 28)
            for index in np.flatnonzero(marked):
                self.pending_goals.append((depth, int(index), 1 if marked[index] == (1 << 28) else 3))
        change = ((encoded >> np.uint32(30)) << np.uint32(2)) | (links & 3)
        if depth > self.safe_depth and self.values.dtype != object:
            self.values = self.values.astype(object)
        self.values = self.values[links >> 2] + self.changes[change]
        if not self.force:
            index = int(self.values.argmax())
            if self.values[index] > self.record_value:
                self.record_value = int(self.values[index])
                self.record = depth, index
        return links

    def preserve(self, parents, common):
        """Сохраняет отмеченные пути по уровням parents и общему началу common перед освобождением истории."""
        for depth, index, last_step in self.pending_goals:
            path = directions(parents, common, depth, index)
            path.append(last_step)
            self.offer_goal(path)
        self.pending_goals.clear()
        if self.record is not None:
            self.path = directions(parents, common, *self.record)
            self.record = None

    def finish(self, parents, common, best):
        """Сохраняет выбранный путь из parents и common. При полной сборке исключает основной узел best на том же уровне."""
        if self.force and parents:
            indices = np.arange(len(self.values))
            if len(parents) == best[2]:
                indices = indices[indices != best[3]]
            if len(indices):
                index = int(indices[self.values[indices].argmax()])
                self.record = len(parents), index
        self.preserve(parents, common)
        self.values = None
