"""Решатель, первая версия.
1. Поле сводится к меньшему: по очереди собирается верхний ряд или левый столбец оставшейся области,
   пока она не станет не больше 2 x 3 (или 3 x 2). Фишки ведутся по самым дешёвым путям с учётом цен ходов.
2. Последний блок (не больше 6 клеток) решается полным перебором (Дейкстра): выбирается расположение
   с максимумом 100 * P - стоимость. Для нерешаемого поля так получается P = N*M - 2.
3. Из всей последовательности перемещений берётся префикс с наибольшей целевой функцией F.
4. Отдельно пробуется жадная установка только выгодных фишек (каждая дешевле 100), с нуля и после
   лучшего префикса полной сборки. На больших случайных полях полная сборка не окупается, и выигрывает этот вариант.
   В ответ идёт вариант с наибольшей F.
"""
import heapq
import defines as ud
import checker as ch

EMPTY = ud.EMPTY_CELL_VALUE

# виды шага соседней клетки: вниз, вверх, вправо, влево (смещение того, кто двигается)
STEP_DOWN, STEP_UP, STEP_RIGHT, STEP_LEFT = range(4)
# фишка едет навстречу свободной клетке: свободная вниз -> фишка вверх и т.д.
TILE_DIR_FOR_BLANK_STEP = (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL)
OPPOSITE_DIR = {ud.UP_IVAL: ud.DOWN_IVAL, ud.DOWN_IVAL: ud.UP_IVAL, ud.LEFT_IVAL: ud.RIGHT_IVAL, ud.RIGHT_IVAL: ud.LEFT_IVAL}
FINAL_BLOCK_MAX_CELLS = 6   # последний блок, который решается перебором (2 x 3, 3 x 2, 2 x 2)


class Board:
    """Поле с быстрыми операциями над списками Python. Все перемещения записываются в self.moves"""

    def __init__(self, field, costs):
        self.rows, self.cols = field.shape
        self.size = field.size
        self.cells = field.flatten().tolist()
        self.pos = [0] * self.size      # pos[k] - индекс клетки фишки k
        for idx, v in enumerate(self.cells):
            if v != EMPTY:
                self.pos[v] = idx
        self.blank = self.cells.index(EMPTY)
        self.locked = bytearray(self.size)  # 1 - клетку трогать нельзя (фишка уже собрана)
        self.moves = []                     # [фишка, направление]
        self.barrier = 0                    # ходы до этого номера не сокращаются (для отката попыток)
        self.row_of = [i // self.cols for i in range(self.size)]
        self.col_of = [i % self.cols for i in range(self.size)]
        self.nbrs = []                      # соседи клетки: (индекс, вид шага)
        for i in range(self.size):
            r, c = self.row_of[i], self.col_of[i]
            nb = []
            if r+1 < self.rows:
                nb.append((i+self.cols, STEP_DOWN))
            if r > 0:
                nb.append((i-self.cols, STEP_UP))
            if c+1 < self.cols:
                nb.append((i+1, STEP_RIGHT))
            if c > 0:
                nb.append((i-1, STEP_LEFT))
            self.nbrs.append(nb)

        cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}
        self.move_cost = cost_of            # стоимость хода фишки по направлению
        # стоимость шага свободной клетки = стоимость хода фишки, которая едет ей навстречу
        self.blank_costs = tuple(cost_of[d] for d in TILE_DIR_FOR_BLANK_STEP)
        cu, cd, cl, cr = (cost_of[d] for d in (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL))
        # оценка стоимости сдвига фишки на 1 клетку по прямой: сам ход + обход свободной клетки вокруг фишки
        self.push_costs = (cd + cl + cr + 2*cu,     # вниз: свободная клетка обходит фишку снизу наверх
                           cu + cl + cr + 2*cd,     # вверх
                           cr + cu + cd + 2*cl,     # вправо
                           cl + cu + cd + 2*cr)     # влево

        # рабочие массивы для A*, чтобы не создавать их заново
        self._stamp = 0
        self._seen = [0] * self.size
        self._g = [0] * self.size
        self._par = [0] * self.size

    # ---------------------------------------- базовые операции ----------------------------------------
    def step_blank(self, j):
        """Свободная клетка переходит в соседнюю клетку j, фишка из j едет в свободную клетку"""
        z = self.blank
        tile = self.cells[j]
        self.cells[z] = tile
        self.pos[tile] = z
        self.cells[j] = EMPTY
        self.blank = j
        if self.row_of[j] != self.row_of[z]:
            direction = ud.UP_IVAL if z < j else ud.DOWN_IVAL
        else:
            direction = ud.LEFT_IVAL if z < j else ud.RIGHT_IVAL
        if len(self.moves) > self.barrier and self.moves[-1][0] == tile and self.moves[-1][1] == OPPOSITE_DIR[direction]:
            self.moves.pop()    # фишка вернулась обратно - оба хода не нужны
        else:
            self.moves.append([tile, direction])

    def _astar(self, start, target, step_costs):
        """Самый дешёвый путь по незакреплённым клеткам от start до target (без start).
        step_costs - стоимости шага вниз, вверх, вправо, влево. Эвристика - взвешенное манхэттенское расстояние."""
        if start == target:
            return []
        c_down, c_up, c_right, c_left = step_costs
        row_of, col_of, nbrs, locked = self.row_of, self.col_of, self.nbrs, self.locked
        tr, tc = row_of[target], col_of[target]
        self._stamp += 1
        st, seen, g, par = self._stamp, self._seen, self._g, self._par

        def h(i):
            dr, dc = tr - row_of[i], tc - col_of[i]
            return (dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left)

        seen[start], g[start] = st, 0
        heap = [(h(start), 0, start)]
        while heap:
            _, neg_g, i = heapq.heappop(heap)
            gi = -neg_g
            if gi > g[i]:
                continue    # устаревшая запись
            if i == target:
                break
            for j, kind in nbrs[i]:
                if locked[j]:
                    continue
                gj = gi + step_costs[kind]
                if seen[j] != st or gj < g[j]:
                    seen[j], g[j], par[j] = st, gj, i
                    heapq.heappush(heap, (gj + h(j), -gj, j))   # при равных f сначала более глубокие
        else:
            raise RuntimeError(f'Нет пути из клетки {start} в клетку {target}')
        path = []
        i = target
        while i != start:
            path.append(i)
            i = par[i]
        path.reverse()
        return path

    def route_blank(self, target):
        """Ведёт свободную клетку в target, не трогая закреплённые клетки"""
        for j in self._astar(self.blank, target, self.blank_costs):
            self.step_blank(j)

    def move_tile(self, tile, target):
        """Ведёт фишку в клетку target, не трогая закреплённые клетки"""
        for nxt in self._astar(self.pos[tile], target, self.push_costs):
            cur = self.pos[tile]
            self.locked[cur] = 1    # свободная клетка обходит фишку, не сдвигая её
            self.route_blank(nxt)
            self.locked[cur] = 0
            self.step_blank(cur)

    def _search_tokens(self, cells, goal):
        """Дейкстра внутри небольшого набора клеток по состоянию (позиции отслеживаемых фишек, свободная клетка).
        goal - {фишка: клетка}. Остальные фишки внутри cells не важны. Применяет найденные перемещения."""
        cell_set = set(cells)
        tiles = list(goal)
        start = tuple(self.pos[t] for t in tiles) + (self.blank,)
        target = tuple(goal[t] for t in tiles)
        dist = {start: 0}
        parent = {start: None}
        heap = [(0, start)]
        while heap:
            d, state = heapq.heappop(heap)
            if d > dist[state]:
                continue
            if state[:-1] == target:
                break
            z = state[-1]
            for j, kind in self.nbrs[z]:
                if j not in cell_set:
                    continue
                nxt = tuple(z if p == j else p for p in state[:-1]) + (j,)
                nd = d + self.blank_costs[kind]
                if nd < dist.get(nxt, nd+1):
                    dist[nxt] = nd
                    parent[nxt] = state
                    heapq.heappush(heap, (nd, nxt))
        else:
            raise RuntimeError('Перебор в окне не нашёл решения')
        path = []
        while parent[state] is not None:
            path.append(state[-1])
            state = parent[state]
        for j in reversed(path):
            self.step_blank(j)

    # ---------------------------------------- сборка ----------------------------------------
    def solve_line(self, cell, length):
        """Собирает линию (ряд или столбец) края оставшейся области.
        cell(i, j) - индекс клетки: j - номер клетки вдоль линии, i - глубина внутрь области (0 - сама линия)."""
        for j in range(length-2):
            target = cell(0, j)
            self.move_tile(target+1, target)    # в клетке с индексом k должна стоять фишка k+1
            self.locked[target] = 1
        self._solve_last_two(cell, length)

    def _solve_last_two(self, cell, length):
        """Две последние фишки линии: a ставится в угол t2, b под неё, затем обе сдвигаются на места.
        Если b застряла в t1 (тупик между собранной частью и a), решает перебором в окне 3 x 3 у конца линии."""
        t1, t2 = cell(0, length-2), cell(0, length-1)
        a, b = t1+1, t2+1
        under_t1, under_t2 = cell(1, length-2), cell(1, length-1)
        if self.pos[a] != t1 or self.pos[b] != t2:
            self.move_tile(a, t2)
            self.locked[t2] = 1
            if self.blank == t1 and self.cells[under_t1] != b:
                self.step_blank(under_t1)   # выводим свободную клетку из тупика t1
            if self.pos[b] != t1 and self.blank != t1:
                self.locked[t1] = 1
                self.move_tile(b, under_t2)
                self.locked[t1] = 0
                self.locked[under_t2] = 1
                self.route_blank(t1)
                self.locked[under_t2] = 0
                self.step_blank(t2)         # a едет в t1
                self.step_blank(under_t2)   # b едет в t2
            else:   # b в тупике: перебор в окне у конца линии
                self.locked[t2] = 0
                if self.blank != t1:
                    self.locked[t1] = self.locked[t2] = 1
                    self.route_blank(under_t1)
                    self.locked[t1] = self.locked[t2] = 0
                window = [t1, t2] + [cell(i, j) for i in (1, 2) for j in range(max(0, length-3), length)]
                self._search_tokens(window, {a: t1, b: t2})
        self.locked[t1] = self.locked[t2] = 1

    def _wdist(self, a, b, step_costs):
        """Взвешенное манхэттенское расстояние от клетки a до клетки b"""
        c_down, c_up, c_right, c_left = step_costs
        dr, dc = self.row_of[b] - self.row_of[a], self.col_of[b] - self.col_of[a]
        return (dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left)

    def apply_moves(self, moves):
        """Повторяет готовые перемещения [фишка, направление]"""
        for tile, _ in moves:
            self.step_blank(self.pos[tile])     # фишка соседствует со свободной клеткой и едет в неё

    def place_cheap_tiles(self, pay_travel=True):
        """Жадно ставит на места по одной фишке, пока находятся такие, что окупаются (дешевле 100).
        Фишки на своих местах закрепляются. Каждый раз берётся фишка с наименьшей оценкой стоимости:
        подвести свободную клетку к фишке + довести фишку до места.
        pay_travel=True: подвод свободной клетки тоже должен окупиться этой фишкой.
        pay_travel=False: подвод не учитывается в окупаемости, так свободная клетка может уйти
        к дальней группе дешёвых фишек (лишний хвост потом отрежет выбор лучшего префикса).
        Если установка не окупилась или фишка застряла, попытка откатывается и фишка больше не рассматривается."""
        for i in range(self.size - 1):
            if self.cells[i] == i+1:
                self.locked[i] = 1
        min_push = min(self.push_costs)
        candidates = [t for t in range(1, self.size)
                      if not self.locked[t-1] and min_push * self._manhattan(self.pos[t], t-1) < ud.TILE_REWARD]
        while True:
            best_tile, best_est, best_travel = None, None, 0
            for t in candidates:
                if self.locked[t-1]:
                    continue
                push = self._wdist(self.pos[t], t-1, self.push_costs)
                travel = self._wdist(self.blank, self.pos[t], self.blank_costs)
                if (push + travel if pay_travel else push) >= ud.TILE_REWARD:
                    continue
                if best_est is None or push + travel < best_est:
                    best_tile, best_est, best_travel = t, push + travel, travel
            if best_tile is None:
                break
            candidates.remove(best_tile)
            saved = (self.cells[:], self.pos[:], self.blank, bytes(self.locked), len(self.moves), self.barrier)
            self.barrier = len(self.moves)
            try:
                self.move_tile(best_tile, best_tile-1)
                spent = sum(self.move_cost[d] for _, d in self.moves[saved[4]:])
                placed = True
            except RuntimeError:
                placed = False
            if placed and spent - (0 if pay_travel else best_travel) < ud.TILE_REWARD:
                for tile, _ in self.moves[saved[4]:]:   # закрепляем и те, что попали на место попутно
                    if self.pos[tile] == tile-1:
                        self.locked[tile-1] = 1
                self.barrier = saved[5]
            else:   # откат
                self.cells, self.pos, self.blank = saved[0], saved[1], saved[2]
                self.locked = bytearray(saved[3])
                del self.moves[saved[4]:]
                self.barrier = saved[5]

    def _manhattan(self, a, b):
        return abs(self.row_of[a] - self.row_of[b]) + abs(self.col_of[a] - self.col_of[b])

    def solve_final_block(self, r0, c0):
        """Перебор всех расположений последнего блока (правый нижний угол) с максимумом 100 * P - стоимость"""
        cells = [r*self.cols + c for r in range(r0, self.rows) for c in range(c0, self.cols)]
        index_of = {cell: k for k, cell in enumerate(cells)}
        start = tuple(self.cells[i] for i in cells)

        def score(state):
            return ud.TILE_REWARD * sum(1 for k, v in enumerate(state) if v == cells[k]+1)

        dist = {start: 0}
        parent = {start: None}
        best_state, best_val = start, score(start)
        heap = [(0, start)]
        while heap:
            d, state = heapq.heappop(heap)
            if d > dist[state]:
                continue
            val = score(state) - d
            if val > best_val:
                best_state, best_val = state, val
            zk = state.index(EMPTY)
            for j, kind in self.nbrs[cells[zk]]:
                jk = index_of.get(j)
                if jk is None:
                    continue
                nxt = list(state)
                nxt[zk], nxt[jk] = nxt[jk], EMPTY
                nxt = tuple(nxt)
                nd = d + self.blank_costs[kind]
                if nd < dist.get(nxt, nd+1):
                    dist[nxt] = nd
                    parent[nxt] = state
                    heapq.heappush(heap, (nd, nxt))
        path = []
        state = best_state
        while parent[state] is not None:
            path.append(cells[state.index(EMPTY)])
            state = parent[state]
        for j in reversed(path):
            self.step_blank(j)


def best_prefix(field, costs, moves):
    """Префикс последовательности перемещений с наибольшей F = 100 * P - Σ Cd * Nd (пустой тоже подходит)"""
    rows, cols = field.shape
    pos = [0] * field.size
    placed = 0
    for idx, v in enumerate(field.flatten().tolist()):
        if v != EMPTY:
            pos[v] = idx
            placed += v == idx+1
    offset = {ud.UP_IVAL: -cols, ud.DOWN_IVAL: cols, ud.LEFT_IVAL: -1, ud.RIGHT_IVAL: 1}
    cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}
    cost = 0
    best_val, best_len = ud.TILE_REWARD * placed, 0
    for k, (tile, direction) in enumerate(moves, start=1):
        src = pos[tile]
        dst = src + offset[direction]
        pos[tile] = dst
        placed += (dst == tile-1) - (src == tile-1)
        cost += cost_of[direction]
        val = ud.TILE_REWARD * placed - cost
        if val > best_val:
            best_val, best_len = val, k
    return moves[:best_len]


def solve(field, costs):
    """Возвращает ORDER - список [фишка, направление] с как можно большей целевой функцией"""
    rows, cols = field.shape
    if rows == 1 or cols == 1:  # поле-линейка: порядок фишек не меняется, выбираем только место свободной клетки
        variants = []
        for end in (0, field.size-1):
            board = Board(field, costs)
            board.route_blank(end)
            variants.append(best_prefix(field, costs, board.moves))
        return max(variants, key=lambda m: ch.check_order(field, costs, m).target)

    # варианты: полная сборка (лучший префикс), жадная установка выгодных фишек,
    # и жадная установка после лучшего префикса полной сборки
    prefix = best_prefix(field, costs, construct(field, costs))
    variants = [prefix]
    for start in ([], prefix) if prefix else ([],):
        for pay_travel in (True, False):
            board = Board(field, costs)
            board.apply_moves(start)
            board.place_cheap_tiles(pay_travel)
            variants.append(best_prefix(field, costs, board.moves))
    return max(variants, key=lambda m: ch.check_order(field, costs, m).target)


def construct(field, costs):
    """Сборка поля N x M (N, M >= 2) без обрезки. Если ходы дешевле 100 / 21 (последний блок окупается целиком),
    для решаемого поля собираются все фишки, для нерешаемого - все, кроме одной"""
    rows, cols = field.shape
    board = Board(field, costs)
    r0 = c0 = 0     # левый верхний угол ещё не собранной области
    while True:
        h, w = rows-r0, cols-c0
        if h*w <= FINAL_BLOCK_MAX_CELLS and h <= 3 and w <= 3:
            break
        if h >= w:  # собираем верхний ряд (здесь h >= 3)
            board.solve_line(lambda i, j, r0=r0, c0=c0: (r0+i)*cols + c0+j, w)
            r0 += 1
        else:       # собираем левый столбец (здесь w >= 4)
            board.solve_line(lambda i, j, r0=r0, c0=c0: (r0+j)*cols + c0+i, h)
            c0 += 1
    board.solve_final_block(r0, c0)
    return board.moves
