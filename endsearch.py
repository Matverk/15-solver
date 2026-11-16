"""Поиск более выгодного окончания готового ORDER в обычном режиме."""

import time

import checker as ch
import defines as ud


TAIL_DEPTH = 12
TAIL_DEPTHS = (TAIL_DEPTH, 16, 22)
TAIL_REWINDS = (0, 4, 8, 16)


def improve_tail(field, costs, moves, until=None, depth=TAIL_DEPTH):
    """Возвращает лучший ORDER после замены конца moves на поле field при ценах costs.
    Проверяет до depth ходов с каждого старта. Можно остановиться после любого хода.
    until задаёт предел по time.monotonic(). При равенстве сохраняется moves.
    """
    if until is not None and time.monotonic() >= until:
        return moves
    rows, cols = field.shape
    result = ch.check_order(field, costs, moves)
    cells = result.final_field.ravel().tolist()
    blank = cells.index(ud.EMPTY_CELL_VALUE)
    prices = {d: int(costs[i]) for d, i in ud.intdir2costidx.items()}
    value = result.target
    if value == ud.TILE_REWARD * (field.size - 1):
        return moves
    best = value
    best_end = None
    path = []
    neighbours = {}
    max_gain = max(0, ud.TILE_REWARD - min(prices.values()))

    def search(z, previous, score, left):
        """Проверяет продолжения от пустой клетки z и запоминает только улучшивший хвост."""
        nonlocal best, best_end
        if score > best:
            best = score
            best_end = cut, path.copy()
        # Один сдвиг ставит на место самое большее одну фишку. Возврат сразу назад тоже не прибавит F.
        if not left or score + left * max_gain <= best:
            return
        # После проверки времени раскрывается поддерево не глубже восьми ходов.
        if left == 8 and until is not None and time.monotonic() >= until:
            raise TimeoutError
        if z not in neighbours:
            y, x = divmod(z, cols)
            neighbours[z] = [(z - dy*cols - dx, d, prices[d]) for d, (dy, dx) in ud.intdir2blank_offset.items()
                             if 0 <= y-dy < rows and 0 <= x-dx < cols]
        for q, d, fee in neighbours[z]:
            if q == previous:
                continue
            tile = cells[q]
            cells[z], cells[q] = tile, ud.EMPTY_CELL_VALUE
            path.append([tile, d])
            change = (tile == z+1) - (tile == q+1)
            search(q, z, score + ud.TILE_REWARD * change - fee, left-1)
            path.pop()
            cells[z], cells[q] = ud.EMPTY_CELL_VALUE, tile

    cut = len(moves)
    for start in sorted({max(0, cut-back) for back in TAIL_REWINDS}, reverse=True):
        if until is not None and time.monotonic() >= until:
            break
        # Один раз восстанавливаем конечное поле, затем отменяем всего до 16 ходов между точками старта.
        while cut > start:
            cut -= 1
            tile, d = moves[cut]
            dy, dx = ud.intdir2blank_offset[d]
            q = blank + dy*cols + dx
            tile = int(tile)
            value += ud.TILE_REWARD * ((tile == blank+1) - (tile == q+1)) + prices[d]
            cells[blank], cells[q] = tile, ud.EMPTY_CELL_VALUE
            blank = q
        try:
            search(blank, -1, value, depth)
        except TimeoutError:
            # Улучшивший хвост уже скопирован. Оставшиеся ветви и точки старта после срока не нужны.
            break
    if best_end is None:
        return moves
    cut, tail = best_end
    return list(moves[:cut]) + tail
