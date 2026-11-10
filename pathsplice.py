"""Склейка участков полных путей одного работника через один или два хода фишек."""
from functools import cache
from hashlib import blake2b
import time

import numpy as np

import checker as ch
import defines as ud


# Пределы проверены на полях от 4×18 до 100×100. Длинные пути остаются у штатного отбора.
MAX_PATHS = 3
MAX_MOVES = 8000
MIN_SECONDS = 3.0
SPLICE_INDEX = -1  # обычные варианты rounds нумеруются с нуля
SHORTCUT_INDEX = -2
_HASH_MASK = (1 << 128) - 1


def _find_join(field, costs, routes, until):
    """Ищет среди пар (ходы, стоимость) более дешёвый стык до срока until по монотонным часам.
    Возвращает стоимость и границы двух путей со вставленными ходами либо None.
    """
    rows, cols = field.shape
    flat = field.ravel()
    start = int(np.flatnonzero(flat == ud.EMPTY_CELL_VALUE)[0])
    prices = {d: int(costs[idx]) for d, idx in ud.intdir2costidx.items()}
    offsets = {d: dy * cols + dx for d, (dy, dx) in ud.intdir2blank_offset.items()}

    @cache
    def weight(pos):
        """Возвращает вес посещённой клетки для обновления хеша одним перемещением."""
        return int.from_bytes(blake2b(pos.to_bytes(8, 'little'), digest_size=16).digest(), 'little')

    @cache
    def neighbours(blank):
        """Для свободной клетки возвращает соседей, направления их фишек и изменения веса позиции."""
        row, col = divmod(blank, cols)
        return [(blank - offsets[d], d, weight(blank) - weight(blank - offsets[d]))
                for d, (dy, dx) in ud.intdir2blank_offset.items()
                if 0 <= row - dy < rows and 0 <= col - dx < cols]

    def states(moves, changed=None):
        """Выдаёт хеш, свободную клетку и цену каждого префикса, при запросе обновляет затронутые клетки."""
        blank, key, paid = start, 0, 0
        yield key, blank, paid
        for tile, direction in moves:
            tile = int(tile)
            source = blank - offsets[direction]
            # У всех путей одна исходная расстановка. Для сравнения достаточно изменения её хеша.
            key = (key + tile * (weight(blank) - weight(source))) & _HASH_MASK
            if changed is not None:
                changed[blank], changed[source] = tile, ud.EMPTY_CELL_VALUE
            blank = source
            paid += prices[direction]
            yield key, blank, paid

    # При равной цене сохраняем исходный путь, затем прежний стык разных путей, затем более короткую вставку.
    best = (routes[0][1], False, 0)
    witness = None
    for a, (prefix, _) in enumerate(routes):
        tails = {}
        for b, (suffix, cost) in enumerate(routes):
            for j, (key, _, paid) in enumerate(states(suffix)):
                left = cost - paid
                old = tails.get(key)
                # Собственный остаток нужен здесь, пока работник ещё хранит проигравшие пути.
                # При равной цене сохраняем стык разных путей и последнее посещение выбранного пути.
                if old is None or left < old[0] or (left == old[0] and old[1] in (a, b)):
                    tails[key] = (left, b, j)
            if time.monotonic() >= until:
                return None

        changed = {}
        for i, (key, blank, paid) in enumerate(states(prefix, changed)):
            if i % 128 == 0 and time.monotonic() >= until:
                return None
            if paid > best[0]:
                continue
            for cell, direction, delta in neighbours(blank):
                tile = int(changed.get(cell, flat[cell]))
                first_key = (key + tile * delta) & _HASH_MASK
                first_cost = paid + prices[direction]
                tail = tails.get(first_key)
                if tail is not None:
                    rank = (first_cost + tail[0], a == tail[1], 1)
                    if rank < best:
                        best = rank
                        witness = (a, i, [[tile, direction]], tail[1], tail[2])
                if first_cost > best[0] or (first_cost == best[0] and not best[1]):
                    continue
                for other, second, second_delta in neighbours(cell):
                    if other == blank:  # немедленный обратный ход возвращает исходную расстановку
                        continue
                    tile2 = int(changed.get(other, flat[other]))
                    tail = tails.get((first_key + tile2 * second_delta) & _HASH_MASK)
                    if tail is not None:
                        rank = (first_cost + prices[second] + tail[0], a == tail[1], 2)
                        if rank < best:
                            best = rank
                            witness = (a, i, [[tile, direction], [tile2, second]], tail[1], tail[2])
    return (best[0], witness) if witness is not None else None


def best_splice(field, costs, found, values, winner, deadline, reserve):
    """Для поля и цен сравнивает до трёх разных полных путей из found по их оценкам (индекс, F).
    Возвращает (ходы, F, индекс способа) только при выигрыше у winner. Учитывает срок deadline и запас reserve на доводку.
    """
    if len(values) < 2 or len(found[winner]) > MAX_MOVES or min(costs) < 0:
        return None
    if deadline is not None and deadline - time.monotonic() < max(MIN_SECONDS, reserve):
        return None
    reward = ud.TILE_REWARD * (field.size - 1)
    routes, seen = [], set()
    for index, value in sorted(values, key=lambda item: item[1], reverse=True):
        moves = found[index]
        if value == -float('inf') or len(moves) > MAX_MOVES:
            continue
        # При общей исходной доске последовательность направлений однозначно задаёт путь.
        directions = bytes(int(d) for _, d in moves)
        if directions not in seen:
            routes.append((moves, reward - value))
            seen.add(directions)
            if len(routes) == MAX_PATHS:
                break
    if len(routes) < 2 or routes[0][1] <= 0:
        return None

    until = float('inf') if deadline is None else deadline - reserve
    result = _find_join(field, costs, routes, until)
    if result is None or time.monotonic() >= until:
        return None
    cost, (a, stop, extra, b, start) = result
    prefix = np.asarray(routes[a][0]).reshape(-1, 2)
    suffix = np.asarray(routes[b][0]).reshape(-1, 2)
    head = np.concatenate((prefix[:stop], extra))
    # Хеш отбирает место для стыка. Только равенство всех клеток позволяет продолжить выбранным остатком.
    if not np.array_equal(ch.apply_order(field, head)[0], ch.apply_order(field, suffix[:start])[0]):
        return None
    moves = np.concatenate((head, suffix[start:])).tolist()
    checked = ch.check_order(field, costs, moves)
    if checked.placed == field.size - 1 and checked.cost == cost:
        return moves, checked.target, SHORTCUT_INDEX if a == b else SPLICE_INDEX
    return None
