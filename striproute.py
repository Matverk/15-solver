"""Полосовой проход пустой клетки для подготовки плотного поля."""


def _orientation(board, vertical, direction):
    """Для доски board возвращает (выигрыш, клетки пути) при движении по слоям оси vertical со знаком direction."""
    height, width = (board.rows, board.cols) if vertical else (board.cols, board.rows)
    across, along = (1, board.cols) if vertical else (board.cols, 1)
    layer_coords, lane_coords = (board.row_of, board.col_of) if vertical else (board.col_of, board.row_of)
    layer_weight, lane_weight = (board.step_lb_v, board.step_lb_h) if vertical else (board.step_lb_h, board.step_lb_v)
    layer_step = (0 if direction == 1 else 1) if vertical else (2 if direction == 1 else 3)
    right_step, left_step = (2, 3) if vertical else (0, 1)
    start_layer = layer_coords[board.blank]
    layers = range(start_layer, height if direction == 1 else -1, direction)
    parents = []
    previous = [None] * width
    best = 0
    best_row, best_col = 0, lane_coords[board.blank]
    for row, layer in enumerate(layers):
        cells = range(layer * along, layer * along + width * across, across)
        base = [None] * width
        if row == 0:
            base[lane_coords[board.blank]] = 0
        else:
            for col, cell in enumerate(cells):
                goal = board.cells[cell] - 1
                toward = (layer - layer_coords[goal]) * direction > 0
                gain = layer_weight if toward else -layer_weight
                base[col] = previous[col] + gain - board.blank_costs[layer_step]

        # Оба просмотра начинаются с входа в слой. Разворот в середине строки
        # повторно сдвинул бы фишку и нарушил бы расчёт выигрыша по исходной доске.
        scores = base.copy()
        entry = list(range(width))
        for sign, step in ((1, right_step), (-1, left_step)):
            running = None
            for col in (range(width) if sign == 1 else reversed(range(width))):
                if running is not None:
                    goal = board.cells[cells[col]] - 1
                    toward = (col - lane_coords[goal]) * sign > 0
                    running += (lane_weight if toward else -lane_weight) - board.blank_costs[step]
                if base[col] is not None and (running is None or base[col] >= running):
                    running, source = base[col], col
                if running is not None and (scores[col] is None or running > scores[col]):
                    scores[col], entry[col] = running, source
        parents.append(entry)
        for col, score in enumerate(scores):
            if score > best:
                best, best_row, best_col = score, row, col
        previous = scores

    path = []
    col = best_col
    for row in range(best_row, -1, -1):
        origin = parents[row][col]
        layer = layers[row]
        delta = 1 if origin > col else -1
        path.extend(layer * along + pos * across for pos in range(col, origin, delta))
        if row:
            path.append(layer * along + origin * across)
        col = origin
    path.reverse()
    return best, path


def best_strip(board):
    """Возвращает клетки лучшего из четырёх полосовых проходов; начальная пустая клетка в путь не входит."""
    score, path = 0, []
    for vertical in (True, False):
        for direction in (1, -1):
            candidate_score, candidate = _orientation(board, vertical, direction)
            if candidate_score > score:
                score, path = candidate_score, candidate
    return path
