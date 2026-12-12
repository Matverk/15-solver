"""Извлекает признаки цен и исходной доски без решения поля и пробных поисков."""
from bisect import bisect_left
from math import log1p


def conflicts(sequence):
    """Возвращает число фишек вне наибольшей возрастающей подпоследовательности одной линии."""
    tails = []
    for value in sequence:
        index = bisect_left(tails, value)
        if index == len(tails):
            tails.append(value)
        else:
            tails[index] = value
    return len(sequence) - len(tails)


def features(field, costs):
    """Возвращает числовые признаки доски и цен U/D/L/R; не вызывает решатель и не строит пути.

    Признаки осей ориентированы по дорогой оси, чтобы транспонирование поля и цен сохраняло смысл правила.
    """
    rows, cols = map(int, field.shape)
    up, down, left, right = map(int, costs)
    if min(up, down, left, right) < 0:
        raise ValueError('Цены должны быть неотрицательными')
    vertical, horizontal = up + down, left + right
    md_v = md_h = wrong = need_v = need_h = 0
    r_min, c_min, r_max, c_max = rows, cols, -1, -1
    row_home = [[] for _ in range(rows)]
    col_home = [[] for _ in range(cols)]
    for position, value in enumerate(field.flat):
        tile = int(value)
        if tile <= 0:
            continue
        row, col = divmod(position, cols)
        goal_row, goal_col = divmod(tile - 1, cols)
        dr, dc = abs(row - goal_row), abs(col - goal_col)
        md_v += dr
        md_h += dc
        need_v += dr != 0
        need_h += dc != 0
        if dr or dc:
            wrong += 1
            r_min, c_min = min(r_min, row, goal_row), min(c_min, col, goal_col)
            r_max, c_max = max(r_max, row, goal_row), max(c_max, col, goal_col)
        if row == goal_row:
            row_home[row].append(goal_col)
        if col == goal_col:
            col_home[col].append(goal_row)
    extra_v = sum(conflicts(line) for line in row_home)
    extra_h = sum(conflicts(line) for line in col_home)
    expensive_h = horizontal >= vertical
    expensive, cheap = max(vertical, horizontal), min(vertical, horizontal)
    md_e, md_c = (md_h, md_v) if expensive_h else (md_v, md_h)
    conflicts_e, conflicts_c = (extra_h, extra_v) if expensive_h else (extra_v, extra_h)
    need_e, need_c = (need_h, need_v) if expensive_h else (need_v, need_h)
    side_e, side_c = (cols, rows) if expensive_h else (rows, cols)
    span_v, span_h = ((r_max - r_min + 1, c_max - c_min + 1) if wrong else (0, 0))
    span_e, span_c = (span_h, span_v) if expensive_h else (span_v, span_h)
    count = max(1, rows * cols - 1)
    total_md = md_v + md_h
    return dict(
        axis_ratio=expensive / cheap if cheap else (float('inf') if expensive else 1.0),
        log_axis_ratio=log1p(expensive) - log1p(cheap),
        axis_contrast=(expensive - cheap) / max(1, expensive + cheap),
        cheap_axis_free=int(cheap == 0 and expensive != 0),
        equal_axis_sums=int(vertical == horizontal),
        log_cells=log1p(rows * cols), short_side=min(rows, cols),
        aspect=side_e / max(1, side_c),
        misplaced_fraction=wrong / count,
        mean_distance=total_md / count,
        expensive_md_share=md_e / max(1, total_md),
        expensive_need_share=need_e / max(1, need_e + need_c),
        expensive_distance=md_e / max(1, count * (side_e - 1)),
        cheap_distance=md_c / max(1, count * (side_c - 1)),
        expensive_conflicts=conflicts_e / count,
        cheap_conflicts=conflicts_c / count,
        conflict_share=conflicts_e / max(1, conflicts_e + conflicts_c),
        disorder_span=span_e * span_c / (rows * cols),
        disorder_aspect=span_e / max(1, span_c),
        vertical_sum=vertical, horizontal_sum=horizontal,
        md_vertical=md_v, md_horizontal=md_h,
        row_conflicts=extra_v, column_conflicts=extra_h,
    )
