"""Прогноз времени и полной F по проверенным запускам одного компьютера."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, log, log1p, sqrt
from statistics import median


@dataclass(frozen=True)
class Prediction:
    """Лимит CLI, полное время нового запуска, прогноз F и использованные поля. beyond - лимит длиннее
    измеренных, F продолжена по кривой опор (MachineModel._stretch)."""

    limit: int
    seconds: int
    score: int
    anchors: str
    short: bool
    beyond: bool = False


def distance(a, b):
    """Оценивает различие двух описаний по размерам, структуре беспорядка и ценам."""
    def geometry(board):
        """Возвращает масштаб, форму и относительную длину перемещения поля."""
        r, c = sorted((board['rows'], board['cols']))
        return log(r * c), log(c / r), log1p(6 * board['mean_distance'] / (r + c))

    def axes(board):
        """Возвращает доли цен направлений и число полностью бесплатных осей."""
        total = max(1, sum(board['costs']))
        return [c / total for c in board['costs']], sum(board[k] == 0 for k in ('vertical_sum', 'horizontal_sum'))

    g, h = geometry(a), geometry(b)
    p, free = axes(a)
    q, other_free = axes(b)
    return (0.65 * abs(g[0] - h[0]) + 0.75 * abs(g[1] - h[1]) + 1.4 * abs(g[2] - h[2])
            + 2.5 * abs(sqrt(a['misplaced_fraction']) - sqrt(b['misplaced_fraction']))
            + abs(sqrt(a['disorder_span']) - sqrt(b['disorder_span']))
            + 0.25 * sum(abs(x - y) for x, y in zip(p, q)) + 0.25 * abs(free - other_free))


def work_scale(board):
    """Возвращает масштаб цены для переноса разрыва до границы между похожими полями."""
    tiles = board['rows'] * board['cols'] - 1
    return max(1, board['lower_cost'], round(tiles * board['misplaced_fraction']) * max(board['costs']))


def transfer_score(source, score, target):
    """Переносит измеренную F в исходные цены и размер целевого поля через разрыв до U."""
    if not any(target['costs']) or not target['misplaced_fraction']:
        return target['upper_f']
    gap = Fraction(source['upper_f'] - score, work_scale(source)) * work_scale(target)
    return target['upper_f'] - max(0, round(gap))


class MachineModel:
    """Профиль одного ПК. Измерения прогрева и незавершённые ответы отделены от качества."""

    def __init__(self, profile):
        """Индексирует измерения профиля по расстановке и лимиту."""
        self.profile = profile
        self.cases = profile['cases']
        self.runs = {(r['case'], r['limit']): r for r in profile['runs'] if r['stage'] != 'warmup'}
        self.short = {r['case']: r for r in self.runs.values() if r['stage'] == 'short'}

    def predict(self, board, known_short=None, windows=()):
        """Возвращает доступные варианты нового запуска. known_short — проверенная F короткой попытки. windows —
        свободные окна ПК, с: на каждое, куда помещается лимит длиннее измеренных, добавляется такой вариант."""
        ranked = sorted(self.short, key=lambda k: (self.cases[k]['id'] != board['id'], distance(board, self.cases[k])))
        if not ranked:
            return []
        nearest = ranked[0]
        distances = {k: distance(board, self.cases[k]) for k in ranked}
        # Плотное 100×100 с отсечённым первым запуском нельзя объявлять быстрым по малому соседу.
        neighbors = [k for k in ranked if distances[k] <= distances[nearest] + 0.8]
        same = self.cases[nearest]['id'] == board['id']
        base_row = self.short[nearest]
        base = None
        predictions = []
        if base_row['status'] == 'ok':
            base = transfer_score(self.cases[nearest], base_row['F'], board) if known_short is None else known_short
            predictions.append(self._prediction(board, nearest, base_row, neighbors, base, nearest, True))
        elif known_short is not None:
            base = known_short
        limits = sorted({limit for (_, limit), r in self.runs.items() if r['stage'] != 'short'})
        neighborhoods = {}
        for limit in limits:
            candidates = [k for k in ranked if (k, limit) in self.runs and
                          distances[k] <= min(distances[nearest] + 1.25, 2.4)]
            if same and (nearest, limit) in self.runs:
                candidates = [nearest]
            if not candidates or self.runs[candidates[0], limit]['status'] != 'ok':
                continue
            anchor = candidates[0]
            neighborhoods[limit] = [k for k in candidates if distances[k] <= distances[anchor] + 0.8]
        # Смена состава досок между лимитами может обратить порядок медиан даже при выигрышах на каждой доске.
        samples = {limit: self._gain_fractions(limit, close) for limit, close in neighborhoods.items()}
        common = set()
        if not same and len(neighborhoods) > 1:
            common = set.intersection(*(set(group) for group in samples.values()))
        for limit, close in neighborhoods.items():
            anchor = close[0]
            row = self.runs[anchor, limit]
            used = [k for k in samples[limit] if not common or k in common]
            if base is not None and used and (self.cases[anchor]['id'] != board['id'] or known_short is not None):
                fraction = median(samples[limit][k] for k in used)
                score = base + round((board['upper_f'] - base) * fraction)
            elif base is not None and self.cases[anchor]['id'] != board['id']:
                # У оптимального короткого аналога доля улучшения не определена.
                score = base
            else:
                score = transfer_score(self.cases[anchor], row['F'], board)
            predictions.append(self._prediction(board, anchor, row, close, score, ','.join(used) or anchor, False))
        # Измеренные лимиты не длиннее 1140 с. Без продолжения кривой план не давал большим полям остаток часа
        longest = max(neighborhoods, default=None)
        if base is not None and longest is not None:
            close = neighborhoods[longest]
            used = [k for k in samples[longest] if not common or k in common]
            row = self.runs[close[0], longest]
            overrun = self._overrun(row, close)
            if used and row['verified_s'] >= 0.85 * longest:
                for window in windows:
                    # Запуск до предела: wall = лимит + перерасход, запас 2,5 % больше 2 с при окне больше 80 с
                    limit = int(window / 1.025 - overrun)
                    while limit > longest and ceil(1.025 * (limit + overrun)) > window:
                        limit -= 1
                    if limit <= longest:
                        continue
                    fraction = median(self._stretch(k, longest, samples[longest][k], limit) for k in used)
                    score = base + round((board['upper_f'] - base) * fraction)
                    predictions.append(Prediction(limit, ceil(1.025 * (limit + overrun)), min(board['upper_f'], score),
                                                  ','.join(used), False, True))
        return predictions

    def _stretch(self, key, measured, fraction, limit):
        """Продолжает долю разрыва, закрытую аналогом key за measured с, на limit с. Остаток разрыва считается
        убывающим как степень времени, показатель - по короткому и длинному замерам. На dense48 профилей четырёх
        разных ПК (60, 240, 1140 с) показатель растёт со временем, поэтому продолжение осторожно.
        Аналог, закончивший раньше предела, прибавки не получает."""
        start = self.short[key]['limit']
        if fraction >= 1 or self.runs[key, measured]['verified_s'] < 0.85 * measured or measured <= start:
            return float(fraction)
        rest = 1 - float(fraction)
        return 1 - (start / limit) ** (log(rest) / log(start / measured))

    def _gain_fractions(self, limit, keys):
        """Возвращает по каждому аналогу измеренную долю разрыва, закрытую повтором с данным лимитом."""
        samples = {}
        for key in keys:
            first, longer = self.short[key], self.runs[key, limit]
            if first['status'] == longer['status'] == 'ok':
                gap = self.cases[key]['upper_f'] - first['F']
                if gap > 0:
                    samples[key] = Fraction(max(0, longer['F'] - first['F']), gap)
        return samples

    def censored_short(self, board):
        """Возвращает испытанный короткий лимит и нижнюю оценку ожидания, когда ближайший опыт отсечён."""
        if not self.short:
            return None
        key = min(self.short, key=lambda k: (self.cases[k]['id'] != board['id'], distance(board, self.cases[k])))
        row = self.short[key]
        if row['status'] == 'timeout' and row.get('window_s', row['wall_s']) > 0:
            return row['limit'], ceil(row['wall_s']) + 2
        return None

    def _prediction(self, board, key, row, near, score, anchors, short):
        """Добавляет к времени аналога запас на наблюдавшиеся превышения мягкого предела."""
        limit = row['limit']
        overrun = self._overrun(row, near)
        source = self.cases[key]
        scale = sqrt((board['rows'] * board['cols']) / (source['rows'] * source['cols']))
        wall = row['verified_s'] * min(1.7, max(0.8, scale))
        if row['verified_s'] >= 0.85 * limit:
            wall = max(row['verified_s'], limit + overrun)
        seconds = ceil(wall + max(2, 0.025 * wall))
        return Prediction(limit, seconds, min(board['upper_f'], score), anchors, short)

    def _overrun(self, row, near):
        """Наибольшее превышение мягкого предела у аналогов near на том же этапе, что и row."""
        peers = [r for (k, _), r in self.runs.items() if k in near and r['stage'] == row['stage']]
        return max([0, *(r['wall_s'] - r['limit'] for r in peers if r['status'] in ('ok', 'timeout'))])
