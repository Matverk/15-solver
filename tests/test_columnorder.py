"""Проверки восстановления ходов и стоимости поиска по порядку фишек в столбцах."""

import unittest

import numpy as np

import checker
import columnorder
import defines as ud


class ColumnOrderTests(unittest.TestCase):
    """Покрывает сокращение реального хвоста, ориентацию цен и остановку внутри осевого отрезка."""

    def test_shortens_measured_ending(self):
        """Воспроизводит последние 24 хода поля in20 в соответствующем прямоугольнике 4×5."""
        text = '8R 13R 12D 7R 6D 1L 2L 3U 9L 10L 15U 14U 19R 18R 13D 8L 14L 15D 10R 9R 8U 13U 18L 19L'
        order = [[int(s[:-1]), ud.strdir2int[s[-1]]] for s in text.split()]
        opposite = {'L': 'R', 'R': 'L', 'U': 'D', 'D': 'U'}
        undo = [[tile, ud.strdir2int[opposite[ud.intdir2str[d]]]] for tile, d in reversed(order)]
        goal = np.arange(1, 21).reshape(4, 5)
        goal[-1, -1] = ud.EMPTY_CELL_VALUE
        field, _ = checker.apply_order(goal, undo)
        costs = (1, 1, 1, 1)
        for force in (True, False):
            with self.subTest(force=force):
                answer = columnorder.improve_tail(field, costs, order, force)
                result = checker.check_order(field, costs, answer)
                self.assertEqual(result.placed, 19)
                self.assertLessEqual(result.cost, 22)

    def test_stopping_on_the_same_axis(self):
        """Даже при одном состоянии поиск должен рассмотреть платную или бесплатную последнюю подводку."""
        for field, prices, tile, direction, expected in (
            ([[2, 1, -1], [4, 5, 3]], (0, 0, 500, 600), 3, 'U', 300),
            ([[2, 1, -1], [4, 5, 3]], (3, 0, 500, 600), 3, 'U', 297),
            ([[3, 2], [1, 4], [-1, 5]], (500, 600, 3, 0), 5, 'L', 297),
        ):
            with self.subTest(prices=prices):
                field = np.array(field)
                tail = columnorder.search_tail(field, prices, False, 17, -float('inf'), state_limit=1)
                self.assertEqual(tail.moves, [[tile, ud.strdir2int[direction]]])
                self.assertEqual(tail.states, 1)
                self.assertEqual(tail.value, expected - 17)
                self.assertEqual(checker.check_order(field, prices, tail.moves).target, expected)

    def test_reports_placed_for_the_returned_path(self):
        """Окончание может завершить сборку или отказаться от дорогого хода. При пропуске P известно после повтора."""
        field = np.array([[1, 2, 3], [4, ud.EMPTY_CELL_VALUE, 5]])
        full = [[5, ud.LEFT_IVAL]]
        for moves, fees, force, expected in (([], (1, 1, 1, 1), False, full),
                                             (full, (1, 1, 200, 1), False, []),
                                             (full, (1, 1, 1, 1), True, full),
                                             ([], (1, 1, 1, 1), True, [])):
            with self.subTest(moves=moves, fees=fees, force=force):
                stats = columnorder.TailStats()
                result = columnorder.improve_tail(field, fees, moves, force, stats=stats)
                self.assertEqual(result, expected)
                self.assertEqual(stats.placed, checker.check_order(field, fees, result).placed)
        self.assertIs(columnorder.improve_tail(field, fees, full, True, until=0, stats=stats), full)
        self.assertIsNone(stats.placed)

    def test_preserves_incumbent_and_expensive_cost(self):
        """Равенство и истёкший срок сохраняют исходный объект, стоимость может превысить int64."""
        field = np.array([[1, -1, 2], [4, 5, 3]])
        full = [[2, ud.LEFT_IVAL], [3, ud.UP_IVAL]]
        costs = (2**62,) * 4
        result = columnorder.search_tail(field, costs, True, 1, -float('inf'))
        self.assertEqual(result.value, 500 - 2**63 - 1)
        self.assertEqual(checker.check_order(field, costs, result.moves).cost, 2**63)
        self.assertIs(columnorder.improve_tail(field, costs, full, True), full)
        empty = []
        self.assertIs(columnorder.improve_tail(field, costs, empty, False), empty)
        self.assertIs(columnorder.improve_tail(field, costs, full, True, until=0), full)
