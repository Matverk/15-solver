"""Проверки подготовки поля полосовым проходом и выбора полной достройки."""
import unittest
from unittest.mock import patch

import numpy as np

import checker
import solver
import striproute


class StripRouteTests(unittest.TestCase):
    """Проверяет маршрут пустоты и пересчёт пути в исходных ценах."""

    def test_no_profitable_strip_at_goal(self):
        """Для готового поля лучший проход пуст при платных и бесплатных ходах."""
        field = np.array([[1, 2, 3], [4, 5, -1]])
        for costs in ((0, 0, 0, 0), (0, 6, 1, 3)):
            with self.subTest(costs=costs):
                self.assertEqual(striproute.best_strip(solver.Board(field, costs)), [])

    def test_selects_cheapest_complete_route_in_original_prices(self):
        """Две одинаковые по длине достройки имеют разные цены после воспроизведения с начала."""
        field = np.array([[1, 5, 8, 3], [6, 11, 10, 9], [4, 2, 7, -1]])
        working, original = (3, 3, 3, 3), (0, 6, 1, 3)
        with patch.multiple(solver, _force=True, deadline=None):
            path = striproute.best_strip(solver.Board(field, working))
            self.assertEqual(len(set(path)), len(path))
            variants = []
            for thirds in (1, 2, 3):
                board = solver.Board(field, working)
                for cell in path[:(len(path) * thirds + 2) // 3]:
                    self.assertIn(cell, [other for other, _ in board.nbrs[board.blank]])
                    board.step_blank(cell)
                tail = solver.construct(np.array(board.cells).reshape(field.shape), working)
                variants.append(checker.check_order(field, original, board.moves + tail))
            best = solver._strip_construct(field, working, original)
        self.assertEqual(variants[0].moves_count.sum(), variants[1].moves_count.sum())
        self.assertLess(variants[1].cost, variants[0].cost)
        result = checker.check_order(field, original, best)
        self.assertEqual(result.placed, field.size - 1)
        self.assertEqual(result.cost, min(item.cost for item in variants))
