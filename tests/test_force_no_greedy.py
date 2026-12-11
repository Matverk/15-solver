"""С -f начальный ответ (_solve_general) - только сборка по линиям: жадной установки с достройкой до полной сборки
там больше нет (её путь ни разу не стал ответом, а главный процесс до плана она занимала 30-89 с)."""
import random
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import solver as sv


def solvable_field(rows, cols, seed):
    """Случайное решаемое поле rows x cols (семя seed). Выход - массив numpy"""
    rng = random.Random(seed)
    while True:
        cells = list(range(1, rows * cols)) + [ud.EMPTY_CELL_VALUE]
        rng.shuffle(cells)
        field = np.array(cells).reshape(rows, cols)
        if ch.is_solvable(field):
            return field


class TestForceWithoutGreedy(unittest.TestCase):
    def test_force_general_has_no_greedy(self):
        """С -f и оценкой сборки, при которой раньше шла жадная установка (огромный ROUNDS_EDGE_RATIO), она не
        вызывается, а ответ - полная сборка по линиям"""
        field, costs = solvable_field(6, 6, 11), np.array([1, 1, 1, 1])
        with mock.patch.multiple(sv, _force=True, deadline=None, ROUNDS_EDGE_RATIO=10.0 ** 9), \
                mock.patch.object(sv.Board, 'place_cheap_tiles', side_effect=AssertionError('жадная установка')):
            moves, name, _ = sv._solve_general(field, costs, details=True)
        self.assertEqual(name, 'Сборка по линиям')
        self.assertEqual(ch.check_order(field, costs, moves).placed, field.size - 1)


if __name__ == '__main__':
    unittest.main()
