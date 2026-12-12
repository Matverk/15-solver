"""Проверяет выбор без поиска, арифметику цен и защиту обучения от смешивания полей."""
import ast
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.price_policy import predict as policy
from tools.price_policy.field_features import features
from tools.price_policy.fit import fit, weight_rows
from tools.price_policy.predict import select, select_features, working_prices


class PolicyTests(unittest.TestCase):
    """Проверяет существенные свойства автономного дешёвого выбора, включая крайние цены."""

    def test_prices_keep_axis_sums_or_round_mean_without_overflow(self):
        """Осевая замена сохраняет стоимость пар ходов; средняя округляется вверх на половине."""
        huge = 2**63 - 1
        for costs in ((1, 2, 700, 500), (0, 6, 1, 3), (huge, huge, huge, huge), (0, 0, 0, 1)):
            axis, mean = working_prices(costs, 'X'), working_prices(costs, 'M')
            self.assertEqual(axis[0] + axis[1], costs[0] + costs[1])
            self.assertEqual(axis[2] + axis[3], costs[2] + costs[3])
            self.assertEqual(mean, ((sum(costs) + 2) // 4,) * 4)
        self.assertEqual(working_prices((1, 2, 700, 500), 'M'), (301,) * 4)
        self.assertEqual(working_prices((1, 2, 700, 500), 'X'), (1, 2, 600, 600))
        with self.assertRaises(ValueError):
            working_prices((-1, 0, 0, 1), 'X')
        with self.assertRaises(ValueError):
            working_prices((1, 1, 1, 1), 'другой')

    def test_inference_needs_neither_solver_nor_files_with_explicit_model(self):
        """Готовая модель выбирает по доске в памяти, не меняя её и не открывая файлы."""
        field = np.array([[3, 1, 8, 7], [10, 4, -1, 6], [2, 9, 5, 11]])
        original = field.copy()
        model = dict(tree=dict(feature='axis_ratio', threshold=10,
                               le=dict(mode='M', groups=10), gt=dict(mode='X', groups=3)))
        with mock.patch('builtins.open', side_effect=AssertionError('Чтение файлов запрещено')):
            self.assertEqual(select(field, (1, 2, 700, 500), model)['mode'], 'X')
            self.assertEqual(select(field, (1, 2, 7, 5), model)['mode'], 'M')
            self.assertEqual(select(field, (0, 0, 7, 5), model)['mode'], 'X')
            self.assertEqual(select(field, (0, 6, 1, 5), model)['mode'], 'M')
            self.assertEqual(select(field, (0, 0, 0, 0), model)['mode'], 'M')
        np.testing.assert_array_equal(field, original)
        for name in ('predict.py', 'field_features.py'):
            tree = ast.parse(Path(policy.__file__).with_name(name).read_text('utf8'))
            imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            self.assertFalse(set(imports) & {'solver', 'main', 'subprocess', 'multiprocessing'})

    def test_equivalent_scales_and_transposition_choose_same_mode(self):
        """Дерево использует безразмерное отношение осей и каноническую геометрию дорогой оси."""
        field = np.array([[3, 1, 8, 7], [10, 4, -1, 6], [2, 9, 5, 11]])
        transposed = np.empty(field.T.shape, dtype=np.int64)
        for (row, col), value in np.ndenumerate(field):
            transposed[col, row] = -1 if value == -1 else ((int(value) - 1) % 4) * 3 + (int(value) - 1) // 4 + 1
        model = dict(tree=dict(feature='expensive_md_share', threshold=.5,
                               le=dict(mode='M', groups=3), gt=dict(mode='X', groups=3)))
        costs = np.array([13, 2, 0, 5])
        expected = select(field, costs, model)['mode']
        self.assertEqual(expected, select(field, costs * 100, model)['mode'])
        self.assertEqual(expected, select(transposed, costs[[2, 3, 0, 1]], model)['mode'])

    def test_group_weight_does_not_multiply_repriced_board_influence(self):
        """Три набора цен одного поля имеют тот же суммарный вес, что одно другое поле."""
        rows = weight_rows([dict(group='a'), dict(group='a'), dict(group='a'), dict(group='b')])
        self.assertAlmostEqual(sum(row['weight'] for row in rows if row['group'] == 'a'), 1)
        self.assertEqual(rows[-1]['weight'], 1)

    def test_tree_cannot_memorize_a_single_losing_board(self):
        """Минимум три разных поля в каждом листе запрещает исключение только для одного примера."""
        base = features(np.array([[1, 2], [-1, 3]]), (1, 2, 7, 5))
        rows = [dict(name=str(i), group=str(i), features=dict(base, mean_distance=float(i)),
                     costs=dict(M=100, X=110), losses=dict(M=0, X=.1)) for i in range(7)]
        rows[-1].update(costs=dict(M=110, X=100), losses=dict(M=.1, X=0))
        model = fit(rows, dict(depth=2, min_groups=3))
        self.assertNotIn('feature', model['tree'])
        self.assertEqual(select_features(rows[-1]['features'], model)['mode'], 'M')


if __name__ == '__main__':
    unittest.main(verbosity=2)
