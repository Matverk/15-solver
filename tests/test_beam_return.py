"""Регрессии оценки отсечённой ветви и её ограниченного повторного поиска."""
import unittest
from unittest.mock import patch

import numpy as np

import beamprefix
import checker
import solver


class TestBeamReturn(unittest.TestCase):
    """Проверяет решение о возврате на двух законных путях с разной нагрузкой по осям."""

    def test_original_prices_and_tie(self):
        """Одинаковые по длине достройки сравниваются в исходных ценах, при равенстве сохраняется основной путь."""
        field = np.array([[1, 2, 3], [4, 5, 6], [7, -1, 8]])
        work = np.ones(4, dtype=int)
        board = solver.Board(field, work)
        # Пять обходов прямоугольника возвращают на места пять фишек на его периметре.
        horizontal = (3,) + (0, 2, 2, 1, 3, 3) * 5
        vertical = (3,) + (0, 0, 2, 1, 1, 3) * 5
        regular = beamprefix.moves_from(field, horizontal)
        backup = beamprefix.moves_from(field, vertical)
        depth = 7

        def replay(trial, *, levels, divert):
            """Выдаёт заданный путь и проверяет глубину возврата и размер отсечённой группы."""
            self.assertEqual(divert, (depth, solver.RETURN_GROUP))
            self.assertEqual(levels, depth + solver.BEAM_STALL)
            trial.apply_moves(backup)
            return levels

        for prices, sign in (((1, 1, 9, 9), 1), ((9, 9, 1, 1), -1), ((1, 1, 1, 1), 0)):
            with self.subTest(prices=prices):
                original = np.array(prices)
                first, second = (checker.check_order(field, original, p) for p in (regular, backup))
                self.assertEqual((first.placed, second.placed), (8, 8))
                self.assertEqual(np.sign(second.target - first.target), sign)
                return_search = solver._BeamReturn(work, original)
                with patch.multiple(solver, _force=True, deadline=None, interrupted=False), \
                        patch.object(solver, 'beam', side_effect=replay), \
                        patch.object(solver, '_complete', wraps=solver._complete) as complete:
                    found = return_search.alternative(board, horizontal, depth, {})
                self.assertTrue(return_search.attempted)
                self.assertEqual(found, backup if sign > 0 else None)
                self.assertEqual(complete.call_count, 2)
                self.assertTrue(all(call.args[1] is work for call in complete.call_args_list))
                self.assertEqual(board.moves, [])

    def test_replay_ends_before_return(self):
        """Короткий повтор расходует одну попытку и останавливается до сравнения достроек."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        costs = np.ones(4, dtype=int)
        board = solver.Board(field, costs)
        return_search = solver._BeamReturn(costs, costs)
        with patch.object(solver, 'beam', return_value=2), patch.object(solver, '_complete') as complete:
            found = return_search.alternative(board, (3,), 3, {})
        self.assertIsNone(found)
        self.assertTrue(return_search.attempted)
        complete.assert_not_called()
