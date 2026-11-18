"""Проверяет цены единственного плана, исходную оценку и повтор при отказе пула."""
import time
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import solver as sv


class MeanPlanTests(unittest.TestCase):
    """Проверяет новый режим через публичный solve с управляемыми результатами методов."""

    def test_mean_prices_and_original_scoring(self):
        """Принимает полный более дешёвый путь, считает среднее точно и сохраняет исходные цены доводки."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        direct = [[19, ud.LEFT_IVAL]]
        initial = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] + direct
        huge = 2**63 - 1
        cases = [([0, 6, 3, 1], 3), ([0, 0, 0, 1], 0), ([0, 1, 1, 1], 1),
                 ([2, 2, 7, 7], 5), ([huge, huge, huge, huge - 1], huge)]
        for prices, mean in cases:
            for retry in (False, True):
                costs = np.array(prices, dtype=np.int64)
                with self.subTest(prices=prices, retry=retry), \
                        mock.patch.multiple(sv, workers=2 if retry else 1, interrupted=False, deadline=None), \
                        mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_stop') as stop, \
                        mock.patch.object(sv, '_full_cost_proven', return_value=False), \
                        mock.patch.object(sv, '_solve_general', return_value=(initial, 'Начальный', 0)), \
                        mock.patch.object(sv, '_solve_candidates') as search, \
                        mock.patch.object(sv, '_run_candidate_plan') as repeat, \
                        mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m: m) as polish, \
                        mock.patch.object(sv, '_reverse_polish', side_effect=lambda f, c, m: m):
                    search.side_effect = [RuntimeError('Сбой пула'), [(direct, 'Основной')]] if retry else [[(direct, 'Основной')]]
                    result = sv.solve(field, costs, force=True)
                    checked = ch.check_order(field, costs, result)
                    self.assertEqual(checked.placed, field.size - 1)
                    self.assertLessEqual(checked.cost, ch.check_order(field, costs, initial).cost)
                    self.assertEqual(search.call_count, 2 if retry else 1)
                    for call in search.call_args_list:
                        np.testing.assert_array_equal(call.args[1], costs)
                        np.testing.assert_array_equal(call.kwargs['search_costs'], np.full(4, mean, dtype=np.int64))
                        self.assertEqual(set(call.kwargs), {'search_costs'})
                    repeat.assert_not_called()
                    np.testing.assert_array_equal(polish.call_args.args[1], costs)
                    self.assertEqual(stop.call_count, int(retry))
                    self.assertEqual(costs.tolist(), prices)

    def test_search_prices_depend_on_rounds_in_both_modes(self):
        """В обоих режимах поиск с очередями использует среднюю цену, а без очередей — переданные цены."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        costs = np.array([1, 9, 3, 4])
        direct = [[19, ud.LEFT_IVAL]]
        mean = [4, 4, 4, 4]
        for force, rounds, expected in ((False, True, mean), (True, True, mean),
                                        (False, False, costs), (True, False, costs)):
            with self.subTest(force=force, rounds=rounds), \
                    mock.patch.multiple(sv, workers=1, interrupted=False, deadline=None), \
                    mock.patch.object(sv, '_full_cost_proven', return_value=False), \
                    mock.patch.object(sv, '_solve_general', return_value=(direct, 'Начальный', 0)), \
                    mock.patch.object(sv, '_solve_candidates', return_value=[]) as search, \
                    mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m: m), \
                    mock.patch.object(sv, '_refine_answer', return_value=(direct, 'Начальный')):
                sv.solve(field, costs, force=force, rounds=rounds)
                np.testing.assert_array_equal(search.call_args.args[1], costs)
                np.testing.assert_array_equal(search.call_args.kwargs['search_costs'], expected)

    def test_plan_membership_keeps_original_prices(self):
        """Средние рабочие цены сохраняют состав и параметры основного плана при действующей отсечке rounds."""
        field = np.arange(1, 229).reshape(12, 19)
        field[-1, -1] = ud.EMPTY_CELL_VALUE
        costs = np.array([5, 1, 7, 2])
        average = np.full(4, 4, dtype=np.int64)
        with mock.patch.multiple(sv, _force=True, all_methods=False, deadline=time.monotonic() + 3000), \
                mock.patch.object(sv, 'gpu_ready', return_value=False), \
                mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
            pool = object()
            sv._solve_candidates(field, costs, True, True, pool)
            original_plan = run.call_args.args[2]
            sv._solve_candidates(field, costs, True, True, pool, search_costs=average)
            self.assertEqual(run.call_args.args[2], original_plan)
            np.testing.assert_array_equal(run.call_args.args[1], average)
            sv._solve_candidates(field, average, True, True, pool)
            self.assertGreater(len(run.call_args.args[2]), len(original_plan))


if __name__ == '__main__':
    unittest.main(verbosity=2)
