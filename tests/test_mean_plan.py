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
                        mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m, stages: m) as polish, \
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
                        self.assertIs(call.kwargs['long_budget'], False)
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
                    mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m, stages: m), \
                    mock.patch.object(sv, '_refine_answer', return_value=(direct, 'Начальный')):
                sv.solve(field, costs, force=force, rounds=rounds)
                np.testing.assert_array_equal(search.call_args.args[1], costs)
                np.testing.assert_array_equal(search.call_args.kwargs['search_costs'], expected)

    def test_prices_do_not_select_tasks(self):
        """При разных ценах, включая нули, совпадают кортежи всех задач и индексы GPU в каждом режиме."""
        rng = np.random.default_rng(42)
        for shape in ((4, 5), (12, 19), (48, 50), (100, 100)):
            field = rng.permutation(np.prod(shape)).reshape(shape)
            field[field == 0] = ud.EMPTY_CELL_VALUE
            solvable = shape != (4, 5)
            if ch.is_solvable(field) != solvable:
                a, b = np.flatnonzero((field == 1) | (field == 2))
                field.flat[a], field.flat[b] = field.flat[b], field.flat[a]
            for force in (False, True):
                if force and not solvable:
                    continue
                full, edge, spread, first, auto = sv._plan_modes(field, solvable, True, force, True)
                reference = None
                for prices in ((1, 1, 1, 1), (9, 9, 1, 1), (1, 1, 9, 9), (0, 6, 1, 3), (0, 0, 0, 0)):
                    costs = np.array(prices)
                    working = np.full(4, (sum(prices) + 2) // 4)
                    with self.subTest(shape=shape, force=force, prices=prices), \
                            mock.patch.multiple(sv, _force=force, all_methods=False), \
                            mock.patch.object(sv, 'gpu_ready', return_value=True), \
                            mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
                        sv._solve_candidates(field, costs, full, True, object(), edge, spread, first, auto,
                                             search_costs=working, long_budget=True)
                        _, actual, plan, _, _, pair = run.call_args.args
                        np.testing.assert_array_equal(actual, working)
                        np.testing.assert_array_equal(run.call_args.kwargs['score_costs'], costs)
                        if reference is None:
                            reference = (plan, pair)
                        self.assertEqual((plan, pair), reference)

    def test_modes_independent_of_initial_answer_and_elapsed_time(self):
        """Полный и пустой начальные ответы в исходных ценах дают один план при одном начальном лимите."""
        field = np.arange(1, 229).reshape(12, 19)
        field[-1, -3:] = [ud.EMPTY_CELL_VALUE, 226, 227]
        direct = [[226, ud.LEFT_IVAL], [227, ud.LEFT_IVAL]]
        reference = None
        for force in (False, True):
            for path, prices in ((direct, [1, 1, 1, 1]), ([], [0, 20, 3, 1])):
                with self.subTest(force=force, prices=prices), \
                        mock.patch.multiple(sv, workers=1, _force=force, deadline=time.monotonic() + 3000), \
                        mock.patch.object(sv, '_time_left', return_value=3000) as left, \
                        mock.patch.object(sv, '_solve_general') as initial, \
                        mock.patch.object(sv, '_full_cost_proven', return_value=False), \
                        mock.patch.object(sv, '_solve_candidates', return_value=[(direct, 'Кандидат')]) as search, \
                        mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m, stages: m), \
                        mock.patch.object(sv, '_refine_answer', side_effect=lambda f, c, m, name, stages: (m, name)):
                    def prepare(*args, **kwargs):
                        """Моделирует начальную сборку, которая израсходовала большую часть лимита."""
                        left.return_value = 120
                        return path, 'Начальный', 0

                    initial.side_effect = prepare
                    sv._solve(field, np.array(prices))
                    self.assertTrue(search.call_args.kwargs['long_budget'])
                    modes = search.call_args.args[2:4] + search.call_args.args[5:]
                    if path:
                        reference = modes
                    self.assertEqual(modes, reference)

    def test_initial_greedy_admission_uses_unit_steps(self):
        """Набор начальных вариантов одинаков при разных ценах, а конструктор решения получает исходные."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        direct = [[19, ud.LEFT_IVAL]]
        for distance, attempts in ((0, 0), (1000, 3)):
            for prices in ((1, 1, 1, 1), (9, 0, 4, 0)):
                costs = np.array(prices)
                with self.subTest(distance=distance, prices=prices), mock.patch.object(sv, '_force', True), \
                        mock.patch.object(sv, 'full_solve_bounds', return_value=(distance, 100)) as bounds, \
                        mock.patch.object(sv, 'construct', return_value=direct) as construct, \
                        mock.patch.object(sv, 'polish', side_effect=lambda f, c, m: m), \
                        mock.patch.object(sv, 'deep_polish', side_effect=lambda f, c, m, conf: m), \
                        mock.patch.object(sv, '_complete', return_value=direct), \
                        mock.patch.object(sv.Board, 'place_cheap_tiles') as greedy:
                    sv._solve_general(field, costs)
                    bounds.assert_called_once_with(field, sv.UNIT_COSTS)
                    np.testing.assert_array_equal(construct.call_args.args[1], costs)
                    self.assertEqual(greedy.call_count, attempts)


if __name__ == '__main__':
    unittest.main(verbosity=2)
