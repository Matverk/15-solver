"""Проверяет цены единственного плана, исходную оценку и повтор при отказе пула."""
from contextlib import redirect_stderr
import io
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
                    errors = io.StringIO()
                    with redirect_stderr(errors):
                        result = sv.solve(field, costs, force=True)
                    self.assertEqual('Параллельный поиск прерван ошибкой RuntimeError: Сбой пула' in errors.getvalue(),
                                     retry)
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

    def test_broken_pool_is_replaced_before_polish(self):
        """Пул, в котором процесс упал во время плана, заменяется новым без повтора плана: доводке достаётся рабочий
        пул, и закрывается тоже он."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        costs = np.array([0, 6, 3, 1], dtype=np.int64)
        direct = [[19, ud.LEFT_IVAL]]
        initial = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] + direct
        broken, fresh = mock.Mock(), mock.Mock()
        with mock.patch.multiple(sv, workers=2, interrupted=False, deadline=None), \
                mock.patch.object(sv, '_pool', side_effect=[broken, fresh]) as make, \
                mock.patch.object(sv, '_pool_broken', side_effect=lambda pool: pool is broken), \
                mock.patch.object(sv, '_stop') as stop, \
                mock.patch.object(sv, '_full_cost_proven', return_value=False), \
                mock.patch.object(sv, '_solve_general', return_value=(initial, 'Начальный', 0)), \
                mock.patch.object(sv, '_solve_candidates', return_value=[(direct, 'Основной')]) as search, \
                mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m, stages: m), \
                mock.patch.object(sv, '_reverse_polish', side_effect=lambda f, c, m: m):
            result = sv.solve(field, costs, force=True)
        self.assertEqual(ch.check_order(field, costs, result).placed, field.size - 1)
        search.assert_called_once()
        self.assertIs(search.call_args.args[4], broken)
        self.assertEqual(make.call_count, 2)
        stop.assert_called_once_with(broken)
        broken.shutdown.assert_not_called()
        fresh.shutdown.assert_called_once_with(cancel_futures=True)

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
        """Без доводки нескольких путей (keep=1) при разных ценах, включая нули, совпадают кортежи всех задач
        и индексы GPU в каждом режиме. Повтор лучей в исходных ценах проверяет следующий тест."""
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

    def test_original_price_beams_repeat_only_for_several_paths(self):
        """Лучевые задачи повторяются в исходных ценах в начале плана, только при разных ценах, полях до
        BEAM_MAX_CELLS клеток, доводке нескольких путей и долгом сроке; индексы пары GPU указывают на те же задачи."""
        rng = np.random.default_rng(7)
        near = np.arange(1, 21).reshape(4, 5)
        near[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        dense = rng.permutation(225).reshape(15, 15)
        dense[dense == 0] = ud.EMPTY_CELL_VALUE
        if not ch.is_solvable(dense):
            a, b = np.flatnonzero((dense == 1) | (dense == 2))
            dense.flat[a], dense.flat[b] = dense.flat[b], dense.flat[a]
        wide = np.arange(1, 229).reshape(12, 19)
        wide[-1, -3:] = [ud.EMPTY_CELL_VALUE, 226, 227]
        costs, working = np.array([2, 1, 1, 1]), np.ones(4, dtype=np.int64)

        def plan_of(field, force, prices=costs, **options):
            """Возвращает план и пару GPU _solve_candidates при штатных признаках режима."""
            settings = {'pool': object(), 'keep': 8, 'long_budget': True, 'deadline': None, **options}
            modes = sv._plan_modes(field, ch.is_solvable(field), True, force, True)
            with mock.patch.multiple(sv, _force=force, all_methods=False, deadline=settings['deadline']), \
                    mock.patch.object(sv, 'gpu_ready', return_value=True), \
                    mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
                sv._solve_candidates(field, prices, *modes[:1], True, settings['pool'], *modes[1:],
                                     search_costs=working, long_budget=settings['long_budget'], keep=settings['keep'])
            return run.call_args.args[2], run.call_args.args[5]

        for field, force in ((near, False), (near, True), (dense, True)):
            with self.subTest(shape=field.shape, force=force):
                base, base_pair = plan_of(field, force, keep=1)
                plan, pair = plan_of(field, force)
                again = [(title, 'original', (kind, param)) for title, kind, param in base
                         if kind == 'far' or kind == 'begin' and param[0] == 'beam']
                self.assertTrue(again)
                self.assertEqual(plan, again + base)
                if field is dense:
                    self.assertIsNotNone(base_pair)
                    self.assertEqual([plan[k] for k in pair], [base[k] for k in base_pair])
                for options in ({'prices': working}, {'pool': None},
                                {'deadline': time.monotonic() + 600, 'long_budget': False}):
                    self.assertEqual(plan_of(field, force, **options)[0], plan_of(field, force, **options, keep=1)[0],
                                     options)
                self.assertEqual(plan_of(field, force, deadline=time.monotonic() + 3000)[0], plan)
        self.assertEqual(plan_of(wide, False)[0], plan_of(wide, False, keep=1)[0])

    def test_original_task_searches_in_score_prices(self):
        """Задача 'original' ищет и отбирает в исходных ценах, а её название кончается ORIGINAL_PRICES_SUFFIX."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        costs, working = np.array([2, 1, 1, 1]), np.ones(4, dtype=np.int64)
        with mock.patch.object(sv, '_rank_candidates', return_value=(None, None, [])) as rank:
            sv._best_candidates(field, working, 'original', ('greedy', 3), costs)
        args = rank.call_args
        self.assertIs(args.args[1], costs)
        self.assertEqual(args.args[2:], ('greedy', 3))
        self.assertIs(args.kwargs['score_costs'], costs)
        self.assertEqual(sv._method_name('Жадная установка', 'original', ('greedy', 3)),
                         'Жадная установка (порядок 3)' + sv.ORIGINAL_PRICES_SUFFIX)
        self.assertTrue(sv._original_prices(sv._method_name('Луч', 'original', ('begin', ('beam', {})),
                                                            sv.beamprefix.GOAL_INDEX)))
        self.assertFalse(sv._original_prices(sv._method_name('Луч', 'begin', ('beam', {}))))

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
        """Набор начальных вариантов одинаков при разных ценах, а конструктор решения получает исходные.
        Жадной установки с -f среди них больше нет (удалена 11.12.2026): раньше при distance=1000 она шла 3 раза"""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        direct = [[19, ud.LEFT_IVAL]]
        for distance, attempts in ((0, 0), (1000, 0)):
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
