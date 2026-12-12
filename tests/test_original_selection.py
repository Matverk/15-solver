"""Проверяет раздельные цены поиска и отбора на допустимых полных путях, включая spawn."""
import os
import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import solver as sv


def fixture():
    """Возвращает доску, цены и два полных пути: короткий дорогой и длинный дешёвый."""
    field = np.arange(1, 13).reshape(3, 4)
    field[-1, -2:] = ud.EMPTY_CELL_VALUE, 11
    original = np.array([9, 9, 1, 1], dtype=np.int64)
    average = np.full(4, 5, dtype=np.int64)
    direct = [[11, ud.LEFT_IVAL]]
    short = direct + [[8, ud.DOWN_IVAL], [8, ud.UP_IVAL]]
    cheap = direct + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]] * 2
    return field, original, average, short, cheap


def initialize_worker():
    """Включает полную сборку в отдельном процессе без прогрева ускорителя."""
    sv._quiet(False, True)
    sv.FAST_POLISH = False


def worker_selection(field, average, original, short, cheap):
    """Пропускает оба массива цен через настоящую задачу spawn и возвращает её результат."""
    with mock.patch.object(sv, '_candidates', return_value=[short, cheap]):
        result = sv._task(None, 0.0, sv.FIRST_START_SHARE, sv._best_candidates,
                          field, average, 'finish', None, original)
    return os.getpid(), result


class OriginalSelectionTests(unittest.TestCase):
    """Проверяет изменение победителя без изменения цен построения маршрута."""

    def setUp(self):
        """Изолирует настройки и проверяет допустимость путей используемой фикстуры."""
        state = mock.patch.multiple(sv, _force=True, deadline=None, reserve=0.0,
                                    interrupted=False, progress=None, workers=1, GPU_BEAM=False)
        state.start()
        self.addCleanup(state.stop)
        self.field, self.original, self.average, self.short, self.cheap = fixture()
        for path in (self.short, self.cheap):
            self.assertEqual(ch.check_order(self.field, self.original, path).placed, 11)

    def test_original_score_keeps_longer_cheaper_full_candidate(self):
        """Средняя цена предпочитает три хода за 19, исходная — пять ходов за 5."""
        variants = [None, [], self.short, self.cheap]
        with mock.patch.object(sv, '_candidates', return_value=variants) as generate:
            old = sv._best_candidates(self.field, self.average, 'finish', None)
            new = sv._best_candidates(self.field, self.average, 'finish', None, self.original)
        self.assertIs(old[0], self.short)
        self.assertIs(new[0], self.cheap)
        self.assertEqual(new[1:], (3, [(1, -float('inf')), (2, 1081), (3, 1095)]))
        for call in generate.call_args_list:
            np.testing.assert_array_equal(call.args[1], self.average)
        self.assertEqual(self.original.tolist(), [9, 9, 1, 1])

    def test_original_score_selects_between_methods_and_uses_stable_ties(self):
        """Родитель сравнивает исходные оценки работников и сохраняет первый метод при равенстве."""
        plan = [('Короткий', 'finish', self.short), ('Дешёвый', 'finish', self.cheap),
                ('Равный дешёвому', 'finish', self.cheap)]
        generated = []

        def generate(field, prices, kind, param):
            """Передаёт готовый путь без доводки, сохраняя полученные поисковые цены."""
            generated.append(prices.copy())
            return [param]

        scores = []
        with mock.patch.object(sv, '_candidates', side_effect=generate):
            old = sv._run_candidate_plan(self.field, self.average, plan, None)
            new = sv._run_candidate_plan(self.field, self.average, plan, None,
                                         scores=scores, score_costs=self.original)
        self.assertEqual(old, [(self.short, 'Короткий')])
        self.assertEqual(new, [(self.cheap, 'Дешёвый')])
        self.assertCountEqual(scores, [(1081, 'Короткий'), (1095, 'Дешёвый'), (1095, 'Равный дешёвому')])
        self.assertTrue(all(np.array_equal(prices, self.average) for prices in generated))

    def test_splice_search_keeps_mean_ranking_then_result_is_rescored(self):
        """Средние оценки и прежний победитель идут в склейку; её готовый путь оценивается исходными ценами."""
        longer = self.cheap + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]
        for variants, joined in (([self.short, self.cheap], None),
                                 ([self.cheap, longer], (self.short, 1085, sv.pathsplice.SPLICE_INDEX))):
            with self.subTest(joined=joined is not None), \
                    mock.patch.object(sv, '_candidates', return_value=variants), \
                    mock.patch.object(sv.pathsplice, 'best_splice', return_value=joined) as splice:
                result = sv._rank_candidates(self.field, self.average, 'rounds', None, self.original)
            self.assertIs(result[0], self.cheap)
            np.testing.assert_array_equal(splice.call_args.args[1], self.average)
            self.assertEqual(splice.call_args.args[3], [(i, sv._score(self.field, self.average, path))
                                                       for i, path in enumerate(variants)])
            self.assertEqual(splice.call_args.args[4], 0)
            if joined is not None:
                self.assertEqual(result[2][-1], (sv.pathsplice.SPLICE_INDEX, 1081))

    def test_extra_beam_paths_use_original_score_after_mean_polish(self):
        """Соседняя ветвь и завершающий путь оцениваются исходными ценами после прежней доводки."""
        captured = []

        def generate(*args):
            """Сохраняет допустимые ветви луча с разными осевыми затратами."""
            tracker = sv.beamprefix.current.get()
            captured.append(tracker.costs.copy())
            tracker.path = bytearray([3, 2, 3, 2, 3])
            tracker.goal_path = bytearray([3, 0, 1])
            return [self.short]

        with mock.patch.object(sv, '_candidates', side_effect=generate), \
                mock.patch.object(sv, '_complete', side_effect=lambda f, c, m: m) as complete, \
                mock.patch.object(sv, 'deep_polish', side_effect=lambda f, c, m: m) as polish, \
                mock.patch.object(sv, 'best_prefix', side_effect=lambda f, c, m: m):
            moves, index, values = sv._best_candidates(self.field, self.average, 'far', None, self.original)
        self.assertEqual(moves, self.cheap)
        self.assertEqual(index, sv.beamprefix.PREFIX_INDEX)
        self.assertEqual(values, [(0, 1081), (sv.beamprefix.PREFIX_INDEX, 1095), (sv.beamprefix.GOAL_INDEX, 1081)])
        np.testing.assert_array_equal(captured[0], self.average)
        for call in complete.call_args_list + polish.call_args_list:
            np.testing.assert_array_equal(call.args[1], self.average)
        self.assertIsNone(sv.beamprefix.current.get())

    def test_original_prices_cross_spawn_boundary(self):
        """Отдельный работник получает обе четвёрки цен и возвращает более дешёвый полный путь."""
        with sv.ProcessPoolExecutor(1, sv.multiprocessing.get_context('spawn'),
                                    initializer=initialize_worker) as pool:
            pid, (result, cut) = pool.submit(worker_selection, self.field, self.average, self.original,
                                            self.short, self.cheap).result(timeout=30)
        self.assertNotEqual(pid, os.getpid())
        self.assertFalse(cut)
        self.assertEqual(result, (self.cheap, 1, [(0, 1081), (1, 1095)]))

    def test_diagnostic_cli_keeps_prices_and_worker_scores(self):
        """Диагностическая обёртка передаёт новые цены работнику и правильно подписывает его оценки."""
        from tools import methods
        plan = [('Короткий', 'finish', self.short), ('Дешёвый', 'finish', self.cheap)]
        output = io.StringIO()
        with mock.patch.multiple(methods, outer_field=self.field, outer_costs=tuple(self.original)), \
                mock.patch.object(sv, '_run', methods.report_tasks), \
                mock.patch.object(sv, '_candidates', side_effect=lambda f, c, k, p: [p]), \
                redirect_stdout(output):
            result = methods.report(self.field, self.average, plan, None, score_costs=self.original)
        self.assertEqual(result, [(self.cheap, 'Дешёвый')])
        self.assertIn('F работника = 1095', output.getvalue())
        self.assertIn('оценка в исходных ценах (9, 9, 1, 1)', output.getvalue())
        self.assertIn('оценка U/D/L/R = (9, 9, 1, 1)', output.getvalue())


if __name__ == '__main__':
    unittest.main(verbosity=2)
