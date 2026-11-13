"""Проверки диагностического CLI для исходного плана, повтора и общей доводки."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np

import defines as ud
import solver as sv
from tools import methods


class MethodsReport(unittest.TestCase):
    """Проверяет оценку каждого этапа и сохранение пути, который выбрал решатель."""

    def test_original_and_balanced_plans_report_their_own_prices(self):
        """Одинаковые названия задач различимы по параметрам, а F работника подписана ценами его плана."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        costs = np.array([1, 1, 8, 0])
        moves = [[3, ud.LEFT_IVAL]]
        plan = [('Поиск', 'begin', ('beam', {'far': far})) for far in (0.1, 0.3)]
        output = io.StringIO()

        def candidate(field, prices, kind, param):
            """Отдаёт оба варианта с одинаковой F для проверки штатного приоритета при равенстве."""
            return moves, 0, [(0, 300 - int(prices[2]))]

        with patch.multiple(methods, outer_field=field, outer_costs=tuple(costs)), \
                patch.object(sv, '_run', methods.report_tasks), patch.object(sv, '_best_candidates', candidate), \
                patch.object(sv, 'deadline', None), redirect_stdout(output):
            original = methods.report(field, costs, plan, None)
            balanced = methods.report(field, sv._balanced_prices(costs), plan, None)
        for winner in (original, balanced):
            self.assertIs(winner[0][0], moves)
            self.assertEqual(winner[0][1], 'Поиск')
        log = output.getvalue()
        self.assertIn('исходные цены (1, 1, 8, 0)', log)
        self.assertIn('выровненные цены (1, 1, 4, 4)', log)
        self.assertEqual(log.count('[ЗАДАЧА]'), 4)
        self.assertEqual(log.count('F работника = 292'), 2)
        self.assertEqual(log.count('F работника = 296'), 2)
        self.assertIn("'far': 0.3", log)
        self.assertEqual(log.count('Победитель плана до общей доводки: #1 Поиск'), 2)

    def test_finish_parameter_only_reads_path_length(self):
        """Название задачи доводки не сериализует путь даже при включённой трассировке."""
        class Route(list):
            def __repr__(self):
                """Запрещает разворачивать путь в текст и моделирует длинный маршрут."""
                raise AssertionError('Ходы целиком попали в журнал')

        self.assertEqual(methods.task_parameters('finish', Route([1, 2])), 'finish, исходных ходов 2')

    def test_overlapping_plans_keep_scores_and_callbacks_separate(self):
        """Два одноимённых способа завершаются вперемешку; отчёт возвращает пути и оценки в свои планы."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        costs = np.array([1, 1, 8, 0])
        balanced = sv._balanced_prices(costs)
        tasks = [('Поиск', 'begin', ('beam', {}))]
        direct = [[3, ud.LEFT_IVAL]]
        detour = [[1, ud.DOWN_IVAL], [1, ud.UP_IVAL]] + direct
        earlier, later, scored, repeat_scores = [], [], [], []
        log = io.StringIO()

        def complete(field, fees, timed, pool, on_result, repeat, on_primary_done, **options):
            """Доставляет пакет повтора первым, а доводке разрешает начать после получения исходного."""
            split, other_fees, _ = repeat
            self.assertEqual(split, 1)
            for index, prices in ((1, other_fees), (0, fees)):
                _, function, args = timed[index]
                on_result(index, function(field, prices, *args))
            on_primary_done()
            return [None, None]

        def candidate(field, fees, kind, param):
            """Возвращает разные пути, оценённые строго в переданных ценах."""
            moves = direct if tuple(fees) == tuple(balanced) else detour
            return moves, 0, [(0, sv._score(field, fees, moves))]

        with patch.multiple(methods, outer_field=field, outer_costs=tuple(costs), run_tasks=complete), \
                patch.object(sv, '_run', methods.report_tasks), patch.object(sv, '_best_candidates', candidate), \
                redirect_stdout(log):
            result = methods.report(field, costs, tasks, object(), scores=scored,
                                    repeat=(balanced, tasks, later, repeat_scores), on_primary_done=earlier.extend)
        self.assertEqual(earlier, [(detour, 'Поиск')])
        self.assertIs(earlier[0][0], detour)
        self.assertEqual(later, [(direct, 'Поиск')])
        self.assertIs(later[0][0], direct)
        self.assertEqual(scored, [(290, 'Поиск')])
        self.assertEqual(repeat_scores, [(296, 'Поиск')])
        self.assertEqual(result, [])
        text = log.getvalue()
        self.assertEqual(text.count('Победитель плана до общей доводки: #1 Поиск'), 2)
        done = [line for line in text.splitlines() if line.startswith('[ЗАДАЧА]')]
        self.assertIn('выровненные цены (1, 1, 4, 4)', done[0])
        self.assertIn('исходные цены (1, 1, 8, 0)', done[1])

    def test_polish_and_early_exit_show_actual_scores(self):
        """Доводка сравнивает свои вход и выход; ранний ответ без планов сохраняет название и итоговую F."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        costs = np.ones(4, dtype=int)
        direct = [[3, ud.LEFT_IVAL]]
        detour = direct + [[3, ud.RIGHT_IVAL], [3, ud.LEFT_IVAL]]
        output = io.StringIO()
        with patch.object(methods, 'outer_field', field), redirect_stdout(output):
            result = methods.report_polish(lambda f, c, m: direct, 'Прямая', field, costs, detour)
        self.assertIs(result, direct)
        self.assertIn('F 297 -> 299', output.getvalue())
        solved = np.array([[1, 2], [3, ud.EMPTY_CELL_VALUE]])
        with patch.object(sv, 'answer_method', None), redirect_stdout(output):
            self.assertEqual(methods.report_solve(solved, costs, force=True), [])
        self.assertIn('[ИТОГ] F = 300, ходов 0, способ: Поле уже собрано', output.getvalue())
        self.assertIsNone(methods.outer_field)
